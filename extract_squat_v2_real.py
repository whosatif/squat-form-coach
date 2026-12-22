"""Extract 16 spatial squat channels + rep summaries from front YouTube videos & Atif's webcam recordings."""
import glob
import os

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from squat_v2_common import (
    SPATIAL_CH_SQ_V2, detect_squat_reps, extract_16_squat_channels,
    is_full_body_visible, prepare_squat_v2_window,
)

VID_DIR = r"C:\Users\ATIF\Desktop\squat_videos"
OUT_DIR = "squat_data_out"
POSE_TASK = "pose_landmarker_full.task"
MIN_FRAME = {"aDG5m7BRhSQ": 350}


def process_video(path, tag=None, min_full_frac=0.70, skip_warmup_s=0.0):
    vid = tag or os.path.basename(path)[:11]
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None, []
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if fps <= 1 or fps > 120:
        fps = 30.0
    stride = 2 if total_f > 1800 and fps >= 24.0 and tag is None else 1
    f_min = MIN_FRAME.get(vid, 0)

    opts = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=POSE_TASK),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    rows, full_flags = [], []
    with vision.PoseLandmarker.create_from_options(opts) as lm:
        fi = 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if fi >= f_min and (fi % stride == 0):
                h, w = fr.shape[:2]
                t_s = fi / fps
                res = lm.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)),
                    int(t_s * 1000) + 1,
                )
                vec = extract_16_squat_channels(res, w, h)
                fb = is_full_body_visible(res) if t_s >= skip_warmup_s else False
                vals = [np.nan] * 16 if vec is None else [round(float(v), 4) for v in vec]
                rows.append([vid, vid, fi, round(t_s, 3), round(fps / stride, 1)] + vals)
                full_flags.append(bool(fb))
            fi += 1
    cap.release()
    if not rows:
        return None, []

    df = pd.DataFrame(rows, columns=["person", "set_id", "frame", "t_sec", "fps"] + SPATIAL_CH_SQ_V2)
    raw_valid = (~df["hip_drop"].isna()).values
    full_arr = np.asarray(full_flags, dtype=bool)
    df[SPATIAL_CH_SQ_V2] = df[SPATIAL_CH_SQ_V2].interpolate(limit_direction="both")
    reps = detect_squat_reps(df)

    rep_rows = []
    for k, (i0, i1, t0, t1, dur, min_hd) in enumerate(reps, 1):
        miss = float(1.0 - raw_valid[i0:i1 + 1].mean())
        full_frac = float(full_arr[i0:i1 + 1].mean())
        if miss > 0.25 or (tag is not None and full_frac < min_full_frac):
            continue
        X = prepare_squat_v2_window(df, t0, t1)
        if X is None:
            continue
        rep_rows.append({
            "video": os.path.basename(path)[:50],
            "person": vid,
            "rep": k,
            "start_frame": int(df.loc[i0, "frame"]),
            "end_frame": int(df.loc[i1, "frame"]),
            "start_s": round(t0, 3),
            "end_s": round(t1, 3),
            "dur_s": round(dur, 2),
            "full_frac": round(full_frac, 2),
            "min_hip_drop": round(min_hd, 3),
            "min_knee_cave": round(float(X[4].min()), 3),
            "min_wknee": round(float(X[14].min()), 3),
            "max_wout": round(float(X[15].max()), 3),
            "stance_med": round(float(np.median(X[9])), 3),
        })
    print(f"{vid:16s}: {len(df):5d}f @ {fps:4.1f}fps | valid={raw_valid.mean()*100:4.0f}% | reps={len(rep_rows)}")
    return df, rep_rows


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(VID_DIR, "*.mp4")))
    dfs, all_reps = [], []
    for p in paths:
        df, rws = process_video(p)
        if df is not None and rws:
            dfs.append(df)
            all_reps.extend(rws)

    # Also extract Atif's recorded webcam videos (v1 for training, v1b kept separate for held-out test!)
    for fname, tag in [("live_squat_v1_test.mp4", "atif_sq_v1"), ("live_squat_v1b_test.mp4", "atif_sq_v1b")]:
        if os.path.exists(fname):
            df, rws = process_video(fname, tag=tag, min_full_frac=0.70, skip_warmup_s=10.0)
            if df is not None and rws:
                dfs.append(df)
                all_reps.extend(rws)

    if dfs:
        pd.concat(dfs, ignore_index=True).to_csv(os.path.join(OUT_DIR, "yt_squat_v2_16ch.csv"), index=False)
        pd.DataFrame(all_reps).to_csv(os.path.join(OUT_DIR, "yt_squat_v2_reps.csv"), index=False)
        print(f"Saved {len(all_reps)} real front reps -> {OUT_DIR}/yt_squat_v2_*.csv")


if __name__ == "__main__":
    main()
