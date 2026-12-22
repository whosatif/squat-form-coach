"""Batch extract 14 front-view squat channels & rep intervals from verified front YouTube videos."""
import glob
import os

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from squat_common import CH_SQ, FRAMES, detect_squat_reps, extract_14_squat_channels, prepare_squat_window

VID_DIR = r"C:\Users\ATIF\Desktop\squat_videos"
OUT_DIR = "squat_data_out"
POSE_TASK = "pose_landmarker_full.task"


MIN_FRAME = {"aDG5m7BRhSQ": 350}


def process_video(path):
    vid = os.path.basename(path)[:11]
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None, []
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if fps <= 1 or fps > 120:
        fps = 30.0
    stride = 2 if total_f > 1800 and fps >= 24.0 else 1
    f_min = MIN_FRAME.get(vid, 0)

    opts = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=POSE_TASK),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    rows = []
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
                vec = extract_14_squat_channels(res, w, h)
                vals = [np.nan] * 14 if vec is None else [round(float(v), 4) for v in vec]
                rows.append([vid, vid, fi, round(t_s, 3), round(fps / stride, 1)] + vals)
            fi += 1
    cap.release()
    if not rows:
        return None, []

    df = pd.DataFrame(rows, columns=["person", "set_id", "frame", "t_sec", "fps"] + CH_SQ)
    raw_valid = (~df["hip_drop"].isna()).values
    df[CH_SQ] = df[CH_SQ].interpolate(limit_direction="both")
    reps = detect_squat_reps(df)

    rep_rows = []
    for k, (i0, i1, t0, t1, dur, min_hd) in enumerate(reps, 1):
        miss = float(1.0 - raw_valid[i0:i1 + 1].mean())
        if miss > 0.20:
            continue
        X = prepare_squat_window(df, t0, t1)
        if X is None:
            continue
        rep_rows.append({
            "video": os.path.basename(path)[:50],
            "person": vid,
            "rep": k,
            "start_frame": i0,
            "end_frame": i1,
            "start_s": round(t0, 3),
            "end_s": round(t1, 3),
            "dur_s": round(dur, 2),
            "min_hip_drop": round(min_hd, 3),
            "min_knee_cave": round(float(X[4].min()), 3),
            "max_chest_drop": round(float((-X[11]).max()), 3),
            "max_hip_shift": round(float(np.abs(X[7]).max()), 3),
            "max_asym": round(float(np.abs(X[8]).max()), 3),
        })
    print(f"{vid:12s}: {len(df):5d}f @ {fps:4.1f}fps | valid={raw_valid.mean()*100:4.0f}% | reps={len(rep_rows)}")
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
    if dfs:
        pd.concat(dfs, ignore_index=True).to_csv(os.path.join(OUT_DIR, "yt_squat_14ch.csv"), index=False)
        pd.DataFrame(all_reps).to_csv(os.path.join(OUT_DIR, "yt_squat_reps.csv"), index=False)
        print(f"Saved {len(all_reps)} real front squat reps from {len(dfs)} videos -> {OUT_DIR}/")
    else:
        print("No valid reps extracted.")


if __name__ == "__main__":
    main()
