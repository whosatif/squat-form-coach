"""Live front-camera both-leg squat coach v1 (MediaPipe Full + squat_front_v1.onnx + full-body, stance, depth & optional support rules)."""
import argparse
import json
import os
import time
from collections import deque

import cv2
import mediapipe as mp
import numpy as np
import onnxruntime as ort
import pandas as pd
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from run_mediapipe_curl import draw_skeleton
from squat_common import (
    ABS_CH_SQ, ADVICE_SQ, CH_SQ, FRAMES, MIST_SQ,
    SQUAT_BELOW, STAND_ABOVE, THRESH_SQ,
    check_squat_posture, check_squat_rules, extract_14_squat_channels,
)


def analyze_squat_rep(rep_t, rep_arr, sess, inp_name, cfg):
    if len(rep_t) < 10:
        return None, "skipped (<10 frames)"
    if float(np.isnan(rep_arr).any(axis=1).mean()) > 0.25:
        return None, "skipped (>25% tracking lost)"

    df = pd.DataFrame(rep_arr, columns=CH_SQ).interpolate(limit_direction="both")
    t = np.asarray(rep_t, dtype=np.float64)
    tt = np.linspace(t[0], t[-1], FRAMES)
    X = np.stack([np.interp(tt, t, df[c].values) for c in CH_SQ]).astype(np.float32)
    for k, c in enumerate(CH_SQ):
        if c not in ABS_CH_SQ:
            X[k] -= X[k, 0]

    dur = float(t[-1] - t[0])
    rules = check_squat_rules(X, dur)
    logits = sess.run(None, {inp_name: X[None, ...]})[0][0]
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
    nn_scores = {m: float(p) for m, p in zip(MIST_SQ, probs)}
    return {"duration": dur, "min_hip_drop": float(X[2].min()), "min_knee_cave": float(X[4].min()), "rules": rules, "nn": nn_scores}, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="squat_front_v1.onnx")
    ap.add_argument("--info", default="squat_front_v1_info.json")
    ap.add_argument("--task", default="pose_landmarker_full.task")
    ap.add_argument("--video", default=None)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--assisted", action="store_true", help="Allow touching knees/wall/chair without warning")
    ap.add_argument("--save-video", default="live_squat_v1_test.mp4")
    ap.add_argument("--save-csv", default="live_squat_v1_14ch.csv")
    ap.add_argument("--reps-csv", default="live_squat_v1_reps.csv")
    ap.add_argument("--headless", action="store_true")
    args = ap.parse_args()

    cfg = json.load(open(args.info)) if os.path.exists(args.info) else dict(
        stand_above=STAND_ABOVE, squat_below=SQUAT_BELOW,
        mistake_thresholds=THRESH_SQ, advice=ADVICE_SQ,
    )
    thresh_map = cfg.get("mistake_thresholds", THRESH_SQ)
    advice = cfg.get("advice", ADVICE_SQ)
    stand_above = float(cfg.get("stand_above", STAND_ABOVE))
    squat_below = float(cfg.get("squat_below", SQUAT_BELOW))

    sess = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name

    cap = cv2.VideoCapture(args.video if args.video else args.camera)
    if not cap.isOpened():
        raise RuntimeError("Could not open video source")
    is_webcam = args.video is None
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if src_fps <= 1 or src_fps > 120:
        src_fps = 30.0

    opts = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=args.task),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    t_hist, ch_hist, stance_hist, sup_hist, full_hist = [], [], [], [], []
    rep_logs, csv_rows = [], []
    hd_smooth = deque(maxlen=max(1, int(0.2 * src_fps)))
    state, last_stand, start_idx, rep_count = "stand", 0, 0, 0
    ready_frames, lost_full = 0, 0
    armed = not is_webcam
    last_coach = ["Step back (head to feet visible) & stand straight"] if is_webcam else ["Ready"]
    last_ok = True
    last_probs = {}
    t0, frame_idx, last_ms, misses = time.perf_counter(), 0, -1, 0
    writer, rec_buf, rec_t0 = None, [], None
    print(f"Live Squat Coach v1 started ({args.model}, assisted={args.assisted}) - press 'q' or ESC to quit")

    with vision.PoseLandmarker.create_from_options(opts) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                misses += 1
                if is_webcam and misses < 20:
                    time.sleep(0.05)
                    continue
                break
            misses = 0
            if is_webcam:
                frame = cv2.flip(frame, 1)
            if rec_t0 is None:
                rec_t0 = time.perf_counter()
            h, w = frame.shape[:2]
            t_sec = (time.perf_counter() - t0) if is_webcam else (frame_idx / src_fps)
            last_ms = max(last_ms + 1, int(t_sec * 1000))

            res = landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)),
                last_ms,
            )
            vec = extract_14_squat_channels(res, w, h)
            if vec is not None:
                full_body, stance_iss, hand_sup = check_squat_posture(res, float(vec[2]), float(vec[9]), assisted=args.assisted)
            else:
                full_body, stance_iss, hand_sup = False, "none", False

            t_hist.append(t_sec)
            stance_hist.append(stance_iss)
            sup_hist.append(1 if hand_sup else 0)
            full_hist.append(1 if full_body else 0)
            ch_hist.append(np.full(14, np.nan, np.float32) if vec is None else vec)
            if args.save_csv and is_webcam:
                vals = [np.nan] * 14 if vec is None else [round(float(v), 4) for v in vec]
                csv_rows.append(["atif", "atif_squat_v1", frame_idx, round(t_sec, 3), round(src_fps, 1)] + vals)

            status_txt = "no full pose"
            if not (vec is not None and full_body):
                lost_full += 1
                if state == "squat" and lost_full > max(15, int(1.2 * src_fps)):
                    state = "stand"
            if vec is not None and full_body:
                lost_full = 0
                hd_smooth.append(float(vec[2]))
                hd = float(np.mean(hd_smooth))
                status_txt = f"depth:{hd:.2f} kneeW:{vec[4]:.2f}"

                if not armed:
                    if hd > stand_above and stance_iss == "none":
                        ready_frames += 1
                        if ready_frames >= max(8, int(1.0 * src_fps)):
                            armed = True
                            last_stand = len(t_hist) - 1
                            last_coach = ["Ready! Start your squats."]
                    else:
                        ready_frames = 0
                else:
                    idx = len(t_hist) - 1
                    if state == "stand":
                        if hd > stand_above:
                            last_stand = idx
                        elif hd < squat_below:
                            state, start_idx = "squat", last_stand
                    elif hd > stand_above:
                        dur = t_hist[idx] - t_hist[start_idx]
                        if 0.50 <= dur <= 9.0:
                            full_frac = float(np.mean(full_hist[start_idx:idx + 1]))
                            if full_frac < 0.70:
                                last_ok = False
                                last_coach = [
                                    "Not counted (legs left frame)!",
                                    "- " + advice.get("not_full_body", "Step back so whole body fits."),
                                ]
                                print(f"SKIPPED (legs went off-screen {full_frac:.0%} visible)")
                            else:
                                out, err = analyze_squat_rep(
                                    t_hist[start_idx:idx + 1], np.array(ch_hist[start_idx:idx + 1]), sess, inp_name, cfg
                                )
                                if out is not None:
                                    rep_count += 1
                                    last_probs = out["nn"]
                                    issues = [r for r, hit in out["rules"].items() if hit]
                                    issues += [m for m, p in out["nn"].items() if p > thresh_map.get(m, 0.5)]
                                    if not args.assisted and float(np.mean(sup_hist[start_idx:idx + 1])) >= 0.25:
                                        issues.insert(0, "hand_support")
                                    st_narrow = sum(1 for s in stance_hist[start_idx:idx + 1] if s == "feet_too_narrow") / max(1, idx - start_idx + 1)
                                    st_wide = sum(1 for s in stance_hist[start_idx:idx + 1] if s == "feet_too_wide") / max(1, idx - start_idx + 1)
                                    if st_narrow >= 0.40:
                                        issues.insert(0, "feet_too_narrow")
                                    elif st_wide >= 0.40:
                                        issues.insert(0, "feet_too_wide")

                                    last_ok = len(issues) == 0
                                    if last_ok:
                                        last_coach = [f"Squat #{rep_count} ({out['duration']:.1f}s): GOOD FORM! Keep going."]
                                    else:
                                        last_coach = [f"Squat #{rep_count} ({out['duration']:.1f}s):"] + [
                                            "- " + advice.get(k, k) for k in issues[:3]
                                        ]
                                    rep_logs.append({
                                        "rep": rep_count, "start_frame": start_idx, "end_frame": idx,
                                        "start_s": round(t_hist[start_idx], 2), "end_s": round(t_hist[idx], 2),
                                        "dur_s": round(out["duration"], 2),
                                        "min_hip_drop": round(out["min_hip_drop"], 3),
                                        "min_knee_cave": round(out["min_knee_cave"], 3),
                                        "issues": ", ".join(issues) if issues else "GOOD",
                                        **{k: round(v, 3) for k, v in out["nn"].items()},
                                    })
                                    print(" | ".join(last_coach), "| nn:", {k: round(v, 2) for k, v in out["nn"].items()})
                        state, last_stand = "stand", idx

            if not args.headless:
                draw_skeleton(frame, res)
                cv2.rectangle(frame, (0, 0), (w, 122), (20, 20, 20), -1)
                if not full_body:
                    p_txt, p_col = "STEP BACK (show full body)", (60, 140, 255)
                elif not armed:
                    p_txt, p_col = "WARMUP (stand tall)", (80, 220, 255)
                elif stance_iss == "feet_too_narrow":
                    p_txt, p_col = "FEET TOO NARROW", (60, 165, 255)
                elif stance_iss == "feet_too_wide":
                    p_txt, p_col = "FEET TOO WIDE", (60, 165, 255)
                elif hand_sup:
                    p_txt, p_col = "HAND SUPPORT DETECTED", (60, 80, 255)
                else:
                    p_txt, p_col = "STANDING OK", (80, 230, 120)
                cv2.putText(frame, f"Squats: {rep_count} | {status_txt} | {p_txt}",
                            (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, p_col, 2)
                c_col = (80, 230, 120) if last_ok else (80, 110, 255)
                for li, line in enumerate(last_coach[:3]):
                    cv2.putText(frame, line[:74], (12, 54 + li * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.49, c_col, 2 if li == 0 else 1)

                if last_probs:
                    y0 = 142
                    for m, p in last_probs.items():
                        th = thresh_map.get(m, 0.5)
                        col = (80, 90, 255) if p > th else (100, 210, 120)
                        cv2.putText(frame, f"{m:14s} {p:.2f}", (12, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (235, 235, 235), 1)
                        cv2.rectangle(frame, (175, y0 - 11), (175 + int(p * 120), y0 + 1), col, -1)
                        y0 += 20

                if args.save_video and is_webcam:
                    if writer is None:
                        rec_buf.append(frame.copy())
                        if len(rec_buf) >= 15:
                            real_fps = max(8.0, min(60.0, len(rec_buf) / max(time.perf_counter() - rec_t0, 0.2)))
                            writer = cv2.VideoWriter(args.save_video, cv2.VideoWriter_fourcc(*"mp4v"), real_fps, (w, h))
                            for bf in rec_buf:
                                writer.write(bf)
                            rec_buf.clear()
                    else:
                        writer.write(frame)

                cv2.imshow("Squat Coach v1 REC (q to quit, r to reset)", frame)
                k = cv2.waitKey(1) & 0xFF
                if k in (ord("q"), 27):
                    break
                if k == ord("r"):
                    rep_count = 0
                    last_coach = ["Reset - ready"]
                    last_ok = True
            frame_idx += 1

    cap.release()
    if writer is not None:
        writer.release()
        print(f"Saved video -> {args.save_video}")
    if rep_logs:
        pd.DataFrame(rep_logs).to_csv(args.reps_csv, index=False)
        print(f"Saved reps -> {args.reps_csv}")
    if args.save_csv and csv_rows and is_webcam:
        pd.DataFrame(csv_rows, columns=["person", "set_id", "frame", "t_sec", "fps"] + CH_SQ).to_csv(args.save_csv, index=False)
        print(f"Saved 14ch CSV -> {args.save_csv}")
    if not args.headless:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
