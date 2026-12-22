"""Live webcam / video bicep-curl form analyzer using MediaPipe Pose Landmarker (full/medium) + ONNX."""
import argparse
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

CH = ["elbowL", "elbowR", "shrug", "flareL", "flareR", "fwdL", "fwdR",
      "sway", "side_lean", "lean_z", "knee", "hip_drop"]
MIST = ["shrug", "elbow_flare", "elbow_forward", "body_sway", "leg_drive"]
RULES = ["half_rep", "too_fast", "too_slow", "dropped_fast", "uneven_arms"]
FRAMES = 32
DOWN_DEG, UP_DEG = 142.0, 118.0
TOO_FAST_S, TOO_SLOW_S = 1.4, 4.8
FLAG_PROB = 0.5

# MediaPipe 33-landmark indices used for body proportions and curls
L_SH, R_SH = 11, 12
L_EL, R_EL = 13, 14
L_WR, R_WR = 15, 16
L_HP, R_HP = 23, 24
L_KN, R_KN = 25, 26
L_AN, R_AN = 27, 28
REQ_VIS = (L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HP, R_HP)
SKELETON_EDGES = [
    (L_SH, R_SH), (L_HP, R_HP), (L_SH, L_HP), (R_SH, R_HP),
    (L_SH, L_EL), (L_EL, L_WR), (R_SH, R_EL), (R_EL, R_WR),
    (L_HP, L_KN), (L_KN, L_AN), (R_HP, R_KN), (R_KN, R_AN),
]


def _vec(lm):
    return np.array([lm.x, lm.y, lm.z], dtype=np.float32)


def angle_3d(a, b, c):
    """Angle in degrees at vertex b given 3D points a, b, c."""
    v1, v2 = a - b, c - b
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return np.nan
    cos_a = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_a)))


def extract_12_channels(res, img_w, img_h, z_sign=1.0):
    """Convert MediaPipe pose_landmarks + pose_world_landmarks into the 12 model channels."""
    if not res.pose_landmarks or not res.pose_world_landmarks:
        return None
    img = res.pose_landmarks[0]
    w = res.pose_world_landmarks[0]
    if any(img[i].visibility < 0.45 for i in REQ_VIS):
        return None

    sh_mid_w = (_vec(w[L_SH]) + _vec(w[R_SH])) * 0.5
    hp_mid_w = (_vec(w[L_HP]) + _vec(w[R_HP])) * 0.5
    torso_w = float(np.linalg.norm(sh_mid_w - hp_mid_w))

    sh_mid_px = np.array([(img[L_SH].x + img[R_SH].x) * 0.5 * img_w,
                          (img[L_SH].y + img[R_SH].y) * 0.5 * img_h], dtype=np.float32)
    hp_mid_px = np.array([(img[L_HP].x + img[R_HP].x) * 0.5 * img_w,
                          (img[L_HP].y + img[R_HP].y) * 0.5 * img_h], dtype=np.float32)
    torso_px = float(np.linalg.norm(sh_mid_px - hp_mid_px))
    if torso_w < 1e-4 or torso_px < 10.0:
        return None

    elbow_l = angle_3d(_vec(w[L_SH]), _vec(w[L_EL]), _vec(w[L_WR])) / 180.0
    elbow_r = angle_3d(_vec(w[R_SH]), _vec(w[R_EL]), _vec(w[R_WR])) / 180.0
    shrug = float((hp_mid_w[1] - sh_mid_w[1]) / torso_w)
    flare_l = float(abs(w[L_EL].x - w[L_HP].x) / torso_w)
    flare_r = float(abs(w[R_EL].x - w[R_HP].x) / torso_w)
    fwd_l = float(z_sign * (w[L_SH].z - w[L_EL].z) / torso_w)
    fwd_r = float(z_sign * (w[R_SH].z - w[R_EL].z) / torso_w)
    sway = float(hp_mid_px[0] / torso_px)
    side_lean = float((sh_mid_w[0] - hp_mid_w[0]) / torso_w)
    lean_z = float(z_sign * (sh_mid_w[2] - hp_mid_w[2]) / torso_w)

    if img[L_KN].visibility > 0.4 and img[R_KN].visibility > 0.4 and img[L_AN].visibility > 0.4 and img[R_AN].visibility > 0.4:
        knee_l = angle_3d(_vec(w[L_HP]), _vec(w[L_KN]), _vec(w[L_AN]))
        knee_r = angle_3d(_vec(w[R_HP]), _vec(w[R_KN]), _vec(w[R_AN]))
        knee = float(((knee_l + knee_r) * 0.5) / 180.0)
    else:
        knee = 172.0 / 180.0

    hip_drop = float(hp_mid_px[1] / torso_px)
    return np.array([elbow_l, elbow_r, shrug, flare_l, flare_r, fwd_l, fwd_r,
                     sway, side_lean, lean_z, knee, hip_drop], dtype=np.float32)


def rule_checks(X, duration):
    """Plain-code speed, depth, and symmetry checks (matching train_curl_front.py)."""
    L, R = X[0] * 180.0, X[1] * 180.0
    top = int(np.argmin((L + R) * 0.5))
    return {
        "half_rep": bool((L.min() + R.min()) * 0.5 > 90.0),
        "too_fast": bool(duration < TOO_FAST_S),
        "too_slow": bool(duration > TOO_SLOW_S),
        "dropped_fast": bool((FRAMES - 1 - top) < 0.6 * top),
        "uneven_arms": bool(abs(L.min() - R.min()) > 20.0),
    }


def analyze_rep(rep_t, rep_arr, sess, inp_name):
    """Interpolate gaps, resample to 32 frames, and run rules + ONNX CNN."""
    if len(rep_t) < 10:
        return None, "skipped (<10 frames)"
    na_frac = float(np.isnan(rep_arr).any(axis=1).mean())
    if na_frac > 0.2:
        return None, f"skipped ({na_frac:.0%} tracking lost)"

    df = pd.DataFrame(rep_arr, columns=CH).interpolate(limit_direction="both")
    t = np.asarray(rep_t, dtype=np.float64)
    tt = np.linspace(t[0], t[-1], FRAMES)
    X = np.stack([np.interp(tt, t, df[c].values) for c in CH]).astype(np.float32)
    for k, c in enumerate(CH):
        if not c.startswith("elbow"):
            X[k] -= X[k, 0]

    dur = float(t[-1] - t[0])
    rules = rule_checks(X, dur)
    logits = sess.run(None, {inp_name: X[None, ...]})[0][0]
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
    nn_scores = {m: float(p) for m, p in zip(MIST, probs)}
    return {"duration": dur, "rules": rules, "nn": nn_scores}, None


def draw_skeleton(frame, res):
    """Overlay MediaPipe pose landmarks onto the BGR video frame."""
    if not res.pose_landmarks:
        return
    h, w = frame.shape[:2]
    lms = res.pose_landmarks[0]
    for a, b in SKELETON_EDGES:
        if lms[a].visibility > 0.45 and lms[b].visibility > 0.45:
            pa = (int(lms[a].x * w), int(lms[a].y * h))
            pb = (int(lms[b].x * w), int(lms[b].y * h))
            cv2.line(frame, pa, pb, (255, 190, 60), 2)
    for idx in range(11, 29):
        if lms[idx].visibility > 0.45:
            pt = (int(lms[idx].x * w), int(lms[idx].y * h))
            cv2.circle(frame, pt, 4, (60, 230, 120), -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"C:\Users\ATIF\Downloads\curl_front (1).onnx")
    ap.add_argument("--task", default="pose_landmarker_full.task",
                    help="MediaPipe PoseLandmarker .task file (full = medium)")
    ap.add_argument("--video", default=None, help="Path to mp4/mov video; omit for live webcam 0")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--flip-z", action="store_true", help="Flip MediaPipe world z sign for fwd/lean_z")
    ap.add_argument("--save-csv", default=None, help="Optional output CSV path for extracted 12 channels")
    ap.add_argument("--headless", action="store_true", help="Process video without GUI window")
    args = ap.parse_args()

    if not os.path.exists(args.model):
        raise FileNotFoundError(f"ONNX model not found: {args.model}")
    if not os.path.exists(args.task):
        raise FileNotFoundError(f"MediaPipe model not found: {args.task}")

    sess = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name
    source = args.video if args.video else args.camera
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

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

    z_sign = -1.0 if args.flip_z else 1.0
    t_hist, ch_hist, ang_smooth = [], [], deque(maxlen=max(1, int(0.3 * src_fps)))
    csv_rows = []
    state, last_down, start_idx = "down", 0, 0
    rep_count = 0
    last_verdict = "Stand facing camera, arms down to start"
    last_ok = True
    last_probs = {}

    print(f"Loaded ONNX: {args.model}")
    print(f"Loaded MediaPipe (medium/full): {args.task}")
    print("Controls: 'q' or ESC to quit, 'r' to reset reps")

    t0 = time.perf_counter()
    frame_idx = 0
    last_ts_ms = -1

    with vision.PoseLandmarker.create_from_options(opts) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if is_webcam:
                frame = cv2.flip(frame, 1)

            h, w = frame.shape[:2]
            t_sec = (time.perf_counter() - t0) if is_webcam else (frame_idx / src_fps)
            ts_ms = max(last_ts_ms + 1, int(t_sec * 1000))
            last_ts_ms = ts_ms

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_ms)
            vec = extract_12_channels(res, w, h, z_sign=z_sign)

            t_hist.append(t_sec)
            ch_hist.append(np.full(12, np.nan, np.float32) if vec is None else vec)
            if args.save_csv:
                vals = [np.nan] * 12 if vec is None else [round(float(v), 4) for v in vec]
                csv_rows.append(["real", "real_s0", frame_idx, round(t_sec, 3), round(src_fps, 1)] + vals)

            cur_ang_txt = "no pose"
            fwd_txt = ""
            if vec is not None:
                e_l, e_r = vec[0] * 180.0, vec[1] * 180.0
                ang_smooth.append((e_l + e_r) * 0.5)
                ang = float(np.mean(ang_smooth))
                cur_ang_txt = f"L:{e_l:3.0f}deg  R:{e_r:3.0f}deg  avg:{ang:3.0f}deg"
                fwd_txt = f"fwdL:{vec[5]:+.2f}  shrug:{vec[2]:.2f}  sway:{vec[7]:.2f}"

                idx = len(t_hist) - 1
                if state == "down":
                    if ang > DOWN_DEG:
                        last_down = idx
                    elif ang < UP_DEG:
                        state, start_idx = "up", last_down
                elif ang > DOWN_DEG:
                    dur = t_hist[idx] - t_hist[start_idx]
                    if 0.5 <= dur <= 10.0:
                        out, err = analyze_rep(t_hist[start_idx:idx + 1], np.array(ch_hist[start_idx:idx + 1]), sess, inp_name)
                        if err:
                            last_verdict = f"Rep skipped: {err}"
                            last_ok = False
                            print(last_verdict)
                        else:
                            rep_count += 1
                            last_probs = out["nn"]
                            bad_nn = [f"{m} ({p:.2f})" for m, p in out["nn"].items() if p > FLAG_PROB]
                            bad_rules = [r for r, hit in out["rules"].items() if hit]
                            issues = bad_rules + bad_nn
                            last_ok = len(issues) == 0
                            last_verdict = (f"Rep #{rep_count} ({out['duration']:.1f}s): GOOD FORM!"
                                            if last_ok else
                                            f"Rep #{rep_count} ({out['duration']:.1f}s): " + ", ".join(issues))
                            print(last_verdict, "| nn:", {k: round(v, 2) for k, v in out["nn"].items()})
                    state, last_down = "down", idx

            if not args.headless:
                draw_skeleton(frame, res)
                cv2.rectangle(frame, (0, 0), (w, 108), (20, 20, 20), -1)
                cv2.putText(frame, f"Reps: {rep_count}  |  State: {state.upper()}  |  {cur_ang_txt}",
                            (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                if fwd_txt:
                    cv2.putText(frame, fwd_txt, (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (190, 190, 190), 1)
                v_col = (80, 230, 120) if last_ok else (80, 90, 255)
                cv2.putText(frame, last_verdict[:78], (12, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.58, v_col, 2)

                if last_probs:
                    y0 = 126
                    for m, p in last_probs.items():
                        bar_w = int(p * 120)
                        c = (80, 90, 255) if p > FLAG_PROB else (100, 210, 120)
                        cv2.putText(frame, f"{m:13s} {p:.2f}", (12, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1)
                        cv2.rectangle(frame, (170, y0 - 11), (170 + bar_w, y0 + 1), c, -1)
                        y0 += 20

                cv2.imshow("MediaPipe Medium + curl_front.onnx  (q to quit)", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("r"):
                    rep_count = 0
                    last_verdict = "Reset — ready"
                    last_ok = True

            frame_idx += 1

    cap.release()
    if not args.headless:
        cv2.destroyAllWindows()

    if args.save_csv and csv_rows:
        pd.DataFrame(csv_rows, columns=["person", "set_id", "frame", "t_sec", "fps"] + CH).to_csv(args.save_csv, index=False)
        print(f"Saved {len(csv_rows)} frames to {args.save_csv}")


if __name__ == "__main__":
    main()
