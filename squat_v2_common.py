"""Shared Squat v2 Full-NN features (17 channels, 13 NN mistake outputs — zero if/else form rules)."""
import numpy as np
import pandas as pd

CH_SQ_V2 = [
    "knee2d_L", "knee2d_R", "hip_drop", "shin_drop",
    "knee_cave", "knee_cave_L", "knee_cave_R",
    "hip_shift", "knee_asym", "stance_w", "ankle_y_diff",
    "chest_drop", "side_tilt", "torso_lean_z",
    "wrist_knee_min", "wrist_out_max", "dur_norm",
]
SPATIAL_CH_SQ_V2 = CH_SQ_V2[:-1]  # 16 per-frame channels extracted from MediaPipe

# Absolute ratio/depth/support/duration channels stay un-zeroed; drift channels zeroed at rep start
ABS_CH_SQ_V2 = {
    "knee2d_L", "knee2d_R", "hip_drop", "knee_cave",
    "stance_w", "wrist_knee_min", "wrist_out_max", "dur_norm",
}

MIST_SQ_V2 = [
    "knee_caving",
    "forward_lean",
    "hips_shoot_up",
    "hip_shift",
    "heel_lift",
    "half_squat",
    "uneven_legs",
    "feet_too_narrow",
    "feet_too_wide",
    "hand_support",
    "too_fast",
    "too_slow",
    "dropped_fast",
]

FRAMES = 32
STAND_ABOVE = 0.66
SQUAT_BELOW = 0.60
FLAG_AT = 0.35

# Weightage: lower body / depth / legs / symmetry high; upper body & Z lower
CH_WEIGHT_SQ_V2 = dict(
    knee2d_L=1.0, knee2d_R=1.0, hip_drop=1.0, shin_drop=0.85,
    knee_cave=1.0, knee_cave_L=0.95, knee_cave_R=0.95,
    hip_shift=0.90, knee_asym=0.90, stance_w=0.95, ankle_y_diff=0.65,
    chest_drop=0.45, side_tilt=0.35, torso_lean_z=0.30,
    wrist_knee_min=0.90, wrist_out_max=0.90, dur_norm=1.0,
)

MIST_WEIGHT_SQ_V2 = dict(
    knee_caving=1.0,
    forward_lean=0.65,
    hips_shoot_up=0.85,
    hip_shift=0.85,
    heel_lift=0.60,
    half_squat=1.0,
    uneven_legs=0.90,
    feet_too_narrow=0.85,
    feet_too_wide=0.85,
    hand_support=0.85,
    too_fast=0.95,
    too_slow=0.85,
    dropped_fast=0.85,
)

THRESH_SQ_V2 = {m: 0.50 for m in MIST_SQ_V2}
THRESH_SQ_V2["forward_lean"] = 0.55
THRESH_SQ_V2["hips_shoot_up"] = 0.52
THRESH_SQ_V2["heel_lift"] = 0.56

ADVICE_SQ_V2 = {
    "not_full_body": "Step back so your whole body (head to feet) fits in camera.",
    "knee_caving": "Push your knees outward — don't let them cave inward!",
    "forward_lean": "Keep your chest up — don't fold forward!",
    "hips_shoot_up": "Drive chest and hips up together — don't shoot hips up first!",
    "hip_shift": "Keep your hips centered — don't shift sideways!",
    "heel_lift": "Keep your heels flat on the floor — don't lift onto toes!",
    "half_squat": "Go deeper — lower your hips until thighs are parallel.",
    "uneven_legs": "Push evenly with both legs — don't favor one side.",
    "feet_too_narrow": "Widen your feet to about shoulder-width.",
    "feet_too_wide": "Bring your feet slightly closer together.",
    "hand_support": "Don't push off your knees or hold support — keep hands free.",
    "too_fast": "Do it slower — control your squat.",
    "too_slow": "Keep a steady pace — a bit too slow.",
    "dropped_fast": "Lower down under control — don't drop straight down.",
}

# MediaPipe 33 landmark indices
L_SH, R_SH = 11, 12
L_EL, R_EL = 13, 14
L_WR, R_WR = 15, 16
L_HP, R_HP = 23, 24
L_KN, R_KN = 25, 26
L_AN, R_AN = 27, 28
REQ_SQ_VIS = (L_SH, R_SH, L_HP, R_HP, L_KN, R_KN, L_AN, R_AN)


def _vec(lm):
    return np.array([lm.x, lm.y, lm.z], dtype=np.float32)


def extract_16_squat_channels(res, img_w, img_h, z_sign=1.0):
    """Extract 16 per-frame spatial squat channels (v1 14ch + wrist_knee_min + wrist_out_max)."""
    if not res.pose_landmarks or not res.pose_world_landmarks:
        return None
    img, w = res.pose_landmarks[0], res.pose_world_landmarks[0]
    if any(img[i].visibility < 0.50 for i in REQ_SQ_VIS):
        return None

    sh_mid = (_vec(w[L_SH]) + _vec(w[R_SH])) * 0.5
    hp_mid = (_vec(w[L_HP]) + _vec(w[R_HP])) * 0.5
    kn_mid = (_vec(w[L_KN]) + _vec(w[R_KN])) * 0.5
    an_mid = (_vec(w[L_AN]) + _vec(w[R_AN])) * 0.5

    torso_w = float(np.linalg.norm(sh_mid - hp_mid))
    torso_px = float(np.hypot(
        ((img[L_SH].x + img[R_SH].x) - (img[L_HP].x + img[R_HP].x)) * 0.5 * img_w,
        ((img[L_SH].y + img[R_SH].y) - (img[L_HP].y + img[R_HP].y)) * 0.5 * img_h,
    ))
    if torso_w < 1e-4 or torso_px < 10.0:
        return None

    knee2d_l = float((w[L_KN].y - w[L_HP].y) / torso_w)
    knee2d_r = float((w[R_KN].y - w[R_HP].y) / torso_w)
    hip_drop = 0.5 * (knee2d_l + knee2d_r)
    shin_drop = float((an_mid[1] - kn_mid[1]) / torso_w)

    kw3 = float(np.linalg.norm(_vec(w[L_KN]) - _vec(w[R_KN])))
    aw3 = float(np.linalg.norm(_vec(w[L_AN]) - _vec(w[R_AN]))) + 1e-4
    sw3 = float(np.linalg.norm(_vec(w[L_SH]) - _vec(w[R_SH]))) + 1e-4

    knee_cave = float(np.clip(kw3 / aw3, 0.2, 2.5))
    sgn_l = 1.0 if w[R_HP].x > w[L_HP].x else -1.0
    knee_cave_l = float(sgn_l * (w[L_KN].x - w[L_AN].x) / torso_w)
    knee_cave_r = float(-sgn_l * (w[R_KN].x - w[R_AN].x) / torso_w)

    hip_shift = float((hp_mid[0] - an_mid[0]) / torso_w)
    knee_asym = float(knee2d_l - knee2d_r)
    stance_w = float(np.clip(aw3 / sw3, 0.2, 3.0))

    kn_px_y = 0.5 * (img[L_KN].y + img[R_KN].y) * img_h
    an_px_y = 0.5 * (img[L_AN].y + img[R_AN].y) * img_h
    ankle_y_diff = float((kn_px_y - an_px_y) / torso_px)

    chest_drop = float((hp_mid[1] - sh_mid[1]) / torso_w)
    side_tilt = float((sh_mid[0] - hp_mid[0]) / torso_w)
    torso_lean_z = float(z_sign * (sh_mid[2] - hp_mid[2]) / torso_w)

    # Hand-support proximity signals (wrist to same-side knee & outward hold, visible hands only)
    d_l = float(np.linalg.norm(_vec(w[L_WR]) - _vec(w[L_KN])) / torso_w) if img[L_WR].visibility >= 0.5 else 1.5
    d_r = float(np.linalg.norm(_vec(w[R_WR]) - _vec(w[R_KN])) / torso_w) if img[R_WR].visibility >= 0.5 else 1.5
    wrist_knee_min = float(np.clip(min(d_l, d_r), 0.0, 2.5))

    o_l = float(abs(w[L_WR].x - w[L_HP].x) / torso_w) if (img[L_WR].visibility >= 0.5 and w[L_WR].y > w[L_SH].y) else 0.3
    o_r = float(abs(w[R_WR].x - w[R_HP].x) / torso_w) if (img[R_WR].visibility >= 0.5 and w[R_WR].y > w[R_SH].y) else 0.3
    wrist_out_max = float(np.clip(max(o_l, o_r), 0.0, 2.5))

    return np.array([
        knee2d_l, knee2d_r, hip_drop, shin_drop,
        knee_cave, knee_cave_l, knee_cave_r,
        hip_shift, knee_asym, stance_w, ankle_y_diff,
        chest_drop, side_tilt, torso_lean_z,
        wrist_knee_min, wrist_out_max,
    ], dtype=np.float32)


def is_full_body_visible(res):
    """Non-form camera safety gate: ensure knees & ankles are inside frame and visible."""
    if not res.pose_landmarks:
        return False
    img = res.pose_landmarks[0]
    return bool(
        all(img[i].visibility >= 0.60 for i in (L_KN, R_KN, L_AN, R_AN))
        and img[L_KN].y <= 0.985 and img[R_KN].y <= 0.985
        and img[L_AN].y <= 0.990 and img[R_AN].y <= 0.990
    )


def prepare_squat_v2_window(df, t0, t1):
    """Interpolate, resample to 32 frames, normalize drift channels, and append linear dur_norm ramp."""
    sl = df[(df["t_sec"] >= t0) & (df["t_sec"] <= t1)]
    if len(sl) < 6:
        return None
    t = sl["t_sec"].values
    dur = max(0.05, float(t[-1] - t[0]))
    tt = np.linspace(t[0], t[-1], FRAMES)
    spatial = np.stack([np.interp(tt, t, sl[c].values) for c in SPATIAL_CH_SQ_V2]).astype(np.float32)
    for k, c in enumerate(SPATIAL_CH_SQ_V2):
        if c not in ABS_CH_SQ_V2:
            spatial[k] -= spatial[k, 0]
    dur_ramp = np.linspace(0.0, float(np.clip(dur / 6.0, 0.0, 1.8)), FRAMES, dtype=np.float32)[None, :]
    return np.concatenate([spatial, dur_ramp], axis=0)


def detect_squat_reps(df, stand_above=STAND_ABOVE, squat_below=SQUAT_BELOW):
    """Find squat rep intervals from a spatial frame DataFrame."""
    d = df.copy()
    d[SPATIAL_CH_SQ_V2] = d[SPATIAL_CH_SQ_V2].interpolate(limit_direction="both")
    hd = pd.Series(d["hip_drop"].values).rolling(3, min_periods=1, center=True).mean().values
    ts = d["t_sec"].values
    reps, state, last_stand, start = [], "stand", 0, 0
    for i, val in enumerate(hd):
        if state == "stand":
            if val > stand_above:
                last_stand = i
            elif val < squat_below:
                state, start = "squat", last_stand
        elif val > stand_above:
            dur = float(ts[i] - ts[start])
            if 0.30 <= dur <= 12.0 and (i - start) >= 8:
                reps.append((start, i, float(ts[start]), float(ts[i]), dur, float(hd[start:i + 1].min())))
            state, last_stand = "stand", i
    return reps
