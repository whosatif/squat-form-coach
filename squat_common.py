"""Shared Squat features, weights (lower weightage on upper body), and geometric live rules."""
import numpy as np
import pandas as pd

CH_SQ = [
    "knee2d_L", "knee2d_R", "hip_drop", "shin_drop",
    "knee_cave", "knee_cave_L", "knee_cave_R",
    "hip_shift", "knee_asym", "stance_w", "ankle_y_diff",
    "chest_drop", "side_tilt", "torso_lean_z",
]
# Absolute ratio/depth channels stay un-zeroed; drift/relative channels are zeroed at rep start
ABS_CH_SQ = {"knee2d_L", "knee2d_R", "hip_drop", "knee_cave", "stance_w"}

MIST_SQ = ["knee_caving", "forward_lean", "hips_shoot_up", "hip_shift", "heel_lift"]
RULES_SQ = ["half_squat", "too_fast", "too_slow", "dropped_fast", "uneven_legs"]

FRAMES = 32
STAND_ABOVE = 0.66
SQUAT_BELOW = 0.60
HALF_SQUAT_ABOVE = 0.44
TOO_FAST_S = 0.75
TOO_SLOW_S = 6.0
FLAG_AT = 0.35

# Explicit weightage: lower body / knees / hips high, upper body & Z lower
CH_WEIGHT_SQ = dict(
    knee2d_L=1.0, knee2d_R=1.0, hip_drop=1.0, shin_drop=0.85,
    knee_cave=1.0, knee_cave_L=0.95, knee_cave_R=0.95,
    hip_shift=0.90, knee_asym=0.90, stance_w=0.75, ankle_y_diff=0.60,
    chest_drop=0.45, side_tilt=0.35, torso_lean_z=0.30,
)
MIST_WEIGHT_SQ = dict(
    knee_caving=1.0,
    forward_lean=0.70,
    hips_shoot_up=0.85,
    hip_shift=0.85,
    heel_lift=0.55,
)
THRESH_SQ = dict(
    knee_caving=0.50,
    forward_lean=0.55,
    hips_shoot_up=0.52,
    hip_shift=0.50,
    heel_lift=0.58,
)

ADVICE_SQ = {
    "not_full_body": "Step back so your whole body (head to feet) fits in camera.",
    "half_squat": "Go deeper — lower your hips until thighs are parallel.",
    "too_fast": "Do it slower — control your squat.",
    "too_slow": "Keep a steady pace — a bit too slow.",
    "dropped_fast": "Lower down under control — don't drop straight down.",
    "uneven_legs": "Push evenly with both legs — don't favor one side.",
    "feet_too_narrow": "Widen your feet to about shoulder-width.",
    "feet_too_wide": "Bring your feet slightly closer together.",
    "hand_support": "Don't push off your knees or hold support — keep hands free.",
    "knee_caving": "Push your knees outward — don't let them cave inward!",
    "forward_lean": "Keep your chest up — don't fold forward!",
    "hips_shoot_up": "Drive chest and hips up together — don't shoot hips up first!",
    "hip_shift": "Keep your hips centered — don't shift sideways!",
    "heel_lift": "Keep your heels flat on the floor — don't lift onto toes!",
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


def extract_14_squat_channels(res, img_w, img_h, z_sign=1.0):
    """Extract 14 front-view squat channels (2D X/Y primary, 3D knee/ankle width ratio for diagonal invariance)."""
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
    # Signed inward shift: positive = knee shifted toward center relative to ankle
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

    return np.array([
        knee2d_l, knee2d_r, hip_drop, shin_drop,
        knee_cave, knee_cave_l, knee_cave_r,
        hip_shift, knee_asym, stance_w, ankle_y_diff,
        chest_drop, side_tilt, torso_lean_z,
    ], dtype=np.float32)


def check_squat_posture(res, hip_drop, stance_w, assisted=False):
    """Live frame checks: full body visible in frame, stance width, and optional hand-support detection."""
    if not res.pose_landmarks or not res.pose_world_landmarks:
        return False, "none", False
    img, w = res.pose_landmarks[0], res.pose_world_landmarks[0]
    full_body = (
        all(img[i].visibility >= 0.60 for i in (L_KN, R_KN, L_AN, R_AN))
        and img[L_KN].y <= 0.985 and img[R_KN].y <= 0.985
        and img[L_AN].y <= 0.990 and img[R_AN].y <= 0.990
    )
    stance_issue = "none"
    if full_body:
        if stance_w < 0.70:
            stance_issue = "feet_too_narrow"
        elif stance_w > 2.25:
            stance_issue = "feet_too_wide"

    hand_support = False
    if not assisted and full_body and hip_drop < 0.60:
        sh_mid = (_vec(w[L_SH]) + _vec(w[R_SH])) * 0.5
        hp_mid = (_vec(w[L_HP]) + _vec(w[R_HP])) * 0.5
        torso_w = float(np.linalg.norm(sh_mid - hp_mid)) + 1e-6
        d_l = np.linalg.norm(_vec(w[L_WR]) - _vec(w[L_KN])) / torso_w
        d_r = np.linalg.norm(_vec(w[R_WR]) - _vec(w[R_KN])) / torso_w
        if (img[L_WR].visibility >= 0.5 and d_l < 0.24) or (img[R_WR].visibility >= 0.5 and d_r < 0.24):
            hand_support = True
        elif (
            img[L_WR].visibility >= 0.5 and abs(w[L_WR].x - w[L_HP].x) / torso_w > 1.25 and w[L_WR].y > w[L_SH].y
        ) or (
            img[R_WR].visibility >= 0.5 and abs(w[R_WR].x - w[R_HP].x) / torso_w > 1.25 and w[R_WR].y > w[R_SH].y
        ):
            hand_support = True

    return full_body, stance_issue, hand_support


def prepare_squat_window(df, t0, t1):
    """Interpolate, resample to 32 frames, and normalize drift channels relative to rep start."""
    sl = df[(df["t_sec"] >= t0) & (df["t_sec"] <= t1)]
    if len(sl) < 6:
        return None
    t = sl["t_sec"].values
    tt = np.linspace(t[0], t[-1], FRAMES)
    X = np.stack([np.interp(tt, t, sl[c].values) for c in CH_SQ]).astype(np.float32)
    for k, c in enumerate(CH_SQ):
        if c not in ABS_CH_SQ:
            X[k] -= X[k, 0]
    return X


def check_squat_rules(X, dur):
    """Geometric range, speed, and leg symmetry rules on one 32-frame window."""
    hd = X[2]
    kl, kr = X[0], X[1]
    klb = kl - float(np.median(kl[:3]))
    krb = kr - float(np.median(kr[:3]))
    top = int(np.argmin(hd))
    down_s = float(dur) * (top / max(FRAMES - 1, 1))
    return {
        "half_squat": bool(float(hd.min()) > HALF_SQUAT_ABOVE),
        "too_fast": bool(dur < TOO_FAST_S),
        "too_slow": bool(dur > TOO_SLOW_S),
        "dropped_fast": bool(top < int(0.32 * (FRAMES - 1)) and down_s < 0.45),
        "uneven_legs": bool(float(np.abs(klb - krb).max()) > 0.25 and abs(float(klb.min() - krb.min())) > 0.18),
    }


def detect_squat_reps(df, stand_above=STAND_ABOVE, squat_below=SQUAT_BELOW):
    """Find squat rep intervals (start_idx, end_idx) from a 14ch frame DataFrame."""
    d = df.copy()
    d[CH_SQ] = d[CH_SQ].interpolate(limit_direction="both")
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
            if 0.50 <= dur <= 9.0:
                reps.append((start, i, float(ts[start]), float(ts[i]), dur, float(hd[start:i + 1].min())))
            state, last_stand = "stand", i
    return reps
