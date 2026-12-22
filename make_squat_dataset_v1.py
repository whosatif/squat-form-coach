"""Synthetic Squat v1 generator: 200 people x 10 sets = 2,000 sets (~18k reps).

Calibrated to real front/30-deg MediaPipe measurements (GUMt5mYz41I & SqZ-C5lEbMo):
- Includes both upright bodyweight/goblet squats & athletic forward-tilting barbell squats as hard negatives
- Includes diagonal camera wobble, slight Z-noise, and all 5 NN mistakes + combos + speed/depth flaws
"""
import numpy as np
import pandas as pd

from squat_common import CH_SQ, MIST_SQ

RNG = np.random.default_rng(101)
PEOPLE = 200
SETS_PER_PERSON = 10
FPS = 30.0


def bump(u, center=0.5, width=0.22):
    return np.exp(-0.5 * ((u - center) / width) ** 2)


def make_rep(cfg, mistakes, half_rep=False, fast=False, dropped=False):
    sh, fl_m, hs_m, sf_m, hl_m = [mistakes[m] for m in ("knee_caving", "forward_lean", "hips_shoot_up", "hip_shift", "heel_lift")]
    dur = RNG.uniform(0.75, 1.05) if fast else RNG.uniform(1.5, 3.3)
    n = max(18, int(round(dur * FPS)))
    u = np.linspace(0.0, 1.0, n)

    if dropped:
        peak_u = RNG.uniform(0.22, 0.30)
        q = np.where(u <= peak_u, np.maximum(0.0, np.sin(0.5 * np.pi * u / peak_u)) ** 1.1,
                     np.maximum(0.0, np.cos(0.5 * np.pi * (u - peak_u) / (1.0 - peak_u))) ** 1.2)
    else:
        peak_u = RNG.uniform(0.42, 0.56)
        q = np.where(u <= peak_u, 0.5 - 0.5 * np.cos(np.pi * u / peak_u),
                     0.5 - 0.5 * np.cos(np.pi * (1.0 - u) / (1.0 - peak_u)))

    stand_hd = cfg["stand_hd"]
    bot_hd = RNG.uniform(0.44, 0.54) if half_rep else RNG.uniform(-0.06, 0.34)
    depth_drop = max(0.15, stand_hd - bot_hd)

    # Normal hips vs "hips shoot up" (hips recover much earlier than chest during ascent)
    q_hip = q.copy()
    if hs_m > 0.1:
        asc = u > peak_u
        ua = np.clip((u - peak_u) / max(1e-4, 1.0 - peak_u), 0.0, 1.0)
        early_rise = np.clip(ua * (1.0 + 1.3 * hs_m), 0.0, 1.0) ** 0.65
        q_hip[asc] = 1.0 - early_rise[asc]

    hd = stand_hd - depth_drop * q_hip
    asym_wobble = RNG.normal(0.0, 0.015, n) + RNG.uniform(-0.03, 0.03) * q
    kl = hd + 0.5 * asym_wobble
    kr = hd - 0.5 * asym_wobble
    if sf_m > 0.1:
        side_s = RNG.choice([-1.0, 1.0]) * RNG.uniform(0.08, 0.18) * sf_m * q
        kl += side_s
        kr -= side_s

    shin = cfg["shin_base"] - RNG.uniform(0.0, 0.18) * q - hl_m * RNG.uniform(0.04, 0.12) * bump(u, peak_u, 0.15)

    # Knee width/ankle width: clean squats STAY >=0.95 or WIDEN (0.85 -> 1.20+); valgus COLLAPSES inward
    kw_stand = cfg["kw_stand"]
    if sh > 0.1:
        collapse = sh * RNG.uniform(0.30, 0.52)
        t_cave = peak_u + RNG.uniform(0.0, 0.14)
        kw = kw_stand - collapse * bump(u, t_cave, 0.20)
        one_leg = RNG.random() < 0.35
        if one_leg:
            lr = RNG.choice([-1.0, 1.0])
            kcl = max(0.0, lr) * collapse * 0.45 * bump(u, t_cave, 0.20)
            kcr = max(0.0, -lr) * collapse * 0.45 * bump(u, t_cave, 0.20)
        else:
            kcl = collapse * 0.25 * bump(u, t_cave, 0.20)
            kcr = collapse * 0.25 * bump(u, t_cave, 0.20)
    else:
        widen = RNG.uniform(0.15, 0.42)
        kw = kw_stand + widen * q
        kcl = -0.10 * widen * q + RNG.normal(0.0, 0.008, n)
        kcr = -0.10 * widen * q + RNG.normal(0.0, 0.008, n)

    stance_w = cfg["stance_w"] + RNG.normal(0.0, 0.015, n)

    # Mild camera diagonal yaw creates symmetric hip+chest X projection (hard negative for 20-30 deg view)
    diag_proj = cfg["diag_drift"] * q
    diag_tilt = cfg["diag_tilt"] * q
    hshift = diag_proj + RNG.choice([-1.0, 1.0]) * sf_m * RNG.uniform(0.20, 0.38) * q + RNG.normal(0.0, 0.012, n)
    stilt = diag_tilt - 0.55 * (hshift - diag_proj) + RNG.normal(0.0, 0.010, n)

    # Clean squats keep ankle_y neutral-to-negative (-0.25..+0.02); heel lift spikes positive upward!
    ank_y = cfg["ank_clean"] * q + hl_m * RNG.uniform(0.12, 0.28) * (bump(u, peak_u, 0.14) + 0.4 * bump(u, peak_u + 0.08, 0.08))

    # Chest drop & Z lean (hard negatives include normal athletic barbell tilt up to ~0.34 chest drop!)
    norm_chest_drop = cfg["norm_lean"] * q
    norm_lz = cfg["norm_lz"] * q
    extra_chest = fl_m * RNG.uniform(0.32, 0.56) * q
    extra_lz = fl_m * RNG.uniform(0.35, 0.65) * q
    if hs_m > 0.1:
        # During hips shoot up, chest stays down/drops even more while hips shoot up first
        asc_lag = np.where(u > peak_u * 0.7, bump(u, peak_u + 0.18, 0.22), q)
        extra_chest += hs_m * RNG.uniform(0.14, 0.30) * asc_lag
        extra_lz += hs_m * RNG.uniform(0.15, 0.35) * asc_lag

    chest = cfg["stand_chest"] - norm_chest_drop - extra_chest
    lz = -0.18 - norm_lz - extra_lz

    arr = np.column_stack([kl, kr, hd, shin, kw, kcl, kcr, hshift, kl - kr, stance_w, ank_y, chest, stilt, lz])
    arr += RNG.normal(0.0, np.array([0.012, 0.012, 0.010, 0.012, 0.022, 0.014, 0.014, 0.010, 0.012, 0.015, 0.015, 0.012, 0.010, 0.030]), (n, 14))
    return arr.astype(np.float32), dur, n


def generate():
    rows, labels = [], []
    for pi in range(1, PEOPLE + 1):
        p = f"sq_p{pi:03d}"
        is_bb = (pi % 2 == 0)  # half bodyweight/goblet upright, half barbell back-squat forward lean
        is_diag = (pi % 3 == 0)
        diag_val = RNG.choice([-1.0, 1.0]) * RNG.uniform(0.12, 0.23) if is_diag else RNG.uniform(-0.05, 0.05)
        cfg = {
            "stand_hd": RNG.uniform(0.76, 0.88),
            "shin_base": RNG.uniform(0.65, 0.72),
            "kw_stand": RNG.uniform(0.76, 1.02),
            "stance_w": RNG.uniform(0.90, 1.45),
            "stand_chest": RNG.uniform(0.90, 1.00),
            "norm_lean": RNG.uniform(0.16, 0.34) if is_bb else RNG.uniform(0.04, 0.16),
            "norm_lz": RNG.uniform(0.28, 0.56) if is_bb else RNG.uniform(0.08, 0.25),
            "diag_drift": diag_val,
            "diag_tilt": diag_val * RNG.uniform(0.8, 1.2),
            "ank_clean": RNG.uniform(-0.26, 0.02),
        }
        for si in range(SETS_PER_PERSON):
            sid = f"{p}_s{si}"
            # Pick archetype for this set
            kind = si % 10
            base_m = {m: 0.0 for m in MIST_SQ}
            if kind in (0, 1):
                pass  # pure clean (good squats, upright + barbell hard negatives!)
            elif kind in (2, 3, 4, 5, 6):
                base_m[MIST_SQ[kind - 2]] = RNG.uniform(0.68, 0.98)
            elif kind == 7:
                a, b = RNG.choice(MIST_SQ, size=2, replace=False)
                base_m[a], base_m[b] = RNG.uniform(0.60, 0.95), RNG.uniform(0.60, 0.95)
            elif kind == 8:
                # mild / borderline mistake (between 0.25..0.55)
                base_m[RNG.choice(MIST_SQ)] = RNG.uniform(0.25, 0.50)
            # kind == 9: speed/depth variations (half squat or dropped fast with clean posture)

            n_reps = int(RNG.integers(7, 12))
            t_cur = 0.0
            f_idx = 0
            set_frames = []
            # brief standing warmup (0.4s)
            warm = int(0.4 * FPS)
            idle = np.array([cfg["stand_hd"], cfg["stand_hd"], cfg["stand_hd"], cfg["shin_base"],
                             cfg["kw_stand"], 0.0, 0.0, 0.0, 0.0, cfg["stance_w"], 0.0, cfg["stand_chest"], 0.0, -0.18], np.float32)
            for _ in range(warm):
                set_frames.append((f_idx, t_cur, idle + RNG.normal(0.0, 0.008, 14)))
                f_idx += 1
                t_cur += 1.0 / FPS

            for ri in range(n_reps):
                rm = {k: float(np.clip(v * RNG.uniform(0.85, 1.15) if v > 0 else 0.0, 0.0, 1.0)) for k, v in base_m.items()}
                half = (kind == 9 and ri % 2 == 0)
                fast = (kind == 9 and ri % 2 == 1)
                dropped = (kind == 9 and ri % 3 == 0)
                arr, dur, n = make_rep(cfg, rm, half_rep=half, fast=fast, dropped=dropped)
                t0 = t_cur
                for k in range(n):
                    set_frames.append((f_idx, t_cur, arr[k]))
                    f_idx += 1
                    t_cur += 1.0 / FPS
                t1 = t_cur - 1.0 / FPS
                labels.append({"person": p, "set_id": sid, "rep": ri + 1, "start_s": round(t0, 3), "end_s": round(t1, 3), **rm})
                # brief pause between reps
                pause = int(RNG.uniform(0.25, 0.65) * FPS)
                for _ in range(pause):
                    set_frames.append((f_idx, t_cur, idle + RNG.normal(0.0, 0.008, 14)))
                    f_idx += 1
                    t_cur += 1.0 / FPS

            for fi, ts, vals in set_frames:
                rows.append([p, sid, fi, round(ts, 3), FPS] + [round(float(x), 4) for x in vals])

    df_f = pd.DataFrame(rows, columns=["person", "set_id", "frame", "t_sec", "fps"] + CH_SQ)
    df_l = pd.DataFrame(labels)
    df_f.to_csv("synthetic_squat_sets_v1.csv", index=False)
    df_l.to_csv("synthetic_squat_labels_v1.csv", index=False)
    print(f"Squat synthetic v1 ready: {len(df_f)} frames, {len(df_l)} reps, {PEOPLE * SETS_PER_PERSON} sets")


if __name__ == "__main__":
    generate()
