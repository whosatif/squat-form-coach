"""Synthetic Squat v2 generator: 250 people x 14 sets = 3,500 sets (~28k reps) for Full-NN (13 outputs).

Calibrated to front/30-deg real MediaPipe measurements and covers ALL 13 Squat v2 mistakes:
knee_caving, forward_lean, hips_shoot_up, hip_shift, heel_lift,
half_squat, uneven_legs, feet_too_narrow, feet_too_wide, hand_support,
too_fast, too_slow, dropped_fast.
"""
import numpy as np
import pandas as pd

from squat_v2_common import MIST_SQ_V2, SPATIAL_CH_SQ_V2

RNG = np.random.default_rng(202)
PEOPLE = 250
SETS_PER_PERSON = 14
FPS = 30.0


def bump(u, center=0.5, width=0.22):
    return np.exp(-0.5 * ((u - center) / width) ** 2)


def make_rep(cfg, m):
    sh = m["knee_caving"]
    fl_m = m["forward_lean"]
    hs_m = m["hips_shoot_up"]
    sf_m = m["hip_shift"]
    hl_m = m["heel_lift"]
    half_m = m["half_squat"]
    un_m = m["uneven_legs"]
    nar_m = m["feet_too_narrow"]
    wid_m = m["feet_too_wide"]
    sup_m = m["hand_support"]
    fast_m = m["too_fast"]
    slow_m = m["too_slow"]
    drop_m = m["dropped_fast"]

    # Duration & descent timing
    if fast_m > 0.5:
        dur = RNG.uniform(0.38, 0.70)
    elif slow_m > 0.5:
        dur = RNG.uniform(6.25, 9.20)
    elif drop_m > 0.5:
        dur = RNG.uniform(1.05, 2.20)
    elif RNG.random() < 0.18:
        # Hard negative: fast-ish clean rep (like 0.85-1.15s) or deliberate slow clean rep (4.2-5.4s)
        dur = RNG.uniform(0.84, 1.15) if RNG.random() < 0.65 else RNG.uniform(4.2, 5.4)
    else:
        dur = RNG.uniform(1.25, 3.40)

    n = max(12, int(round(dur * FPS)))
    u = np.linspace(0.0, 1.0, n)

    if drop_m > 0.5:
        # Crash down fast (down_s < 0.42s and peak_u < 0.30) then climb back up
        max_pu = min(0.29, 0.40 / max(dur, 0.5))
        peak_u = RNG.uniform(max(0.14, 0.55 * max_pu), max(0.17, max_pu))
        q = np.where(
            u <= peak_u,
            np.maximum(0.0, np.sin(0.5 * np.pi * u / peak_u)) ** 1.05,
            np.maximum(0.0, np.cos(0.5 * np.pi * (u - peak_u) / (1.0 - peak_u))) ** 1.25,
        )
    else:
        peak_u = RNG.uniform(0.40, 0.56)
        q = np.where(
            u <= peak_u,
            0.5 - 0.5 * np.cos(np.pi * u / peak_u),
            0.5 - 0.5 * np.cos(np.pi * (1.0 - u) / (1.0 - peak_u)),
        )

    stand_hd = cfg["stand_hd"]
    if half_m > 0.5:
        bot_hd = RNG.uniform(0.46, 0.56)
    elif RNG.random() < 0.15:
        # Hard negative: borderline parallel clean squat
        bot_hd = RNG.uniform(0.30, 0.40)
    else:
        bot_hd = RNG.uniform(-0.10, 0.32)
    depth_drop = max(0.14, stand_hd - bot_hd)

    q_hip = q.copy()
    if hs_m > 0.1:
        asc = u > peak_u
        ua = np.clip((u - peak_u) / max(1e-4, 1.0 - peak_u), 0.0, 1.0)
        early_rise = np.clip(ua * (1.0 + 1.3 * hs_m), 0.0, 1.0) ** 0.65
        q_hip[asc] = 1.0 - early_rise[asc]

    hd = stand_hd - depth_drop * q_hip
    asym_wobble = RNG.normal(0.0, 0.012, n) + RNG.uniform(-0.025, 0.025) * q
    kl = hd + 0.5 * asym_wobble
    kr = hd - 0.5 * asym_wobble

    if un_m > 0.1:
        side = RNG.choice([-1.0, 1.0])
        diff = un_m * RNG.uniform(0.28, 0.52) * q
        kl += side * 0.5 * diff
        kr -= side * 0.5 * diff
    elif sf_m > 0.1:
        # Pure hip shift keeps leg bend imbalance small (<0.12) unless uneven_legs is also set
        side_s = RNG.choice([-1.0, 1.0]) * RNG.uniform(0.02, 0.06) * sf_m * q
        kl += side_s
        kr -= side_s

    shin = cfg["shin_base"] - RNG.uniform(0.0, 0.18) * q - hl_m * RNG.uniform(0.04, 0.12) * bump(u, peak_u, 0.15)

    kw_stand = cfg["kw_stand"]
    if sh > 0.1:
        collapse = sh * RNG.uniform(0.30, 0.52)
        t_cave = peak_u + RNG.uniform(0.0, 0.14)
        kw = kw_stand - collapse * bump(u, t_cave, 0.20)
        if RNG.random() < 0.35:
            lr = RNG.choice([-1.0, 1.0])
            kcl = max(0.0, lr) * collapse * 0.45 * bump(u, t_cave, 0.20)
            kcr = max(0.0, -lr) * collapse * 0.45 * bump(u, t_cave, 0.20)
        else:
            kcl = collapse * 0.25 * bump(u, t_cave, 0.20)
            kcr = collapse * 0.25 * bump(u, t_cave, 0.20)
    else:
        widen = RNG.uniform(0.14, 0.42)
        kw = kw_stand + widen * q
        kcl = -0.10 * widen * q + RNG.normal(0.0, 0.008, n)
        kcr = -0.10 * widen * q + RNG.normal(0.0, 0.008, n)

    if nar_m > 0.5:
        st_base = RNG.uniform(0.36, 0.65)
    elif wid_m > 0.5:
        st_base = RNG.uniform(2.32, 2.80)
    elif RNG.random() < 0.12:
        # Borderline clean narrow/wide stance
        st_base = RNG.uniform(0.76, 0.85) if RNG.random() < 0.5 else RNG.uniform(1.92, 2.15)
    else:
        st_base = cfg["stance_w"]
    stance_w = st_base + RNG.normal(0.0, 0.015, n)

    diag_proj = cfg["diag_drift"] * q
    diag_tilt = cfg["diag_tilt"] * q
    hshift = diag_proj + RNG.choice([-1.0, 1.0]) * sf_m * RNG.uniform(0.20, 0.38) * q + RNG.normal(0.0, 0.012, n)
    stilt = diag_tilt - 0.55 * (hshift - diag_proj) + RNG.normal(0.0, 0.010, n)

    ank_y = cfg["ank_clean"] * q + hl_m * RNG.uniform(0.12, 0.28) * (bump(u, peak_u, 0.14) + 0.4 * bump(u, peak_u + 0.08, 0.08))

    norm_chest_drop = cfg["norm_lean"] * q
    norm_lz = cfg["norm_lz"] * q
    extra_chest = fl_m * RNG.uniform(0.32, 0.56) * q
    extra_lz = fl_m * RNG.uniform(0.35, 0.65) * q
    if hs_m > 0.1:
        asc_lag = np.where(u > peak_u * 0.7, bump(u, peak_u + 0.18, 0.22), q)
        extra_chest += hs_m * RNG.uniform(0.14, 0.30) * asc_lag
        extra_lz += hs_m * RNG.uniform(0.15, 0.35) * asc_lag

    chest = cfg["stand_chest"] - norm_chest_drop - extra_chest
    lz = -0.18 - norm_lz - extra_lz

    # Hand support channels: hands pressing knees OR holding outward wall/chair
    wk_base = RNG.uniform(0.75, 1.25)
    wo_base = RNG.uniform(0.20, 0.65)
    if sup_m > 0.5:
        if RNG.random() < 0.72:
            wk = wk_base - (wk_base - RNG.uniform(0.06, 0.20)) * bump(u, peak_u, 0.25)
            wo = wo_base + RNG.uniform(0.0, 0.25) * q
        else:
            wk = wk_base - RNG.uniform(0.1, 0.35) * q
            wo = RNG.uniform(1.32, 2.05) * (0.6 + 0.4 * q)
    else:
        # Clean reps: arms forward / crossed / barbell grip stay away from knees & side wall
        dip = RNG.uniform(0.32, 0.58) if RNG.random() < 0.25 else RNG.uniform(0.45, 0.90)
        wk = wk_base - (wk_base - dip) * q
        wo = wo_base + RNG.uniform(-0.08, 0.35) * q
    wk = np.clip(wk, 0.02, 2.5)
    wo = np.clip(wo, 0.05, 2.5)

    arr = np.column_stack([
        kl, kr, hd, shin, kw, kcl, kcr, hshift, kl - kr,
        stance_w, ank_y, chest, stilt, lz, wk, wo,
    ])
    noise_sd = np.array([
        0.012, 0.012, 0.010, 0.012, 0.022, 0.014, 0.014, 0.010, 0.012,
        0.015, 0.015, 0.012, 0.010, 0.030, 0.018, 0.020,
    ])
    arr += RNG.normal(0.0, noise_sd, (n, 16))
    return arr.astype(np.float32), dur, n


def generate():
    rows, labels = [], []
    # Mix clean sets, 13 single-mistake sets, combos (including real-life pairs), and mild cases
    archetypes = ["clean", "clean", "clean"] + MIST_SQ_V2 + ["combo", "combo", "combo", "real_combo", "mild"]

    for pi in range(1, PEOPLE + 1):
        p = f"sq2_p{pi:03d}"
        is_bb = (pi % 2 == 0)
        is_diag = (pi % 3 == 0)
        diag_val = RNG.choice([-1.0, 1.0]) * RNG.uniform(0.12, 0.23) if is_diag else RNG.uniform(-0.05, 0.05)
        cfg = {
            "stand_hd": RNG.uniform(0.75, 0.88),
            "shin_base": RNG.uniform(0.64, 0.73),
            "kw_stand": RNG.uniform(0.76, 1.05),
            "stance_w": RNG.uniform(0.84, 1.92),
            "stand_chest": RNG.uniform(0.90, 1.00),
            "norm_lean": RNG.uniform(0.16, 0.34) if is_bb else RNG.uniform(0.04, 0.16),
            "norm_lz": RNG.uniform(0.28, 0.56) if is_bb else RNG.uniform(0.08, 0.25),
            "diag_drift": diag_val,
            "diag_tilt": diag_val * RNG.uniform(0.8, 1.2),
            "ank_clean": RNG.uniform(-0.28, 0.02),
        }

        # Pick 14 sets per person covering clean + rotating systematically across all 13 mistakes + combos
        start_arch = (pi * 5) % len(archetypes)
        for si in range(SETS_PER_PERSON):
            sid = f"{p}_s{si:02d}"
            arch = "clean" if si < 2 else archetypes[(start_arch + si - 2) % len(archetypes)]
            base_m = {k: 0.0 for k in MIST_SQ_V2}

            if arch in MIST_SQ_V2:
                base_m[arch] = float(RNG.uniform(0.72, 0.98))
            elif arch == "combo":
                a, b = RNG.choice(MIST_SQ_V2, size=2, replace=False)
                # Avoid mutually impossible pairs
                if {a, b} == {"too_fast", "too_slow"} or {a, b} == {"feet_too_narrow", "feet_too_wide"}:
                    b = "forward_lean" if a != "forward_lean" else "knee_caving"
                base_m[a] = float(RNG.uniform(0.68, 0.96))
                base_m[b] = float(RNG.uniform(0.68, 0.96))
            elif arch == "real_combo":
                pair = [("hip_shift", "uneven_legs"), ("dropped_fast", "hip_shift"),
                        ("knee_caving", "heel_lift"), ("half_squat", "forward_lean")][pi % 4]
                base_m[pair[0]] = float(RNG.uniform(0.72, 0.96))
                base_m[pair[1]] = float(RNG.uniform(0.72, 0.96))
            elif arch == "mild":
                # Mild borderline signals for calibration (0.25-0.45 on continuous posture flaws)
                k = RNG.choice(["knee_caving", "forward_lean", "hips_shoot_up", "hip_shift", "heel_lift"])
                base_m[k] = float(RNG.uniform(0.24, 0.44))

            n_reps = int(RNG.integers(6, 10))
            t_cur, f_idx, set_frames = 0.0, 0, []
            idle = np.array([
                cfg["stand_hd"], cfg["stand_hd"], cfg["stand_hd"], cfg["shin_base"],
                cfg["kw_stand"], 0.0, 0.0, 0.0, 0.0, cfg["stance_w"], 0.0,
                cfg["stand_chest"], 0.0, -0.18, 0.95, 0.35,
            ], np.float32)

            for _ in range(int(0.35 * FPS)):
                set_frames.append((f_idx, t_cur, idle + RNG.normal(0.0, 0.008, 16)))
                f_idx += 1
                t_cur += 1.0 / FPS

            for ri in range(n_reps):
                rm = {k: float(np.clip(v * RNG.uniform(0.90, 1.08) if v > 0 else 0.0, 0.0, 1.0)) for k, v in base_m.items()}
                arr, dur, n = make_rep(cfg, rm)
                t0 = t_cur
                for k in range(n):
                    set_frames.append((f_idx, t_cur, arr[k]))
                    f_idx += 1
                    t_cur += 1.0 / FPS
                t1 = t_cur - 1.0 / FPS
                labels.append({"person": p, "set_id": sid, "rep": ri + 1, "start_s": round(t0, 3), "end_s": round(t1, 3), **rm})
                for _ in range(int(RNG.uniform(0.25, 0.55) * FPS)):
                    set_frames.append((f_idx, t_cur, idle + RNG.normal(0.0, 0.008, 16)))
                    f_idx += 1
                    t_cur += 1.0 / FPS

            for fi, ts, vals in set_frames:
                rows.append([p, sid, fi, round(ts, 3), FPS] + [round(float(x), 4) for x in vals])

    fr_df = pd.DataFrame(rows, columns=["person", "set_id", "frame", "t_sec", "fps"] + SPATIAL_CH_SQ_V2)
    lb_df = pd.DataFrame(labels)
    fr_df.to_csv("synthetic_squat_sets_v2.csv", index=False)
    lb_df.to_csv("synthetic_squat_labels_v2.csv", index=False)
    print(f"Saved synthetic_squat_sets_v2.csv ({len(fr_df):,} frames) and synthetic_squat_labels_v2.csv ({len(lb_df):,} reps, {PEOPLE} people)")


if __name__ == "__main__":
    generate()
