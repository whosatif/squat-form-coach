"""Train Squat v2 Full-NN (17ch -> 13 sigmoid outputs, zero if/else form rules in inference)."""
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from squat_v2_common import (
    ABS_CH_SQ_V2, ADVICE_SQ_V2, CH_SQ_V2, CH_WEIGHT_SQ_V2,
    FLAG_AT, FRAMES, MIST_SQ_V2, MIST_WEIGHT_SQ_V2,
    SPATIAL_CH_SQ_V2, SQUAT_BELOW, STAND_ABOVE, THRESH_SQ_V2,
    prepare_squat_v2_window,
)

# Channels whose exact boundary values matter for speed/depth/stance/support get gentle 1.5% scale jitter
GENTLE_SCALE = {0, 1, 2, 9, 14, 15, 16}


def load_synthetic(frames_csv="synthetic_squat_sets_v2.csv", labels_csv="synthetic_squat_labels_v2.csv"):
    fr = pd.read_csv(frames_csv)
    lb = pd.read_csv(labels_csv)
    by_sid = {sid: g.sort_values("frame").reset_index(drop=True) for sid, g in fr.groupby("set_id")}
    X, Y, P = [], [], []
    for _, r in lb.iterrows():
        g = by_sid.get(r["set_id"])
        if g is None:
            continue
        x = prepare_squat_v2_window(g, r["start_s"], r["end_s"])
        if x is None:
            continue
        X.append(x)
        Y.append([float(r[m]) for m in MIST_SQ_V2])
        P.append(r["person"])
    return np.stack(X), np.array(Y, np.float32), np.array(P)


def load_real_clean(train_vids=("0LaoF369azs", "GUMt5mYz41I", "aDG5m7BRhSQ", "jFjgWYIB_4Y", "atif_sq_v1")):
    fr_path = os.path.join("squat_data_out", "yt_squat_v2_16ch.csv")
    rp_path = os.path.join("squat_data_out", "yt_squat_v2_reps.csv")
    if not (os.path.exists(fr_path) and os.path.exists(rp_path)):
        return np.empty((0, len(CH_SQ_V2), FRAMES), np.float32), np.empty((0, len(MIST_SQ_V2)), np.float32)

    fr = pd.read_csv(fr_path)
    rp = pd.read_csv(rp_path)
    X_r, Y_r = [], []
    counts = {}
    for vid in train_vids:
        g = fr[fr["person"] == vid].sort_values("frame").reset_index(drop=True)
        if g.empty:
            continue
        g[SPATIAL_CH_SQ_V2] = g[SPATIAL_CH_SQ_V2].interpolate(limit_direction="both")
        sub = rp[rp["person"] == vid]
        n_v = 0
        for _, r in sub.iterrows():
            # Strictly include only verified clean real reps (no half-squat, fast, wide, narrow, or hand support)
            if not (0.88 <= float(r["dur_s"]) <= 5.20):
                continue
            if float(r["min_hip_drop"]) > 0.36:
                continue
            if not (0.78 <= float(r["stance_med"]) <= 2.10):
                continue
            if float(r["min_wknee"]) < 0.32 or float(r["max_wout"]) > 1.15:
                continue
            x = prepare_squat_v2_window(g, r["start_s"], r["end_s"])
            if x is not None:
                X_r.append(x)
                Y_r.append([0.0] * len(MIST_SQ_V2))
                n_v += 1
        counts[vid] = n_v
    print("Clean real training reps:", counts, "| total:", len(X_r))
    if not X_r:
        return np.empty((0, len(CH_SQ_V2), FRAMES), np.float32), np.empty((0, len(MIST_SQ_V2)), np.float32)
    return np.stack(X_r), np.array(Y_r, np.float32)


class SquatNetV2(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, -1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, -1, 1))
        self.register_buffer("w", torch.tensor([CH_WEIGHT_SQ_V2[c] for c in CH_SQ_V2]).view(1, -1, 1))
        self.f = nn.Sequential(
            nn.Conv1d(len(CH_SQ_V2), 40, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(40, 64, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Flatten(), nn.Dropout(0.25), nn.Linear(64 * 8, 64), nn.ReLU(),
            nn.Linear(64, len(MIST_SQ_V2)),
        )

    def forward(self, x):
        return self.f((x - self.mean) / self.std * self.w)


def augment_squat_v2(xb):
    scale_sd = torch.tensor(
        [0.015 if i in GENTLE_SCALE else 0.07 for i in range(len(CH_SQ_V2))],
        dtype=xb.dtype, device=xb.device,
    ).view(1, -1, 1)
    xb = xb * (1.0 + scale_sd * torch.randn(xb.size(0), len(CH_SQ_V2), 1, device=xb.device))
    xb = xb + 0.004 * torch.randn_like(xb)
    flip = torch.rand(xb.size(0)) < 0.5
    if flip.any():
        sw = [1, 0, 2, 3, 4, 6, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
        xf = xb[flip][:, sw, :].clone()
        xf[:, 7, :] *= -1.0   # hip_shift
        xf[:, 8, :] *= -1.0   # knee_asym
        xf[:, 12, :] *= -1.0  # side_tilt
        xb[flip] = xf
    return xb


if __name__ == "__main__":
    torch.manual_seed(0)
    X_syn, Y_syn, P_syn = load_synthetic()
    people = sorted(set(P_syn))
    test_people = people[int(len(people) * 0.80):]
    val_people = people[int(len(people) * 0.75):int(len(people) * 0.80)]
    te = np.isin(P_syn, test_people)
    va = np.isin(P_syn, val_people)
    tr = ~(te | va)

    X_real, Y_real = load_real_clean()
    if len(X_real) > 0:
        rep_factor = max(4, min(20, int(1800 / len(X_real))))
        X_r_os = np.repeat(X_real, rep_factor, axis=0)
        Y_r_os = np.repeat(Y_real, rep_factor, axis=0)
        Xtr = torch.tensor(np.concatenate([X_syn[tr], X_r_os], axis=0))
        Ytr = torch.tensor(np.concatenate([Y_syn[tr], Y_r_os], axis=0))
    else:
        rep_factor = 0
        Xtr, Ytr = torch.tensor(X_syn[tr]), torch.tensor(Y_syn[tr])

    Xva, Yva = torch.tensor(X_syn[va]), torch.tensor(Y_syn[va])
    Xte, Yte = torch.tensor(X_syn[te]), torch.tensor(Y_syn[te])
    print(f"Squat v2 Full-NN train: {len(Xtr)} ({tr.sum()} syn + {len(X_real)}x{rep_factor} real) | val: {len(Xva)} | unseen test: {len(Xte)}")

    model = SquatNetV2(Xtr.mean((0, 2)).numpy(), Xtr.std((0, 2)).numpy() + 1e-4)
    print("parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    epochs = 120
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    mw = torch.tensor([MIST_WEIGHT_SQ_V2[m] for m in MIST_SQ_V2])
    bce = nn.BCEWithLogitsLoss(reduction="none")

    best_val, best_ep, best_state = 1e9, 0, None
    for epoch in range(epochs):
        model.train()
        tot_loss, nb = 0.0, 0
        for idx in torch.randperm(len(Xtr)).split(64):
            opt.zero_grad()
            loss = (bce(model(augment_squat_v2(Xtr[idx])), Ytr[idx]) * mw).mean()
            loss.backward()
            opt.step()
            tot_loss += float(loss.item())
            nb += 1
        sched.step()

        model.eval()
        with torch.no_grad():
            vloss = float((bce(model(Xva), Yva) * mw).mean().item())
        if epoch >= 40 and vloss < best_val:
            best_val, best_ep = vloss, epoch + 1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if (epoch + 1) % 20 == 0:
            print(f"epoch {epoch + 1:3d}  avg_loss {tot_loss/max(nb,1):.4f}  val_loss {vloss:.4f}  lr {sched.get_last_lr()[0]:.5f}")

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"Loaded best checkpoint from epoch {best_ep} (val_loss={best_val:.4f})")

    model.eval()
    with torch.no_grad():
        prob = torch.sigmoid(model(Xte))
    true = Yte > FLAG_AT
    print("\nUnseen Squat v2 Full-NN synthetic people (50 unseen people):")
    for i, m in enumerate(MIST_SQ_V2):
        th = THRESH_SQ_V2[m]
        pr = prob[:, i] > th
        tp = (pr & true[:, i]).sum().item()
        fp = (pr & ~true[:, i]).sum().item()
        fn = (~pr & true[:, i]).sum().item()
        clear = Yte[:, i] > 0.6
        c_acc = (prob[clear, i] > th).float().mean().item() if clear.any() else 0.0
        print(f"  {m:16s} (th={th:.2f}) real={true[:, i].sum().item():4d} | caught={tp/max(tp+fn,1):.0%} | "
              f"clear_caught={c_acc:.0%} | false_alarms={fp}")

    torch.onnx.export(model, torch.zeros(1, len(CH_SQ_V2), FRAMES), "squat_front_v2.onnx", dynamo=False,
                      input_names=["rep"], output_names=["scores"])
    with open("squat_front_v2_info.json", "w") as f:
        json.dump(dict(
            version="v2_full_nn",
            channels=CH_SQ_V2,
            abs_channels=sorted(ABS_CH_SQ_V2),
            mistakes=MIST_SQ_V2,
            rules=[],  # Zero if/else form rules in v2!
            frames=FRAMES,
            stand_above=STAND_ABOVE,
            squat_below=SQUAT_BELOW,
            channel_weights=CH_WEIGHT_SQ_V2,
            mistake_weights=MIST_WEIGHT_SQ_V2,
            mistake_thresholds=THRESH_SQ_V2,
            advice=ADVICE_SQ_V2,
        ), f, indent=2)
    print("saved squat_front_v2.onnx and squat_front_v2_info.json")
