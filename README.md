# AI Front-Camera Squat Form Coach (`v1` Hybrid → `v2` 100% Full-NN)

An **offline, real-time front-camera gym coach** for **front-facing bodyweight / barbell squats** (`v2` = **100% Neural Network form grading with zero `if/else` form rules**).

Stand in front of your laptop or phone camera, perform your squats, and it **counts every rep** and predicts **all 13 form, depth, stance, symmetry, hand-support, and tempo mistakes** directly from one lightweight **`197 KB` 1D CNN ONNX model** (`0.15 ms/rep` on CPU) — completely offline, no cloud, no GPU required.

---

## Table of Contents
1. [Key Strengths (Why This Architecture Works)](#key-strengths-why-this-architecture-works)
2. [How It Works (`v1` Hybrid vs `v2` Full-NN)](#how-it-works-v1-hybrid-vs-v2-full-nn)
3. [Quick Start (Run Live or on Video)](#quick-start-run-live-or-on-video)
4. [All 13 NN Form Predictions (`squat_front_v2.onnx`)](#all-13-nn-form-predictions-squat_front_v2onnx)
5. [Input Channels (`17`) & Explicit Body Weightage](#input-channels-17--explicit-body-weightage)
6. [Memory (RAM), Model Size & CPU Benchmarks](#memory-ram-model-size--cpu-benchmarks)
7. [Dataset Engineering & Training Pipeline](#dataset-engineering--training-pipeline)
8. [Accuracy & Live Webcam Verification](#accuracy--live-webcam-verification)
9. [Version Comparison (`v1` vs `v2`)](#version-comparison-v1-vs-v2)
10. [Repository Files & How to Retrain](#repository-files--how-to-retrain)

---

## Key Strengths (Why This Architecture Works)

- **100% Neural-Network Form Evaluation (`v2`):** Every single one of the **13** form checks (`knee_caving`, `forward_lean`, `hips_shoot_up`, `hip_shift`, `heel_lift`, `half_squat`, `uneven_legs`, `feet_too_narrow`, `feet_too_wide`, `hand_support`, `too_fast`, `too_slow`, `dropped_fast`) is predicted by `squat_front_v2.onnx` output neurons (`sigmoid(logits) > threshold`) — **zero `if/else` form heuristics**.
- **Ultra-Lightweight for Budget Laptops & Offline Android Phones:** `squat_front_v2.onnx` is only **`197.1 KB`** (`49,981` params), adds just **`+6.6 MB` RAM**, and runs in **`0.152 ms/rep`** on an Intel 2-core CPU (`CUDA: False`).
- **Explicit Lower-Body Priority & Camera-Angle Tolerance:** Upper-body & depth Z-channels are down-weighted (`0.30–0.45`) vs leg/knee/hip/tempo channels (`0.85–1.00`), plus trained with natural athletic barbell forward lean and 25° diagonal camera wobble hard-negatives.
- **Privacy-First & Zero Video Uploads:** Processes raw frames locally via MediaPipe PoseLandmarker and discards frames unless `--save-video` is enabled.

---

## How It Works (`v1` Hybrid vs `v2` Full-NN)

```text
  Webcam / Video Frame
         │
         ▼
  MediaPipe PoseLandmarker Full (33 2D + 3D landmarks)
         │
         ├──► Non-form safety gate: is full body (knees + ankles) visible in frame?
         │
         ▼  (Rep trigger: hip_drop crosses < 0.60 and returns > 0.66)
  Resample rep window to 32 frames × 17 channels
   (14 joint/pose signals + wrist_knee_min + wrist_out_max + dur_norm ramp)
         │
         ▼
  SquatNetV2 1D CNN (squat_front_v2.onnx — 197.1 KB, 49,981 params)
         │
         └──► 13 Sigmoid Outputs (ALL form, depth, stance, support & speed checks)
         │
         ▼
  Live HUD + Plain-English Coaching Cues + Rep Log CSV
```

**Why `v2` eliminated all `if/else` form rules:** In `v1`, depth, speed, asymmetry, stance width, and hand-support were judged with Python `if/else` checks because the `14`-channel model didn't receive elapsed rep duration or wrist-to-knee/side-support distances. Adding `wrist_knee_min`, `wrist_out_max`, and linear `dur_norm` lets a single unified 1D CNN learn all `13` decisions end-to-end.

---

## Quick Start (Run Live or on Video)

### 1. Install Dependencies
```bash
pip install opencv-python mediapipe onnxruntime numpy pandas
```
*(PyTorch is only needed if you want to retrain the `.onnx` models.)*

### 2. Run Live Full-NN Coach (`v2`)
```bash
python squat_coach_v2_live.py
```
**Optional flags:**
- `--video path/to/video.mp4` — analyze a saved video instead of webcam
- `--assisted` — mute `hand_support` warning if intentionally holding wall/chair support
- `--headless` — run without GUI window
- `--save-video`, `--save-csv`, `--reps-csv` — customize saved outputs (`q` or `ESC` to quit, `r` to reset count)

---

## All 13 NN Form Predictions (`squat_front_v2.onnx`)

| # | NN Output | What It Detects | Threshold | Loss Weight | Coaching Message |
| :---: | :--- | :--- | :---: | :---: | :--- |
| 1 | **`knee_caving`** | Knees collapsing inward (valgus) relative to ankles | `0.50` | `1.00` | *"Push your knees outward — don't let them cave inward!"* |
| 2 | **`half_squat`** | Shallow squat stopping well above parallel (`hip_drop > 0.44`) | `0.50` | `1.00` | *"Go deeper — lower your hips until thighs are parallel."* |
| 3 | **`too_fast`** | Bouncing rep finishing in `< 0.75s` | `0.50` | `0.95` | *"Do it slower — control your squat."* |
| 4 | **`uneven_legs`** | Bending/loading one leg noticeably more than the other | `0.50` | `0.90` | *"Push evenly with both legs — don't favor one side."* |
| 5 | **`hips_shoot_up`** | Hips rising early on ascent while chest lags down | `0.52` | `0.85` | *"Drive chest and hips up together — don't shoot hips up first!"* |
| 6 | **`hip_shift`** | Shifting pelvis sideways toward one leg | `0.50` | `0.85` | *"Keep your hips centered — don't shift sideways!"* |
| 7 | **`feet_too_narrow`** | Stance width `< ~0.68×` shoulder width | `0.50` | `0.85` | *"Widen your feet to about shoulder-width."* |
| 8 | **`feet_too_wide`** | Extra-wide stance `> ~2.25×` shoulder width | `0.50` | `0.85` | *"Bring your feet slightly closer together."* |
| 9 | **`hand_support`** | Pressing hands on knees/thighs or holding wall/chair support | `0.50` | `0.85` | *"Don't push off your knees or hold support — keep hands free."* |
| 10 | **`too_slow`** | Overly long rep (`> 6.0s`) | `0.50` | `0.85` | *"Keep a steady pace — a bit too slow."* |
| 11 | **`dropped_fast`** | Fast uncontrolled drop (`down < 0.42s`, early peak `< 30%`) | `0.50` | `0.85` | *"Lower down under control — don't drop straight down."* |
| 12 | **`forward_lean`** | Excessive forward folding beyond athletic squat lean | `0.55` | `0.65` | *"Keep your chest up — don't fold forward!"* |
| 13 | **`heel_lift`** | Heels lifting onto toes near squat bottom | `0.56` | `0.60` | *"Keep your heels flat on the floor — don't lift onto toes!"* |

---

## Input Channels (`17`) & Explicit Body Weightage

Defined in [`squat_v2_common.py`](squat_v2_common.py) (`ABS_CH_SQ_V2` stay absolute; relative channels are zeroed at rep start):

| Group | Channel(s) | Weightage | Purpose |
| :--- | :--- | :---: | :--- |
| **Knee & Depth** | `knee2d_L`, `knee2d_R`, `hip_drop`, `knee_cave`, `dur_norm` | **`1.00`** | Squat depth, L/R bend, knee collapse, rep timing ramp |
| **Knee / Stance** | `knee_cave_L`, `knee_cave_R`, `stance_w` | **`0.95`** | Per-leg inward caving, stance width ratio |
| **Symmetry & Hands** | `hip_shift`, `knee_asym`, `wrist_knee_min`, `wrist_out_max` | **`0.90`** | Sideways drift, L/R asymmetry, hand-on-knee / side support |
| **Lower Leg** | `shin_drop`, `ankle_y_diff` | **`0.85` / `0.65`** | Shin angle & heel raise detection |
| **Upper Body & Z** | `chest_drop`, `side_tilt`, `torso_lean_z` | **`0.45` / `0.35` / `0.30`** | Down-weighted intentionally so natural lean & Z-noise don't dominate |

---

## Memory (RAM), Model Size & CPU Benchmarks

Measured directly on **Windows (Python 3.12 CPU, Intel 2 cores / 4 threads, `7.9 GB` RAM, `Intel HD Graphics 4600`, `CUDA: False`)**:

| Artifact / Runtime Stage | Disk Size | Total Process RAM | Added RAM | CPU Latency (`1,000`-run avg) |
| :--- | :---: | :---: | :---: | :---: |
| Python + `onnxruntime` baseline | — | `45.9 MB` | — | — |
| `+ squat_front_v1.onnx` (`14ch`, `28,725` params) | `114.0 KB` | `52.3 MB` | **`+6.5 MB`** | **`0.168 ms / rep`** |
| `+ squat_front_v2.onnx` (`17ch`, `49,981` params) | `197.1 KB` | `52.5 MB` | **`+6.6 MB`** | **`0.152 ms / rep`** |
| `+ MediaPipe PoseLandmarker Full` + OpenCV | `8.96 MB` | **`447.3 MB`** | `+394.8 MB` | Real-time webcam |

> Almost all runtime memory (`~395 MB`) is MediaPipe Pose + OpenCV; the Full-NN classifier itself uses **`+6.6 MB` RAM** and runs in **under `0.2 ms` per rep** on CPU, making it suitable for offline mobile deployment (ONNX Runtime Mobile + MediaPipe Pose Lite/Full).

---

## Dataset Engineering & Training Pipeline

1. **Synthetic Biomechanical Generator ([`make_squat_dataset_v2.py`](make_squat_dataset_v2.py)):**
   - **`250` synthetic subjects** × `14` sets = **`26,369` reps** (`2,311,407` frames, **`0` NaNs**).
   - Balanced positive counts (`1,505 – 2,270` positive examples per mistake across all `13` outputs), single faults, realistic multi-fault combinations (`hip_shift + uneven_legs`, `dropped_fast + hip_shift`, `knee_caving + heel_lift`, `half_squat + forward_lean`), borderline parallel squats, wide/narrow stances, athletic barbell hard-negatives, and 25° diagonal camera projection tolerance.
   - **Strict person-level split (zero data leakage):**
     - **Train:** `187` synthetic people (`19,690` reps)
     - **Validation:** `13` synthetic people (`1,377` reps)
     - **Held-out Test:** `50` synthetic people (`5,302` reps)
2. **Real Human & Reference Video Integration ([`train_squat_v2.py`](train_squat_v2.py)):**
   - Combined `113` clean strictly filtered reference reps (`jFjgWYIB_4Y` `100`, `0LaoF369azs` `10`, `aDG5m7BRhSQ` `1`, plus `2` real clean webcam reps from `live_squat_v1_test.mp4`), oversampled `15×` (`1,695` windows) → **`21,385` total training windows**.
3. **Architecture & Training:**
   - `SquatNetV2` (`49,981` params): `Conv1d(17→40, k=5) → ReLU → MaxPool(2) → Conv1d(40→64, k=5) → ReLU → MaxPool(2) → Flatten → Dropout(0.25) → Linear(512→64) → ReLU → Linear(64→13)`.
   - Weighted `BCEWithLogitsLoss`, `Adam (lr=1e-3, weight_decay=1e-4)`, `CosineAnnealingLR (1e-3 → 1e-5)` over `120` epochs, threshold-safe scale/noise jitter + exact L/R horizontal-mirror augmentation.
   - Best checkpoint saved at **epoch `110`** (`val_loss = 0.0292`).

---

## Accuracy & Live Webcam Verification

### 1. Held-Out `50` Unseen Synthetic People (`5,302` Reps)

| Mistake | Threshold | Real Positives | Caught | Clear (`>0.6`) Caught | False Alarms (of `5,302`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `knee_caving` | `0.50` | `404` | **`100%`** | `100%` | `3` |
| `half_squat` | `0.50` | `348` | **`100%`** | `100%` | **`0`** |
| `uneven_legs` | `0.50` | `352` | **`100%`** | `100%` | **`0`** |
| `feet_too_wide` | `0.50` | `360` | **`100%`** | `100%` | **`0`** |
| `hand_support` | `0.50` | `330` | **`100%`** | `100%` | **`0`** |
| `too_fast` | `0.50` | `285` | **`100%`** | `100%` | **`0`** |
| `dropped_fast` | `0.50` | `410` | **`100%`** | `100%` | **`0`** |
| `hip_shift` | `0.50` | `461` | **`99%`** | `100%` | **`0`** |
| `too_slow` | `0.50` | `323` | **`99%`** | `99%` | **`0`** |
| `feet_too_narrow` | `0.50` | `317` | **`98%`** | `98%` | **`0`** |
| `heel_lift` | `0.56` | `388` | **`95%`** | `96%` | `6` |
| `hips_shoot_up` | `0.52` | `310` | **`90%`** | `100%` | **`0`** |
| `forward_lean` | `0.55` | `389` | `86%` | `90%` | `2` *(intentionally conservative)* |

### 2. Unseen Live Webcam Test ([`live_squat_v2_reps.csv`](live_squat_v2_reps.csv) — `20` Real Squats)

Tested live on webcam across clean reps and intentional faults (`19/20` graded cleanly by pure NN):
- **Reps `#1–#7`, `#19–#20`:** Clean deep squats & mild athletic leans → **`GOOD FORM`**
- **Rep `#8`:** Wide stance + knees caving inward → **`knee_caving` (`0.50`) + `feet_too_wide` (`0.84`)**
- **Reps `#9–#10`:** Wide sumo squats → **`feet_too_wide` (`0.88`, `0.94`)**
- **Reps `#11–#13`:** Sideways pelvic shift (+ fast drop on #11–#12) → **`hip_shift` (`0.85–0.92`) + `dropped_fast` (`0.50`, `0.86`)**
- **Rep `#14`:** One-sided lunge/shift + wide stance → **`hip_shift` (`0.93`) + `uneven_legs` (`0.82`) + `feet_too_wide` (`0.55`)**
- **Rep `#15`:** Simultaneous 5-fault rep → **`hip_shift` (`0.93`) + `heel_lift` (`0.75`) + `uneven_legs` (`0.68`) + `feet_too_wide` (`0.68`) + `hand_support` (`0.68`)**
- **Reps `#16–#18`:** Fast uncontrolled drops (`0.67–0.83s`) → **`dropped_fast` (`0.89–0.91`)** *(note: Rep #17 at `0.67s` flagged `dropped_fast` cleanly without also firing `too_fast`)*

---

## Version Comparison (`v1` vs `v2`)

| Feature | `v1` Hybrid (`squat_front_v1.onnx`) | `v2` Full-NN (`squat_front_v2.onnx`) |
| :--- | :---: | :---: |
| **Form Evaluation** | Hybrid (`5` NN + `8` Python `if/else` rules) | **100% Neural Network (`13` NN outputs, `0` form rules)** |
| **Input Channels** | `14` × `32` frames | `17` × `32` frames |
| **Model Params / Disk** | `28,725` / `114.0 KB` | `49,981` / `197.1 KB` |
| **Best Val Loss** | `0.0663` (epoch `74`) | **`0.0292`** (epoch `110`) |
| **ONNX + MediaPipe RAM** | `446.9 MB` (`+6.5 MB` ONNX) | `447.3 MB` (`+6.6 MB` ONNX) |
| **CPU Latency** | `0.168 ms / rep` | **`0.152 ms / rep`** |

---

## Repository Files & How to Retrain

- **`squat_coach_v2_live.py`** — Main live webcam / video Full-NN squat coach
- **`squat_v2_common.py`** — 17-channel feature extractor, weights, thresholds, and coaching advice
- **`squat_front_v2.onnx`** & **`squat_front_v2_info.json`** — Exported Full-NN model and config
- **`make_squat_dataset_v2.py`**, **`extract_squat_v2_real.py`**, **`train_squat_v2.py`** — Full synthetic + real training pipeline
- **`squat_coach_live.py`**, **`squat_common.py`**, **`squat_front_v1.onnx`**, **`make_squat_dataset_v1.py`**, **`train_squat_v1.py`** — `v1` hybrid baseline
- **`pose_landmarker_full.task`** & **`run_mediapipe_curl.py`** — MediaPipe model and skeleton renderer
- **`live_squat_*_reps.csv`**, **`squat_data_out/`**, **`synthetic_squat_labels_*.csv`** — Logged rep summaries and benchmark records

To regenerate synthetic data and retrain `v2` from scratch:
```bash
pip install torch
python make_squat_dataset_v2.py
python train_squat_v2.py
```
