"""
infer.py — PulseView Standalone rPPG Inference
================================================
Usage:
    python infer.py --video /path/to/video.mp4 [--out results.json]

Pipeline:
    video → face crop (Haar Cascade, 1.5x box) → global z-score
         → sliding-window chunks (160 frames, stride 30)
         → RhythmMamba forward pass → per-sample z-score
         → BVP signal → clinical features + quality gate → JSON
"""

import sys
import os
import json
import argparse

import numpy as np
import cv2
import torch
import scipy.signal

# ---------------------------------------------------------------------------
# Path setup — must come before any project imports
# ---------------------------------------------------------------------------
import importlib.util

def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_rm  = _load("RhythmMamba",    "/home/adity/rppg-pipeline/RhythmMamba/neural_methods/model/RhythmMamba.py")
_bvp = _load("bvp_features",   "/home/adity/rppg-pipeline/RhythmMamba/evaluation/bvp_features.py")
_pos = _load("pos_quality_gate", "/home/adity/rppg-pipeline/RhythmMamba/evaluation/pos_quality_gate.py")

RhythmMamba               = _rm.RhythmMamba
extract_bvp_features      = _bvp.extract_bvp_features
pos_hr_from_standardized_clip = _pos.pos_hr_from_standardized_clip
check_quality             = _pos.check_quality

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CHECKPOINT = "/home/adity/rppg-pipeline/RhythmMamba/PreTrainedModels/PURE_cross_RhythmMamba.pth"
HAAR_XML = os.path.expanduser(
    "~/rppg-pipeline/rPPG-Toolbox/dataset/haarcascade_frontalface_default.xml")
FS            = 30.0
CHUNK_LEN     = 160
STRIDE        = 30
TARGET_H      = 128
TARGET_W      = 128
LARGE_BOX_COEF = 1.5
DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# 1. Video reading
# ---------------------------------------------------------------------------

def read_video(video_path: str) -> np.ndarray:
    """
    Read a video file with cv2.VideoCapture.

    Returns
    -------
    np.ndarray, shape (T, H, W, 3), dtype uint8, RGB colour order.
    """
    vid = cv2.VideoCapture(video_path)
    if not vid.isOpened():
        raise IOError(f"Cannot open video: {video_path}")
    vid.set(cv2.CAP_PROP_POS_MSEC, 0)

    frames = []
    success, frame = vid.read()
    while success:
        frame_rgb = cv2.cvtColor(np.array(frame), cv2.COLOR_BGR2RGB)
        frames.append(np.asarray(frame_rgb))
        success, frame = vid.read()
    vid.release()

    result = np.asarray(frames)
    print(f"[read_video] Read {len(result)} frames from '{video_path}'")
    return result


# ---------------------------------------------------------------------------
# 2. Face detection (Haar Cascade)
# ---------------------------------------------------------------------------

def detect_face(frame_rgb: np.ndarray):
    """
    Detect the largest face in an RGB frame using OpenCV Haar Cascade.

    Returns
    -------
    list [x, y, w, h] of the largest detected face, or None if no face found.
    """
    detector = cv2.CascadeClassifier(HAAR_XML)
    if detector.empty():
        raise FileNotFoundError(
            f"Haar Cascade XML not found or empty at: {HAAR_XML}")

    # Haar Cascade works on grayscale
    gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
    face_zones = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30),
    )

    if len(face_zones) == 0:
        return None

    if len(face_zones) >= 2:
        # Pick the largest face by width
        largest_idx = np.argmax(face_zones[:, 2])
        print("[detect_face] Warning: multiple faces detected — using largest.")
        return list(face_zones[largest_idx])

    return list(face_zones[0])


# ---------------------------------------------------------------------------
# 3. Large-box expansion (matching BaseLoader.face_detection logic exactly)
# ---------------------------------------------------------------------------

def apply_large_box(box, frame_shape) -> list:
    """
    Expand face bounding box by LARGE_BOX_COEF (1.5x) keeping centre fixed.

    Parameters
    ----------
    box : list  [x, y, w, h]
    frame_shape : tuple  (H, W, ...)

    Returns
    -------
    list [x, y, w, h] — integer coords, clamped to frame boundaries.
    """
    x, y, w, h = [float(v) for v in box]
    frame_h, frame_w = frame_shape[0], frame_shape[1]

    x = max(0.0, x - (LARGE_BOX_COEF - 1.0) / 2.0 * w)
    y = max(0.0, y - (LARGE_BOX_COEF - 1.0) / 2.0 * h)
    w = LARGE_BOX_COEF * w
    h = LARGE_BOX_COEF * h

    # Clamp to frame bounds
    x = min(x, frame_w - 1)
    y = min(y, frame_h - 1)
    w = min(w, frame_w - x)
    h = min(h, frame_h - y)

    return [int(x), int(y), int(w), int(h)]


# ---------------------------------------------------------------------------
# 4. Crop + resize all frames
# ---------------------------------------------------------------------------

def crop_and_resize_frames(frames: np.ndarray) -> np.ndarray:
    """
    Detect face on the first frame (static detection, DO_DYNAMIC_DETECTION=False),
    expand box 1.5x, crop every frame to that region, resize to (TARGET_H, TARGET_W).

    Parameters
    ----------
    frames : np.ndarray  (T, H, W, 3) uint8 RGB

    Returns
    -------
    np.ndarray  (T, 128, 128, 3) float64
    """
    face_box = detect_face(frames[0])

    if face_box is None:
        print("[crop_and_resize_frames] WARNING: No face detected — using full frame.")
        # [x, y, w, h] — full frame
        face_box = [0, 0, frames.shape[2], frames.shape[1]]
    else:
        face_box = apply_large_box(face_box, frames[0].shape)

    x, y, w, h = face_box
    T = frames.shape[0]
    resized = np.zeros((T, TARGET_H, TARGET_W, 3), dtype=np.float64)

    for i in range(T):
        frame = frames[i]
        # Crop: rows y→y+h, cols x→x+w  (mirrors crop_face_resize indexing)
        cropped = frame[max(y, 0):min(y + h, frame.shape[0]),
                        max(x, 0):min(x + w, frame.shape[1])]
        resized[i] = cv2.resize(cropped, (TARGET_W, TARGET_H),
                                 interpolation=cv2.INTER_AREA)

    return resized


# ---------------------------------------------------------------------------
# 5. Global z-score standardisation
# ---------------------------------------------------------------------------

def standardize(clip: np.ndarray) -> np.ndarray:
    """
    Global z-score over the entire (T, H, W, C) array.
    Exactly matches BaseLoader.standardized_data() — no axis argument,
    single global mean and std across all dimensions.

    NaN values (from zero-std clips) are replaced with 0.
    """
    out = clip - np.mean(clip)
    out = out / np.std(clip)
    out[np.isnan(out)] = 0.0
    return out


# ---------------------------------------------------------------------------
# 6. Sliding-window chunking
# ---------------------------------------------------------------------------

def make_chunks(frames: np.ndarray) -> list:
    """
    Slice the standardised video into overlapping chunks and transpose
    to DCHW format required by RhythmMamba.

    Parameters
    ----------
    frames : np.ndarray  (T, 128, 128, 3) float64 — already standardised

    Returns
    -------
    list of np.ndarray, each shape (CHUNK_LEN, 3, 128, 128) float32
    """
    T = frames.shape[0]
    chunks = []
    start = 0
    while start + CHUNK_LEN <= T:
        clip = frames[start : start + CHUNK_LEN]   # (160, 128, 128, 3)  NHWC
        clip = np.transpose(clip, (0, 3, 1, 2))    # (160, 3, 128, 128)  NCHW / DCHW
        chunks.append(clip.astype(np.float32))
        start += STRIDE

    print(f"[make_chunks] Created {len(chunks)} chunks "
          f"(chunk_len={CHUNK_LEN}, stride={STRIDE}, video_frames={T})")
    return chunks


# ---------------------------------------------------------------------------
# 7. Model loading
# ---------------------------------------------------------------------------

def load_model() -> torch.nn.Module:
    """
    Instantiate RhythmMamba and load pretrained checkpoint.

    Replicates the exact pattern from RhythmMambaTrainer.__init__:

        self.model = RhythmMamba().to(self.device)
        self.model = torch.nn.DataParallel(
            self.model, device_ids=list(range(config.NUM_OF_GPU_TRAIN)))
        self.model.load_state_dict(torch.load(checkpoint_path))

    For standalone inference we use device_ids=[0] on CUDA, or an empty
    list on CPU (DataParallel with no GPUs still works for compat).

    Returns
    -------
    torch.nn.Module in eval mode on DEVICE.
    """
    model = RhythmMamba().to(DEVICE)

    # Mirror the DataParallel wrapper used during training so the checkpoint
    # state_dict keys (prefixed with 'module.') match correctly.
    device_ids = [0] if DEVICE == "cuda" else []
    model = torch.nn.DataParallel(model, device_ids=device_ids)

    state_dict = torch.load(CHECKPOINT, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.eval()
    print(f"[load_model] Loaded '{CHECKPOINT}' → {DEVICE}")
    return model


# ---------------------------------------------------------------------------
# 8. Inference loop
# ---------------------------------------------------------------------------

def run_inference(model: torch.nn.Module, chunks: list) -> np.ndarray:
    """
    Run RhythmMamba on every chunk and concatenate BVP outputs.

    Per-chunk normalisation mirrors the test loop in RhythmMambaTrainer.test():

        pred_ppg_test = self.model(data_test)
        pred_ppg_test = (pred_ppg_test
                         - torch.mean(pred_ppg_test, axis=-1).view(-1, 1)
                         ) / torch.std(pred_ppg_test, axis=-1).view(-1, 1)

    Parameters
    ----------
    model  : RhythmMamba (DataParallel), eval mode
    chunks : list of np.ndarray, each (160, 3, 128, 128) float32

    Returns
    -------
    np.ndarray  shape (N_chunks * 160,) float32 — concatenated BVP waveform
    """
    bvp_segments = []

    with torch.no_grad():
        for chunk in chunks:
            # (160, 3, 128, 128) -> add batch dim -> (1, 160, 3, 128, 128)
            tensor = torch.from_numpy(chunk).unsqueeze(0).to(DEVICE)

            pred = model(tensor)  # output: (1, 160)

            # Per-sample z-score along time axis (dim=-1), keepdim for broadcast
            pred = (pred - pred.mean(dim=-1, keepdim=True)) \
                   / pred.std(dim=-1, keepdim=True)

            bvp_segments.append(
                pred.squeeze(0).cpu().numpy().astype(np.float32))

    full_bvp = np.concatenate(bvp_segments, axis=0)
    print(f"[run_inference] Done — BVP length: {len(full_bvp)} samples "
          f"({len(full_bvp) / FS:.1f}s at {FS} Hz)")
    return full_bvp


# ---------------------------------------------------------------------------
# 9. POS quality check over all chunks
# ---------------------------------------------------------------------------

def run_pos_check(chunks: list) -> dict:
    """
    Run the POS algorithm independently on each DCHW chunk to obtain a
    reference HR estimate for the quality gate.

    Parameters
    ----------
    chunks : list of np.ndarray, each (160, 3, 128, 128) float32 — DCHW

    Returns
    -------
    dict
        pos_hr          : float | None  — mean HR across valid chunks (BPM)
        n_valid_chunks  : int           — number of chunks with valid HR
    """
    valid_hrs = []
    for chunk in chunks:
        hr = pos_hr_from_standardized_clip(chunk, fs=FS)
        if hr is not None and 40.0 <= hr <= 180.0:
            valid_hrs.append(hr)

    pos_hr = float(np.mean(valid_hrs)) if valid_hrs else None
    return {
        "pos_hr":         pos_hr,
        "n_valid_chunks": len(valid_hrs),
    }


# ---------------------------------------------------------------------------
# 10. FFT HR — mirrors _calculate_fft_hr from evaluation/post_process.py
# ---------------------------------------------------------------------------

def _next_power_of_2(x: int) -> int:
    """Nearest power of 2 >= x (matches post_process._next_power_of_2)."""
    return 1 if x == 0 else 2 ** (x - 1).bit_length()


def compute_fft_hr(bvp: np.ndarray,
                   fs: float = FS,
                   low_pass: float = 0.75,
                   high_pass: float = 2.5) -> float:
    """
    Dominant HR via FFT periodogram — replicates _calculate_fft_hr in
    evaluation/post_process.py exactly.

        ppg_signal = np.expand_dims(ppg_signal, 0)
        N = _next_power_of_2(ppg_signal.shape[1])
        f_ppg, pxx_ppg = scipy.signal.periodogram(ppg_signal, fs=fs,
                                                   nfft=N, detrend=False)
        fmask_ppg = np.argwhere((f_ppg >= low_pass) & (f_ppg <= high_pass))
        mask_ppg  = np.take(f_ppg,   fmask_ppg)
        mask_pxx  = np.take(pxx_ppg, fmask_ppg)
        fft_hr    = np.take(mask_ppg, np.argmax(mask_pxx, 0))[0] * 60

    Parameters
    ----------
    bvp : np.ndarray  1-D BVP signal

    Returns
    -------
    float  HR in BPM
    """
    sig = np.expand_dims(bvp, 0)
    N = _next_power_of_2(sig.shape[1])
    f_ppg, pxx_ppg = scipy.signal.periodogram(sig, fs=fs, nfft=N, detrend=False)
    fmask = np.argwhere((f_ppg >= low_pass) & (f_ppg <= high_pass))
    mask_f   = np.take(f_ppg,   fmask)
    mask_pxx = np.take(pxx_ppg, fmask)
    fft_hr   = float(np.take(mask_f, np.argmax(mask_pxx, 0))[0] * 60)
    return fft_hr


# ---------------------------------------------------------------------------
# 11. Per-chunk BVP feature aggregation
# ---------------------------------------------------------------------------

def extract_features_per_chunk(full_bvp: np.ndarray, fs: float = FS) -> dict:
    """
    Split full BVP into 160-sample chunks, extract features per chunk,
    aggregate with median. Avoids HRV corruption from chunk boundary
    discontinuities in the concatenated signal.
    """
    chunk_size = 160
    n = len(full_bvp)
    n_chunks = n // chunk_size

    per_chunk = {
        "hr_bpm":        [],
        "ibi_mean_ms":   [],
        "ibi_std_ms":    [],
        "rmssd":         [],
        "sdnn":          [],
        "pnn50":         [],
        "resp_rate_bpm": [],
        "apg_ba_ratio":  [],
    }

    for i in range(n_chunks):
        chunk = full_bvp[i * chunk_size : (i + 1) * chunk_size]
        feats = extract_bvp_features(chunk, fs=fs)
        if feats is None:
            continue
        for key in per_chunk:
            val = feats.get(key)
            if val is not None:
                per_chunk[key].append(val)

    # Aggregate: median across chunks, None if fewer than 3 valid values
    aggregated = {}
    for key, vals in per_chunk.items():
        if len(vals) >= 3:
            aggregated[key] = float(np.median(vals))
        else:
            aggregated[key] = None

    valid_counts = [len(v) for v in per_chunk.values() if v]
    n_valid = min(valid_counts) if valid_counts else 0
    print(f"[extract_features_per_chunk] Aggregated from {n_chunks} chunks "
          f"({n_valid}+ valid per metric)")
    return aggregated


# ---------------------------------------------------------------------------
# 12. Main pipeline
# ---------------------------------------------------------------------------

def analyse_video(video_path: str) -> dict:
    """
    Full rPPG inference pipeline.

    Steps
    -----
    1. read_video          -> frames    (T, H, W, 3) uint8 RGB
    2. crop_and_resize     -> cropped   (T, 128, 128, 3) float64
    3. standardize         -> std       (T, 128, 128, 3) float64 z-scored
    4. make_chunks         -> chunks    list of (160, 3, 128, 128) float32
    5. load_model          -> model     RhythmMamba DataParallel eval
    6. run_inference       -> full_bvp  (N*160,) float32
    7. extract_bvp_features           -> clinical feature dict
    8. run_pos_check                  -> POS HR + valid chunk count
    9. compute_fft_hr      -> rm_hr    FFT-based HR from full BVP
    10. check_quality                 -> quality gate result
    11. assemble result dict

    Returns
    -------
    dict
    """
    print(f"\n{'='*60}")
    print(f"  PulseView rPPG Inference")
    print(f"  Video : {video_path}")
    print(f"  Device: {DEVICE}")
    print(f"{'='*60}\n")

    # -- 1. Read video -------------------------------------------------------
    frames = read_video(video_path)

    # -- 2. Face crop + resize → (T, 128, 128, 3) ---------------------------
    cropped = crop_and_resize_frames(frames)

    # -- 3. Global z-score standardisation -----------------------------------
    standardized = standardize(cropped)

    # -- 4. Sliding-window chunks → list of (160, 3, 128, 128) DCHW ---------
    chunks = make_chunks(standardized)
    if len(chunks) == 0:
        raise ValueError(
            f"Video too short: need >= {CHUNK_LEN} frames "
            f"({CHUNK_LEN / FS:.1f}s at {FS} Hz), got {len(frames)} frames.")

    # -- 5. Load model -------------------------------------------------------
    model = load_model()

    # -- 6. Inference → concatenated BVP ------------------------------------
    full_bvp = run_inference(model, chunks)

    # -- 7. Clinical features from BVP (per-chunk aggregation) ---------------
    features = extract_features_per_chunk(full_bvp, fs=FS)

    # -- 8. POS quality check ------------------------------------------------
    pos_result = run_pos_check(chunks)

    # -- 9. RhythmMamba FFT HR from full BVP --------------------------------
    try:
        rm_hr = compute_fft_hr(full_bvp.astype(np.float64))
    except Exception as exc:
        print(f"[analyse_video] FFT HR computation failed: {exc}")
        rm_hr = None

    # -- 10. Quality gate: compare RM vs POS HR ------------------------------
    if pos_result["pos_hr"] is not None and rm_hr is not None:
        quality = check_quality(rm_hr, pos_result["pos_hr"])
    else:
        quality = {"reliable": None, "divergence": None}

    # -- 11. Assemble result dict --------------------------------------------
    result = {
        "hr_bpm":             rm_hr,
        "ibi_mean_ms":        features["ibi_mean_ms"],
        "ibi_std_ms":         features["ibi_std_ms"],
        "rmssd":              features["rmssd"],
        "sdnn":               features["sdnn"],
        "pnn50":              features["pnn50"],
        "resp_rate_bpm":      features["resp_rate_bpm"],
        "apg_ba_ratio":       features["apg_ba_ratio"],
        "rhythmmamba_hr":     rm_hr,
        "pos_hr":             pos_result["pos_hr"],
        "pos_n_valid_chunks": pos_result["n_valid_chunks"],
        "divergence":         quality["divergence"],
        "reliable":           quality["reliable"],
        "n_chunks":           len(chunks),
        "n_frames":           len(frames),
        "bvp_signal":         full_bvp.tolist(),
    }

    return result


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PulseView rPPG Inference")
    parser.add_argument("--video", required=True,
                        help="Path to input video file")
    parser.add_argument("--out", default=None,
                        help="Optional path to save JSON output")
    args = parser.parse_args()

    result = analyse_video(args.video)

    print("\n=== PulseView Results ===")
    for k, v in result.items():
        if k != "bvp_signal":
            print(f"  {k}: {v}")

    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\nSaved to {args.out}")
