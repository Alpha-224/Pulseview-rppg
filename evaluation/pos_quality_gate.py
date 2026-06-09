"""
pos_quality_gate.py
-------------------
POS (Plane Orthogonal to Skin) quality gate for RhythmMamba inference.

Runs the classical POS algorithm (Wang et al., 2017) in parallel with
RhythmMamba to flag predictions where the two methods diverge significantly,
indicating potentially unreliable deep-learning estimates.

Because the DataLoader has already z-score standardised and spatially
normalised the clips, we recover an approximate relative-intensity RGB trace
by shifting the clip to a strictly positive range before computing the POS
spatial means — POS only depends on intra-window relative ratios (C_n), not
absolute pixel values, so this approximation is valid.

Functions
---------
pos_hr_from_standardized_clip(clip, fs)   -> float | None
compute_pos_hrs(predictions_dict, data_loader)  -> dict
check_quality(rhythmmamba_hr, pos_hr, threshold) -> dict
run_pos_quality_gate(predictions, labels, data_loader, config) -> None
"""

import math
import os

import numpy as np
import pandas as pd
import scipy.signal


# ---------------------------------------------------------------------------
# Internal helpers — replicating _bandpass from bvp_features.py locally so
# this module has zero circular imports.
# ---------------------------------------------------------------------------

def _bandpass(sig: np.ndarray, fs: float, low: float, high: float,
              order: int = 4) -> np.ndarray:
    """4th-order Butterworth bandpass filter."""
    nyq = fs / 2.0
    b, a = scipy.signal.butter(order, [low / nyq, high / nyq], btype='bandpass')
    return scipy.signal.filtfilt(b, a, sig.astype(np.float64))


def _fft_hr(bvp: np.ndarray, fs: float,
            low_hz: float = 0.75, high_hz: float = 2.5) -> float:
    """Return dominant HR frequency (BPM) via FFT periodogram."""
    bvp = np.expand_dims(bvp, 0)
    N = 1 if bvp.shape[1] == 0 else 2 ** (bvp.shape[1] - 1).bit_length()
    N = max(N, 64)
    freqs, pxx = scipy.signal.periodogram(bvp, fs=fs, nfft=N, detrend=False)
    mask = (freqs >= low_hz) & (freqs <= high_hz)
    if not np.any(mask):
        raise ValueError("No frequencies in HR band after masking.")
    peak_freq = freqs[mask][np.argmax(pxx[0][mask])]
    return float(peak_freq * 60.0)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def pos_hr_from_standardized_clip(clip: np.ndarray,
                                   fs: float = 30.0):
    """
    Estimate HR from a single z-score-standardised clip using POS.

    Parameters
    ----------
    clip : np.ndarray
        Shape (D, C, H, W) = (160, 3, 128, 128), floats — DCHW, z-score
        standardised output of BaseLoader with DATA_TYPE='Standardized'.
    fs : float
        Sampling frequency in Hz (default 30.0).

    Returns
    -------
    float | None
        Heart rate in BPM, or None on any failure.
    """
    try:
        clip = np.asarray(clip, dtype=np.float64)
        if clip.ndim != 4 or clip.shape[1] != 3:
            return None

        D, C, H, W = clip.shape   # C == 3 (RGB), already in DCHW

        # ------------------------------------------------------------------
        # Step 1: Shift to strictly positive range
        #   POS normalises by channel mean so only relative values matter.
        #   Shifting by global minimum preserves all ratios.
        # ------------------------------------------------------------------
        clip_pos = clip - clip.min()       # shape (D, 3, H, W), all >= 0
        clip_pos += 1e-6                   # avoid zero-mean channels

        # ------------------------------------------------------------------
        # Step 2: Spatial mean per frame per channel → (D, 3)
        #   Average over H and W dims (dims 2 and 3 after DCHW layout).
        # ------------------------------------------------------------------
        rgb_mean = clip_pos.mean(axis=(2, 3))   # (D, 3)

        # ------------------------------------------------------------------
        # Step 3: POS sliding-window algorithm (Wang et al., 2017)
        #   Sliding window length l = ceil(WinSec * fs)
        #   C_n = rgb_mean[m:n] / mean(rgb_mean[m:n], axis=0)
        #   S   = P * C_n.T    (projection matrix)
        #   h   = S[0] + (std(S[0])/std(S[1])) * S[1]   (tuning)
        # ------------------------------------------------------------------
        WinSec = 1.6
        N = rgb_mean.shape[0]
        H_acc = np.zeros(N, dtype=np.float64)
        l = math.ceil(WinSec * fs)

        P = np.array([[0, 1, -1],
                      [-2, 1, 1]], dtype=np.float64)   # 2×3 projection

        for n in range(N):
            m = n - l
            if m < 0:
                continue
            window = rgb_mean[m:n, :]                   # (l, 3)
            ch_mean = np.mean(window, axis=0)           # (3,)
            if np.any(ch_mean == 0):
                continue
            Cn = window / ch_mean                       # (l, 3), normalised
            S = P @ Cn.T                                # (2, l)
            std0, std1 = np.std(S[0]), np.std(S[1])
            if std1 == 0:
                continue
            h = S[0] + (std0 / std1) * S[1]            # (l,)
            h -= np.mean(h)
            H_acc[m:n] += h

        # ------------------------------------------------------------------
        # Step 4: Bandpass 0.75–2.5 Hz (4th order Butterworth)
        # ------------------------------------------------------------------
        if np.all(H_acc == 0):
            return None

        bvp = _bandpass(H_acc, fs, low=0.75, high=2.5, order=4)

        # ------------------------------------------------------------------
        # Step 5: FFT peak → HR in BPM
        # ------------------------------------------------------------------
        hr = _fft_hr(bvp, fs)
        return hr

    except Exception:
        return None


# ---------------------------------------------------------------------------

def compute_pos_hrs(predictions_dict: dict, data_loader) -> dict:
    """
    Run POS on every clip seen by the test DataLoader and average per subject.

    Parameters
    ----------
    predictions_dict : dict
        {subject_id: {sort_index: tensor}} — from RhythmMambaTrainer.test().
        Used only to know which subject IDs are expected.
    data_loader : torch.utils.data.DataLoader
        The test DataLoader (data_loader['test'] passed directly).

    Returns
    -------
    dict
        {subject_id (str): pos_hr_bpm (float | None)}
    """
    # Accumulate per-subject HR estimates across all clips
    hr_accum: dict = {sid: [] for sid in predictions_dict}

    try:
        for batch in data_loader:
            # batch = (data_tensor, label_tensor, filename_list, chunk_id_list)
            data_batch = batch[0]          # Tensor (N, D, C, H, W)
            filenames  = batch[2]          # list/tuple of subject IDs
            chunk_ids  = batch[3]          # list/tuple of chunk indices (str)

            N = data_batch.shape[0]
            for i in range(N):
                subj_id = filenames[i]
                if subj_id not in hr_accum:
                    hr_accum[subj_id] = []

                # clip shape: (D, C, H, W) on CPU as numpy
                clip = data_batch[i].cpu().numpy()   # (160, 3, 128, 128)
                hr = pos_hr_from_standardized_clip(clip, fs=30.0)
                if hr is not None and 40.0 <= hr <= 180.0:  # physiological range
                    hr_accum[subj_id].append(hr)

    except Exception as exc:
        print(f"[POS Quality Gate] DataLoader iteration failed: {exc}")

    # Average valid estimates per subject
    result = {}
    for sid, hrs in hr_accum.items():
        if hrs:
            result[sid] = float(np.mean(hrs))
        else:
            result[sid] = None

    return result


# ---------------------------------------------------------------------------

def check_quality(rhythmmamba_hr: float, pos_hr: float,
                  threshold: float = 10.0) -> dict:
    """
    Compare RhythmMamba and POS HR estimates.

    Parameters
    ----------
    rhythmmamba_hr : float
        HR in BPM from RhythmMamba.
    pos_hr : float
        HR in BPM from POS algorithm.
    threshold : float
        Maximum acceptable absolute divergence (BPM).  Default 10 BPM.

    Returns
    -------
    dict with keys:
        reliable        – bool
        rhythmmamba_hr  – float
        pos_hr          – float
        divergence      – float  (abs difference)
    """
    divergence = abs(rhythmmamba_hr - pos_hr)
    return {
        "reliable":       divergence <= threshold,
        "rhythmmamba_hr": float(rhythmmamba_hr),
        "pos_hr":         float(pos_hr),
        "divergence":     float(divergence),
    }


# ---------------------------------------------------------------------------

def run_pos_quality_gate(predictions: dict, labels: dict,
                          data_loader, config) -> None:
    """
    Full POS quality gate pipeline.

    1. Compute POS HR per subject from the test DataLoader clips.
    2. Compute RhythmMamba HR per subject via FFT on the concatenated BVP.
    3. Compare and print a quality report table.
    4. Save results to <config.LOG.PATH>/pos_quality_gate.csv.

    Parameters
    ----------
    predictions : dict
        {subject_id: {sort_index: Tensor(chunk_len, 1)}} from the test loop.
    labels : dict
        Same structure as predictions (ground-truth BVP chunks) — unused for
        HR computation here but kept in signature for future extension.
    data_loader : torch.utils.data.DataLoader
        The test DataLoader (already iterated once — will be iterated again).
    config : CfgNode
        RhythmMamba config object.  Uses config.LOG.PATH and config.TEST.DATA.FS.
    """
    from evaluation.post_process import _calculate_fft_hr, _detrend

    fs = float(getattr(getattr(config, 'TEST', None), 'DATA', None) and
               config.TEST.DATA.FS or 30.0)
    # Safer attribute access for fs
    try:
        fs = float(config.TEST.DATA.FS)
    except Exception:
        fs = 30.0

    print("\n[POS Quality Gate] Computing POS HR estimates …")

    # ------------------------------------------------------------------
    # 1. POS HR per subject
    # ------------------------------------------------------------------
    pos_hrs = compute_pos_hrs(predictions, data_loader)

    # ------------------------------------------------------------------
    # 2. RhythmMamba HR per subject (FFT on full concatenated BVP)
    # ------------------------------------------------------------------
    rm_hrs: dict = {}
    for subj_id, chunks in predictions.items():
        try:
            sorted_chunks = [chunks[k].cpu().numpy().flatten()
                             for k in sorted(chunks.keys())]
            full_bvp = np.concatenate(sorted_chunks).astype(np.float64)
            # Detrend then FFT (mirrors calculate_metric_per_video pipeline)
            full_bvp = _detrend(full_bvp, 100)
            full_bvp = _bandpass(full_bvp, fs, low=0.75, high=2.5, order=4)
            rm_hrs[subj_id] = _fft_hr(full_bvp, fs)
        except Exception as exc:
            rm_hrs[subj_id] = None
            print(f"[POS Quality Gate] RhythmMamba HR failed for {subj_id}: {exc}")

    # ------------------------------------------------------------------
    # 3. Quality check + report table
    # ------------------------------------------------------------------
    col_w = [14, 10, 10, 12, 10]   # column widths
    header = (f"{'subject_id':<{col_w[0]}} {'RM_HR':>{col_w[1]}} "
              f"{'POS_HR':>{col_w[2]}} {'divergence':>{col_w[3]}} "
              f"{'reliable':>{col_w[4]}}")
    print("\n" + "=" * sum(col_w))
    print(header)
    print("-" * sum(col_w))

    rows = []
    all_subjects = sorted(set(list(rm_hrs.keys()) + list(pos_hrs.keys())))
    for sid in all_subjects:
        rm_hr  = rm_hrs.get(sid)
        pos_hr = pos_hrs.get(sid)

        if rm_hr is not None and pos_hr is not None:
            qc = check_quality(rm_hr, pos_hr)
            reliable_str  = "YES" if qc["reliable"] else "NO"
            divergence_str = f"{qc['divergence']:.2f}"
            rm_str  = f"{rm_hr:.2f}"
            pos_str = f"{pos_hr:.2f}"
        else:
            reliable_str   = "N/A"
            divergence_str = "N/A"
            rm_str  = f"{rm_hr:.2f}" if rm_hr is not None else "N/A"
            pos_str = f"{pos_hr:.2f}" if pos_hr is not None else "N/A"
            qc = {"reliable": None, "divergence": None,
                  "rhythmmamba_hr": rm_hr, "pos_hr": pos_hr}

        print(f"{sid:<{col_w[0]}} {rm_str:>{col_w[1]}} "
              f"{pos_str:>{col_w[2]}} {divergence_str:>{col_w[3]}} "
              f"{reliable_str:>{col_w[4]}}")

        rows.append({
            "subject_id":     sid,
            "rhythmmamba_hr": rm_hr,
            "pos_hr":         pos_hr,
            "divergence":     qc["divergence"],
            "reliable":       qc["reliable"],
        })

    print("=" * sum(col_w))

    # ------------------------------------------------------------------
    # 4. Save CSV
    # ------------------------------------------------------------------
    try:
        out_path = os.path.join(config.LOG.PATH, "pos_quality_gate.csv")
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        df = pd.DataFrame(rows)
        cols = ["subject_id", "rhythmmamba_hr", "pos_hr", "divergence", "reliable"]
        df = df[cols]
        df.to_csv(out_path, index=False)
        print(f"[POS Quality Gate] Saved report → {out_path}\n")
    except Exception as exc:
        print(f"[POS Quality Gate] CSV save failed: {exc}")
