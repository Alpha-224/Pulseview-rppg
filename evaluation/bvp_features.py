"""
bvp_features.py
---------------
Clinical feature extraction from a raw BVP (photoplethysmogram) waveform
predicted by RhythmMamba.

Functions
---------
extract_bvp_features(bvp, fs)  -> dict | None
save_features_csv(features_by_subject, output_path) -> None
"""

import numpy as np
import scipy.signal
import pandas as pd


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _bandpass(signal: np.ndarray, fs: float, low: float, high: float,
              order: int = 4) -> np.ndarray:
    """4th-order Butterworth bandpass filter."""
    nyq = fs / 2.0
    b, a = scipy.signal.butter(order, [low / nyq, high / nyq], btype='bandpass')
    return scipy.signal.filtfilt(b, a, signal.astype(np.float64))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_bvp_features(bvp: np.ndarray, fs: float = 30.0):
    """
    Extract clinical features from a raw BVP waveform.

    Parameters
    ----------
    bvp : np.ndarray
        1-D array of BVP amplitudes (arbitrary units, standardised output of
        RhythmMamba).  Length should be at least 3 × fs samples.
    fs : float
        Sampling frequency in Hz (default 30.0).

    Returns
    -------
    dict with keys:
        hr_bpm          – mean heart rate in beats per minute
        ibi_mean_ms     – mean inter-beat interval in milliseconds
        ibi_std_ms      – std of IBI sequence (alias for SDNN, ms)
        rmssd           – root-mean-square of successive IBI differences (ms)
        sdnn            – std of IBI sequence (ms)
        pnn50           – % of consecutive IBI differences > 50 ms
        resp_rate_bpm   – estimated respiratory rate (breaths / min)
        apg_ba_ratio    – APG b/a ratio (second derivative of BVP)

    All values may be None if the metric cannot be computed (e.g. too few
    peaks detected).  Returns None for the entire dict only when the input
    signal is too short to process at all.
    """
    bvp = np.asarray(bvp, dtype=np.float64).flatten()

    # Require at least 3 seconds of data
    if len(bvp) < int(3 * fs):
        return None

    result = {
        "hr_bpm":        None,
        "ibi_mean_ms":   None,
        "ibi_std_ms":    None,
        "rmssd":         None,
        "sdnn":          None,
        "pnn50":         None,
        "resp_rate_bpm": None,
        "apg_ba_ratio":  None,
    }

    # ------------------------------------------------------------------
    # 1. Detrend (remove slow baseline drift)
    # ------------------------------------------------------------------
    try:
        bvp_detrended = scipy.signal.detrend(bvp)
    except Exception:
        bvp_detrended = bvp.copy()

    # ------------------------------------------------------------------
    # 2. HR band: bandpass 0.75–2.5 Hz
    # ------------------------------------------------------------------
    try:
        bvp_hr = _bandpass(bvp_detrended, fs, low=0.75, high=2.5)
    except Exception:
        bvp_hr = bvp_detrended.copy()

    # ------------------------------------------------------------------
    # 3. Peak detection
    # ------------------------------------------------------------------
    try:
        min_distance = int(fs * 0.5)   # no two peaks closer than 0.5 s
        peaks, _ = scipy.signal.find_peaks(
            bvp_hr,
            distance=min_distance,
            prominence=0.6,
            height=np.mean(bvp_hr),
            wlen=int(fs * 10)
        )
        # Physiological IBI filter: discard peaks that produce IBIs
        # outside 40-180 bpm range (333ms-1500ms).
        # This removes false peaks at chunk boundaries.
        if len(peaks) >= 2:
            ibi_samples = np.diff(peaks)
            ibi_ms_raw  = ibi_samples / fs * 1000.0
            valid_mask  = (ibi_ms_raw >= 333.0) & (ibi_ms_raw <= 1500.0)
            # Keep only peaks that produce valid IBIs on both sides
            # A peak is valid if the IBI before AND after it is valid
            # (first and last peaks get one-sided check)
            keep = np.ones(len(peaks), dtype=bool)
            for i in range(len(valid_mask)):
                if not valid_mask[i]:
                    keep[i]     = False   # discard left peak of bad IBI
                    keep[i + 1] = False   # discard right peak of bad IBI
            peaks = peaks[keep]
    except Exception:
        peaks = np.array([], dtype=int)

    # ------------------------------------------------------------------
    # 4. HR from mean IBI  (requires >= 2 peaks)
    # ------------------------------------------------------------------
    # Use median instead of mean for robustness against residual outlier IBIs
    if len(peaks) >= 2:
        try:
            ibi_samples = np.diff(peaks)
            ibi_ms      = ibi_samples / fs * 1000.0
            ibi_mean_ms = float(np.median(ibi_ms))   # median more robust than mean
            hr_bpm      = 60_000.0 / ibi_mean_ms
            result["hr_bpm"]      = hr_bpm
            result["ibi_mean_ms"] = float(np.mean(ibi_ms))  # report mean for IBI mean
        except Exception:
            pass
    elif len(peaks) == 1:
        # Can still estimate HR from single peak position is not meaningful;
        # fall back to FFT-based estimate
        pass

    # ------------------------------------------------------------------
    # 5. HRV metrics  (require ≥ 2 IBI intervals, i.e. ≥ 3 peaks)
    # ------------------------------------------------------------------
    if len(peaks) >= 3:
        try:
            ibi_samples = np.diff(peaks)
            ibi_ms      = ibi_samples / fs * 1000.0

            sdnn = float(np.std(ibi_ms, ddof=1))
            result["sdnn"]       = sdnn
            result["ibi_std_ms"] = sdnn   # alias

            successive_diff = np.diff(ibi_ms)
            rmssd = float(np.sqrt(np.mean(successive_diff ** 2)))
            result["rmssd"] = rmssd

            nn50  = int(np.sum(np.abs(successive_diff) > 50.0))
            pnn50 = float(nn50 / len(successive_diff) * 100.0)
            result["pnn50"] = pnn50
        except Exception:
            pass

    # ------------------------------------------------------------------
    # 6. Respiratory rate: bandpass 0.1–0.5 Hz on detrended signal
    # ------------------------------------------------------------------
    try:
        # Need sufficient signal length for 0.1 Hz filter (≥ ~10 s recommended)
        if len(bvp_detrended) >= int(10 * fs):
            bvp_resp = _bandpass(bvp_detrended, fs, low=0.1, high=0.5, order=2)
        else:
            bvp_resp = _bandpass(bvp_detrended, fs, low=0.1, high=0.5, order=1)

        resp_min_dist = int(fs * 2.0)  # breaths no faster than 30/min → 2 s apart
        resp_peaks, _ = scipy.signal.find_peaks(bvp_resp, distance=resp_min_dist)

        if len(resp_peaks) >= 2:
            resp_ibi_s = np.diff(resp_peaks) / fs
            resp_rate  = float(60.0 / np.mean(resp_ibi_s))
            result["resp_rate_bpm"] = resp_rate
    except Exception:
        pass

    # ------------------------------------------------------------------
    # 7. VPG / APG — b/a ratio of the acceleration plethysmogram
    #    APG = second derivative of the HR-band BVP
    #    b/a ratio: amplitude of the b-wave (negative dip after 'a' peak)
    #               divided by amplitude of the 'a' peak
    # ------------------------------------------------------------------
    try:
        vpg = np.gradient(bvp_hr)         # first derivative  (VPG)
        apg = np.gradient(vpg)            # second derivative (APG)

        # The 'a' wave is the first prominent positive peak of APG
        a_peaks, _ = scipy.signal.find_peaks(apg, distance=int(fs * 0.5))
        # The 'b' wave is the first prominent negative trough after 'a'
        b_troughs, _ = scipy.signal.find_peaks(-apg, distance=int(fs * 0.5))

        if len(a_peaks) >= 1 and len(b_troughs) >= 1:
            # Match first b-trough that comes after first a-peak
            a_idx = a_peaks[0]
            b_candidates = b_troughs[b_troughs > a_idx]
            if len(b_candidates) >= 1:
                b_idx = b_candidates[0]
                a_amp = float(apg[a_idx])
                b_amp = float(apg[b_idx])
                if a_amp != 0.0:
                    result["apg_ba_ratio"] = b_amp / a_amp
    except Exception:
        pass

    return result


# ---------------------------------------------------------------------------

def save_features_csv(features_by_subject: dict, output_path: str) -> None:
    """
    Persist per-subject clinical features to a CSV file.

    Parameters
    ----------
    features_by_subject : dict
        {subject_id (str): feature_dict (dict)}  as returned by
        extract_bvp_features().
    output_path : str
        Absolute or relative path for the output CSV file.  Parent
        directories will be created if they do not exist.
    """
    import os

    if not features_by_subject:
        print("[save_features_csv] No features to save — skipping.")
        return

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    rows = []
    for subject_id, feats in features_by_subject.items():
        if feats is None:
            continue
        row = {"subject_id": subject_id}
        row.update(feats)
        rows.append(row)

    if not rows:
        print("[save_features_csv] All feature dicts were None — skipping.")
        return

    df = pd.DataFrame(rows)
    # Ensure subject_id is the first column
    cols = ["subject_id"] + [c for c in df.columns if c != "subject_id"]
    df = df[cols]

    df.to_csv(output_path, index=False)
    print(f"[BVP Features] Saved {len(df)} subject(s) → {output_path}")
