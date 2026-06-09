# PulseView — rPPG Cardiovascular Metrics Pipeline

A proof-of-concept pipeline for extracting cardiovascular metrics from facial video using remote photoplethysmography (rPPG). Built during an internship at Twin Health as a research project to evaluate the feasibility of contactless vital sign estimation as a complement to their existing sensor stack.

## What it does

The system takes a short facial video (60-90 seconds), detects and tracks the face, and extracts subtle periodic color changes in the skin caused by blood pulsing through facial capillaries. From this signal it estimates:

- Heart rate (HR)
- Inter-beat intervals (IBI)
- HRV metrics — RMSSD, SDNN, pNN50
- Respiratory rate
- APG b/a ratio (arterial stiffness proxy)
- Signal quality via a parallel classical algorithm (POS)

A React frontend called PulseView provides both a patient-facing summary view and a detailed clinical view with waveform and spectrum visualizations.

## Architecture

```
facial video
     ↓
Haar Cascade face detection → 128×128 crop → global z-score normalization
     ↓
RhythmMamba (AAAI 2025, Mamba SSM) — sliding window inference (160 frames, stride 30)
     ↓
BVP waveform → clinical feature extraction (bvp_features.py)
     ↓
POS (Wang 2017) quality gate running in parallel — flags sessions where
classical and deep learning HR estimates diverge > 10 bpm
     ↓
FastAPI server → PulseView React frontend
```

**Model:** [RhythmMamba](https://github.com/zizheng-guo/RhythmMamba) — a Mamba SSM-based rPPG model from AAAI 2025 with linear time complexity. Pretrained checkpoint (`PURE_cross_RhythmMamba.pth`) from the original authors, trained on the PURE dataset.

## Validation

Evaluated on UBFC-rPPG Dataset 2 (42 subjects, subject-level train/test split):

| Checkpoint | MAE (bpm) | RMSE | Pearson | SNR (dB) |
|---|---|---|---|---|
| Pretrained (PURE_cross_RhythmMamba.pth) | **0.540** | 0.731 | 0.998 | 8.43 |
| Fine-tuned on UBFC (20 epochs) | 0.675 | 0.948 | 0.996 | 7.81 |

Fine-tuning on UBFC degraded performance — the pretrained checkpoint generalizes better, likely because UBFC (42 subjects, single controlled condition) is too small and homogeneous to improve on a model already trained on a diverse multi-motion dataset.

**Real-world test:** Single subject (Fitzpatrick V, laptop webcam, office lighting):
- RhythmMamba HR: 69.9 bpm
- POS HR: 66.3 bpm  
- Garmin ground truth: 66 bpm
- POS divergence: 3.6 bpm → Reliable

## Limitations

- Intra-dataset evaluation only. Cross-dataset validation (PURE, MMPD) was not completed due to dataset access constraints.
- HRV metrics (RMSSD, SDNN, pNN50) are computed from per-chunk peak detection on ~5.3s windows and should be treated as experimental. Short-window HRV from rPPG is an open research problem.
- The pretrained checkpoint was trained predominantly on lighter skin tones (Fitzpatrick I-III). Performance on darker skin tones (IV-VI) is unvalidated — a known limitation of most publicly available rPPG datasets.
- The checkpoint (`PURE_cross_RhythmMamba.pth`) is not included in this repo. It is the original authors' weights trained on the PURE dataset (academic/non-commercial license). Download it from the [RhythmMamba repo](https://github.com/zizheng-guo/RhythmMamba) and place it at `RhythmMamba/PreTrainedModels/PURE_cross_RhythmMamba.pth`.

## Setup

This project was developed on WSL2 Ubuntu with an RTX 4060 (8GB VRAM). The inference pipeline requires CUDA.

**Dependencies:**

Clone the external repos alongside this one:
```bash
git clone https://github.com/zizheng-guo/RhythmMamba
git clone https://github.com/ubicomplab/rPPG-Toolbox
```

Create a virtual environment and install dependencies:
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

`mamba-ssm` and `causal-conv1d` need to be compiled from source — follow the setup instructions in the RhythmMamba repo.

**Frontend:**
```bash
cd pulseview
npm install
npm run dev
```

**Backend:**
```bash
source venv/bin/activate
uvicorn api.server:app --host 0.0.0.0 --port 8000
```

## Project structure

```
├── inference/
│   └── infer.py              standalone inference script
├── api/
│   └── server.py             FastAPI server with FFmpeg transcoding
├── evaluation/
│   ├── bvp_features.py       BVP → clinical features extraction
│   └── pos_quality_gate.py   POS parallel quality gate
├── pulseview/                React/Vite frontend
├── configs/
│   └── UBFC_FINETUNE_RHYTHMMAMBA.yaml
├── training_log.txt          full 20-epoch training log
└── requirements.txt
```

## Context

Built as part of a research internship at Twin Health (digital metabolic health platform). The goal was to evaluate rPPG as a contactless complement to their existing sensor stack (CGM, smartwatch, BP cuff) for periodic cardiovascular snapshots during patient check-ins.

The longer-term architecture proposed in the accompanying research report includes a second module for PTT-based blood pressure estimation using a LightGBM → CNN+LSTM pipeline, pending access to appropriate training data (MIMIC-III Waveform, VitalDB).

## References

- Guo et al., "RhythmMamba: Fast Remote Physiological Measurement with Arbitrary Length Videos", AAAI 2025
- Wang et al., "Algorithmic Principles of Remote PPG", IEEE TBIOM 2017 (POS algorithm)
- Stricker et al., UBFC-rPPG Dataset
