# Phase 2: Core ML & Feature Engineering

This phase builds the robust PyTorch intelligence layer of Detect-Synth. We will implement the dual-domain feature extractor, the EfficientNet-TCN hybrid model, and the training loop with telephony data augmentation.

## Proposed Changes

### [backend] Component

#### [NEW] [features.py](file:///Users/apple/Documents/DetectSynth/backend/features.py)
- Implements `TelephonyFeatureFusionEngine`.
- Extracts Log-Mel Spectrogram and LFCC.
- Fuses them into a `[2, 64, 32]` tensor.
- Handles dynamic hardware resolution.

#### [NEW] [model.py](file:///Users/apple/Documents/DetectSynth/backend/model.py)
- Implements `DetectSynthNet`.
- Modified EfficientNet-B0 backbone for spatial artifact detection.
- Dilated 1D Causal TCN head for temporal prosody evaluation.
- Implements conditional Grad-CAM backward pass (only executed if score ≥ 0.75).

#### [NEW] [train.py](file:///Users/apple/Documents/DetectSynth/backend/train.py)
- Full training loop designed for the **ASVspoof 2019 LA** dataset.
- Implements on-the-fly telephony augmentation (8kHz downsampling, G.711 $\mu$-law simulation, packet loss, noise).
- Exports the final trained model using INT8 dynamic quantization to `weights/detect_synth_int8.pth`.

---

## Action Required From You (The User)

To train this model to a production standard, you will need to provide the data. As an engineer, you won't write the training code (I will do that), but you manage the data pipelines and infrastructure.

**What you need to do:**
1. **Download the Dataset:** We will use the **ASVspoof 2019 LA** (Logical Access) dataset. It is free and publicly available for research.
   - You can get it from the official ASVspoof website or standard academic repositories (like Edinburgh DataShare).
   - *Note: If you don't want to download the massive 25GB dataset right now, I can write a script to generate a small "dummy" dataset so we can verify the training pipeline works end-to-end, and you can train on the real data later.*
2. **Train the Model:** Once I write `train.py`, you will run it. 
   - You can run it locally on your Mac (using the `mps` backend for speed).
   - Alternatively, you can run it on a free Google Colab T4 GPU for faster training.

---

## Open Questions

1. **Dataset Strategy for Now:** Do you want to download the real ASVspoof dataset right now, or should I write a quick script to generate a small synthetic "dummy" dataset just to test that the pipeline works end-to-end today?
2. **Doc Updates:** I will also quickly patch `MODEL_CARD.md` and `DEPLOYMENT_AND_SETUP.md` to reflect the ASVspoof dataset and free deployment options we discussed.

Please review and click **Proceed** (or let me know your answer to the dataset question) and I will immediately write the pristine, 40-LPA grade PyTorch code.
