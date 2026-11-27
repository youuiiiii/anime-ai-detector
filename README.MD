# AI vs. Human Anime Image Classifier

Undergraduate thesis deployment repository for classifying AI-generated vs. human-created anime illustrations using **ResNet-18** and **2D-DCT / 2D-FFT** frequency representations in **PyTorch**, served via **Streamlit**.

## Overview

- **Dataset:** Curated 135,262-image subset of AnimeDL-2M after perceptual-hash deduplication, split 70/15/15 (20,445 test images).
- **Models Evaluated:** Spatial ResNet-18 RGB baseline vs. ResNet-18 + RGB-channel 2D-DCT and 2D-FFT across 3 random seeds (`42`, `123`, `2026`).
- **Results:** `ResNet-18 + DCT RGB` achieved **97.75% mean test accuracy** (**0.9686 macro F1**, **98.59% AI-class recall**), and findings were compiled into an IJ-AI journal manuscript.

## Run Locally

```bash
conda env create -f environment.yml
conda activate thesis_cnn_dct_env
streamlit run app.py
```

## Files

- `app.py` — Streamlit web interface with cached PyTorch model loading for CPU/GPU inference
- `models.py` — ResNet-18 and `ResNet18WithDCT` model definitions and prediction helpers
- `best_resnet18_anime_ai_detector.pth` / `best_resnet18_dct_anime_ai_detector.pth` — Saved model weights
