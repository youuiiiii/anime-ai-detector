# AI vs. Human Anime Image Classifier

Undergraduate thesis project that classifies anime illustrations as AI-generated or human-made using **ResNet-18** with **2D-DCT / 2D-FFT** frequency representations in **PyTorch**, served through a **Streamlit** app.

## Overview

- **Dataset:** 135,262 images curated from AnimeDL-2M with perceptual-hash deduplication, split about 70/15/15 (20,445 test images).
- **Models:** ResNet-18 RGB baseline, ResNet-18 + DCT/FFT (grayscale), and ResNet-18 + RGB-channel DCT/FFT.
- **Result:** ResNet-18 + FFT RGB reached 97.54% test accuracy and 0.9657 macro F1-score in the thesis evaluation.

## Run Locally

```bash
conda env create -f environment.yml
conda activate thesis_cnn_dct_env
streamlit run app.py
```

Or install with `pip install -r requirements.txt`.

## Files

- `app.py` — Streamlit interface with cached model loading for CPU/GPU inference
- `models.py` — ResNet-18 and frequency-input model definitions plus prediction helpers
- `artifacts/<model>/` — Model weights (`best_model.pth`) and test metrics for each variant
