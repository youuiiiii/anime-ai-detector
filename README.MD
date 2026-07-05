# Anime AI vs Human Detector Deployment

Deployment ini menyediakan demo Streamlit untuk memilih dan membandingkan model eksperimen:

- ResNet18 baseline
- ResNet18 + DCT
- ResNet18 + DCT RGB
- ResNet18 + FFT
- ResNet18 + FFT RGB

## Run

```powershell
conda env create -f environment.yml
conda activate thesis_cnn_dct_env
.\run_demo.ps1
```

App menampilkan prediksi, confidence, probabilitas kelas, accuracy, precision, recall, F1-score, weighted metrics, dan classification report per kelas dari folder `Project\results`.
