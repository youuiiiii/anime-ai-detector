from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image

from models import CLASS_NAMES, build_model, predict_image


# =========================================================
# Config
# =========================================================

st.set_page_config(
    page_title="Demo Klasifikasi Anime AI vs Human",
    page_icon="🧠",
    layout="wide",
)

APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent
ARTIFACTS_DIR = APP_DIR / "artifacts"
RESULTS_DIR = ROOT_DIR / "Project" / "results"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_model_dir(folder_name: str) -> Path:
    local_artifact = ARTIFACTS_DIR / folder_name
    if (local_artifact / "best_model.pth").exists():
        return local_artifact
    return RESULTS_DIR / folder_name


MODEL_OPTIONS = {
    "ResNet18 + DCT RGB": {
        "mode": "dct_rgb",
        "folder": resolve_model_dir("resnet18_dct_rgb"),
    },
    "ResNet18 + FFT RGB": {
        "mode": "fft_rgb",
        "folder": resolve_model_dir("resnet18_fft_rgb"),
    },
    "ResNet18 Baseline": {
        "mode": "resnet",
        "folder": resolve_model_dir("resnet18"),
    },
    "ResNet18 + DCT": {
        "mode": "dct",
        "folder": resolve_model_dir("resnet18_dct"),
    },
    "ResNet18 + FFT": {
        "mode": "fft",
        "folder": resolve_model_dir("resnet18_fft"),
    },
}


# =========================================================
# Helpers
# =========================================================

def model_checkpoint(model_info: dict) -> Path:
    return model_info["folder"] / "best_model.pth"


def model_metrics_path(model_info: dict) -> Path:
    return model_info["folder"] / "test_metrics.json"


def model_report_path(model_info: dict) -> Path:
    return model_info["folder"] / "test_classification_report.json"


def read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def percent(value: float | int | None) -> str:
    if value is None:
        return "-"
    return f"{float(value) * 100:.2f}%"


def millis(value: float | int | None) -> str:
    if value is None:
        return "-"
    return f"{float(value) * 1000:.2f} ms"


def list_demo_images() -> list[tuple[str, Path]]:
    dataset_root = ROOT_DIR / "Project" / "dataset" / "test"
    if not dataset_root.exists():
        return []

    samples: list[tuple[str, Path]] = []

    for label in ["ai", "human"]:
        folder = dataset_root / label
        if not folder.exists():
            continue

        for image_path in sorted(folder.glob("*"))[:6]:
            if image_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                samples.append((f"{label.upper()} sample - {image_path.name}", image_path))

    return samples


def report_rows(report: dict) -> list[dict]:
    rows = []

    for label in ["ai", "human", "macro avg", "weighted avg"]:
        values = report.get(label)
        if not isinstance(values, dict):
            continue

        rows.append({
            "Kelas": label,
            "Precision": percent(values.get("precision")),
            "Recall": percent(values.get("recall")),
            "F1-score": percent(values.get("f1-score")),
            "Support": int(values.get("support", 0)),
        })

    return rows


def reset_prediction() -> None:
    st.session_state.prediction_result = None


# =========================================================
# Frequency visualization
# =========================================================

def normalize_map(array: np.ndarray) -> np.ndarray:
    array = array.astype(np.float32)
    min_value = float(array.min())
    max_value = float(array.max())

    if max_value - min_value < 1e-8:
        return np.zeros_like(array, dtype=np.float32)

    return (array - min_value) / (max_value - min_value)


def image_to_gray_64(image_pil: Image.Image) -> np.ndarray:
    gray = image_pil.convert("L").resize((64, 64), Image.Resampling.LANCZOS)
    return np.asarray(gray).astype(np.float32) / 255.0


@st.cache_data(show_spinner=False)
def dct_matrix(size: int = 64) -> np.ndarray:
    """DCT-II orthonormal matrix implemented with NumPy only."""
    k = np.arange(size).reshape(-1, 1)
    n = np.arange(size).reshape(1, -1)

    matrix = np.cos(np.pi * (2 * n + 1) * k / (2 * size))
    matrix[0, :] *= np.sqrt(1.0 / size)
    matrix[1:, :] *= np.sqrt(2.0 / size)

    return matrix.astype(np.float32)


def make_dct_magnitude(image_pil: Image.Image) -> np.ndarray:
    gray = image_to_gray_64(image_pil)
    transform = dct_matrix(64) @ gray @ dct_matrix(64).T
    transform[0, 0] = 0.0
    magnitude = np.log1p(np.abs(transform))
    return normalize_map(magnitude)


def make_fft_magnitude(image_pil: Image.Image) -> np.ndarray:
    gray = image_to_gray_64(image_pil)
    spectrum = np.fft.fftshift(np.fft.fft2(gray))
    magnitude = np.log1p(np.abs(spectrum))
    return normalize_map(magnitude)


def make_fft_phase(image_pil: Image.Image) -> np.ndarray:
    gray = image_to_gray_64(image_pil)
    spectrum = np.fft.fftshift(np.fft.fft2(gray))
    phase = np.angle(spectrum)
    return normalize_map(phase)


# =========================================================
# Model
# =========================================================

def _load_checkpoint(path: Path, map_location: torch.device) -> dict:
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)


@st.cache_resource(show_spinner=False)
def load_selected_model(checkpoint_path: str, mode: str):
    checkpoint = _load_checkpoint(Path(checkpoint_path), DEVICE)
    class_names = checkpoint.get("class_names", CLASS_NAMES)

    model = build_model(mode=mode, num_classes=len(class_names))
    state_dict = checkpoint.get("model_state_dict", checkpoint)

    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    return model, class_names


def run_prediction(image_pil: Image.Image, checkpoint_path: Path, mode: str) -> tuple[dict, list[str], float]:
    model, class_names = load_selected_model(str(checkpoint_path), mode)

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    start_time = time.perf_counter()
    result = predict_image(
        image_pil=image_pil,
        model=model,
        device=DEVICE,
        mode=mode,
    )

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    elapsed_seconds = time.perf_counter() - start_time
    return result, class_names, elapsed_seconds


# =========================================================
# State
# =========================================================

if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None


# =========================================================
# Sidebar controls
# =========================================================

demo_images = list_demo_images()
demo_labels = ["Tidak memakai sample"] + [label for label, _ in demo_images]
demo_map = {label: path for label, path in demo_images}

st.sidebar.title("Panel Demo")

selected_model_label = st.sidebar.selectbox(
    "Pilih model",
    list(MODEL_OPTIONS.keys()),
    index=0,
    on_change=reset_prediction,
)

selected_model = MODEL_OPTIONS[selected_model_label]
selected_mode = selected_model["mode"]
checkpoint_path = model_checkpoint(selected_model)
checkpoint_available = checkpoint_path.exists()

metrics = read_json(model_metrics_path(selected_model))
report = read_json(model_report_path(selected_model))

selected_sample = st.sidebar.selectbox(
    "Sample lokal",
    demo_labels,
    index=0,
    on_change=reset_prediction,
)

uploaded_file = st.sidebar.file_uploader(
    "Upload gambar",
    type=["jpg", "jpeg", "png", "webp"],
    on_change=reset_prediction,
)

predict_clicked = st.sidebar.button(
    "Prediksi",
    type="primary",
    disabled=not checkpoint_available,
    use_container_width=True,
)

st.sidebar.divider()
st.sidebar.write(f"**Model:** {selected_model_label}")
st.sidebar.write(f"**Device:** {DEVICE}")

if not checkpoint_available:
    st.sidebar.error("Checkpoint untuk model ini tidak ditemukan.")

with st.sidebar.expander("Detail teknis"):
    st.write(f"Mode: `{selected_mode}`")
    st.write(f"Test samples: `{metrics.get('num_test_samples', '-')}`")
    st.write(f"Inferensi/gambar evaluasi: `{millis(metrics.get('inference_time_per_image_seconds'))}`")
    st.write(f"Checkpoint: `{checkpoint_path}`")


# =========================================================
# Image source
# =========================================================

image = None
image_source = None

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    image_source = uploaded_file.name
elif selected_sample in demo_map:
    image = Image.open(demo_map[selected_sample]).convert("RGB")
    image_source = selected_sample


if predict_clicked:
    if image is None:
        st.session_state.prediction_result = None
        st.warning("Pilih sample atau upload gambar dulu.")
    else:
        with st.spinner("Memproses prediksi..."):
            result, class_names, elapsed_seconds = run_prediction(
                image_pil=image,
                checkpoint_path=checkpoint_path,
                mode=selected_mode,
            )

        st.session_state.prediction_result = {
            "result": result,
            "class_names": class_names,
            "source": image_source,
            "model_label": selected_model_label,
            "elapsed_seconds": elapsed_seconds,
        }


# =========================================================
# Main page
# =========================================================

st.title("Demo Klasifikasi Gambar Anime AI dan Human")
st.caption("Demo inferensi model ResNet18 dengan fitur RGB, DCT, dan FFT.")

top_left, top_right = st.columns([1.25, 1.0], gap="large")

with top_left:
    st.subheader("Input dan Representasi Frekuensi")

    if image is None:
        st.info("Pilih sample lokal atau upload gambar melalui panel kiri.")
    else:
        image_col, freq_col = st.columns([0.9, 1.1], gap="medium")

        with image_col:
            st.image(image, caption=f"Input: {image_source}", use_container_width=True)

        with freq_col:
            freq_1, freq_2, freq_3 = st.columns(3)
            freq_1.image(make_dct_magnitude(image), caption="DCT magnitude", use_container_width=True, clamp=True)
            freq_2.image(make_fft_magnitude(image), caption="FFT magnitude", use_container_width=True, clamp=True)
            freq_3.image(make_fft_phase(image), caption="FFT phase", use_container_width=True, clamp=True)

        st.caption(
            "DCT menempatkan frekuensi rendah di kiri atas. FFT dengan shift menempatkan "
            "frekuensi rendah di tengah spektrum."
        )

with top_right:
    st.subheader("Hasil Prediksi")

    saved_result = st.session_state.prediction_result

    if saved_result is None:
        st.info("Hasil prediksi akan muncul setelah tombol Prediksi ditekan.")
    else:
        result = saved_result["result"]

        if result["predicted_label"] == "ai":
            st.error(f'Prediksi: {result["display_label"]}')
        else:
            st.success(f'Prediksi: {result["display_label"]}')

        pred_1, pred_2, pred_3 = st.columns(3)
        pred_1.metric("Confidence", f'{result["confidence"] * 100:.2f}%')
        pred_2.metric("Prob. AI", f'{result["prob_ai"] * 100:.2f}%')
        pred_3.metric("Prob. Human", f'{result["prob_human"] * 100:.2f}%')

        st.metric("Waktu inferensi demo", millis(saved_result["elapsed_seconds"]))
        st.caption(f'Model prediksi: {saved_result["model_label"]}')


st.divider()

st.subheader("Metrik Evaluasi Model")

metric_1, metric_2, metric_3, metric_4 = st.columns(4)
metric_1.metric("Accuracy", percent(metrics.get("accuracy")))
metric_2.metric("Macro F1", percent(metrics.get("f1_macro")))
metric_3.metric("Macro Precision", percent(metrics.get("precision_macro")))
metric_4.metric("Macro Recall", percent(metrics.get("recall_macro")))

with st.expander("Lihat weighted metrics"):
    weighted_1, weighted_2, weighted_3 = st.columns(3)
    weighted_1.metric("Weighted Precision", percent(metrics.get("precision_weighted")))
    weighted_2.metric("Weighted Recall", percent(metrics.get("recall_weighted")))
    weighted_3.metric("Weighted F1", percent(metrics.get("f1_weighted")))

with st.expander("Lihat classification report"):
    rows = report_rows(report)
    if rows:
        st.table(rows)
    else:
        st.caption("Classification report tidak ditemukan untuk model ini.")
