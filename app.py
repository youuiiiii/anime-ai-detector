from __future__ import annotations

import json
from pathlib import Path

import streamlit as st
import torch
from PIL import Image

from models import CLASS_NAMES, build_model, predict_image


st.set_page_config(
    page_title="Anime AI vs Human Detector",
    page_icon="AI",
    layout="wide",
)


APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent
RESULTS_DIR = ROOT_DIR / "Project" / "results"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_OPTIONS = {
    "ResNet18 + FFT RGB (Terbaik)": {
        "mode": "fft_rgb",
        "folder": RESULTS_DIR / "resnet18_fft_rgb",
    },
    "ResNet18 Baseline": {
        "mode": "resnet",
        "folder": RESULTS_DIR / "resnet18",
    },
    "ResNet18 + DCT": {
        "mode": "dct",
        "folder": RESULTS_DIR / "resnet18_dct",
    },
    "ResNet18 + DCT RGB": {
        "mode": "dct_rgb",
        "folder": RESULTS_DIR / "resnet18_dct_rgb",
    },
    "ResNet18 + FFT": {
        "mode": "fft",
        "folder": RESULTS_DIR / "resnet18_fft",
    },
}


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


def reset_prediction():
    st.session_state.prediction_result = None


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


st.markdown(
    """
<style>
    .block-container {
        max-width: 1460px;
        padding: 1.4rem 1.6rem 2rem 1.6rem;
    }
    header[data-testid="stHeader"] {
        background: transparent;
    }
    .app-title {
        font-size: clamp(1.8rem, 3vw, 2.8rem);
        font-weight: 800;
        line-height: 1.12;
        color: #f8fafc;
        margin: 0 0 0.35rem 0;
    }
    .app-subtitle {
        color: #a3b2c7;
        font-size: 0.98rem;
        margin: 0 0 1.2rem 0;
    }
    .panel {
        background: rgba(15, 23, 42, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 8px;
        padding: 1rem;
        min-height: 100%;
    }
    .section-title {
        color: #f8fafc;
        font-size: 1rem;
        font-weight: 760;
        margin-bottom: 0.85rem;
    }
    .result-box {
        border-radius: 8px;
        padding: 0.9rem 1rem;
        font-weight: 800;
        margin-bottom: 0.9rem;
        font-size: 1rem;
    }
    .result-ai {
        background: rgba(220, 38, 38, 0.16);
        border: 1px solid rgba(248, 113, 113, 0.48);
        color: #fecaca;
    }
    .result-human {
        background: rgba(22, 163, 74, 0.16);
        border: 1px solid rgba(74, 222, 128, 0.48);
        color: #bbf7d0;
    }
    .muted {
        color: #a3b2c7;
        font-size: 0.9rem;
        line-height: 1.5;
    }
    .checkpoint {
        color: #cbd5e1;
        font-size: 0.82rem;
        overflow-wrap: anywhere;
        margin-top: 0.7rem;
    }
    div[data-testid="stImage"] img {
        border-radius: 8px;
        width: 100%;
        object-fit: contain;
    }
    .stButton > button {
        width: 100%;
        border-radius: 8px;
        font-weight: 750;
        min-height: 44px;
    }
    div[data-testid="stMetric"] {
        background: rgba(255,255,255,0.035);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 8px;
        padding: 0.75rem 0.85rem;
    }
    @media (max-width: 900px) {
        .block-container {
            padding-left: 0.9rem;
            padding-right: 0.9rem;
        }
    }
</style>
""",
    unsafe_allow_html=True,
)


if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None

st.markdown('<div class="app-title">Anime AI vs Human Detector</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="app-subtitle">Pilih model eksperimen, upload atau pakai sample lokal, lalu lihat prediksi dan metrik evaluasi.</div>',
    unsafe_allow_html=True,
)

control_col, preview_col, result_col = st.columns([0.9, 1.18, 1.12], gap="large")

demo_images = list_demo_images()
demo_labels = ["Tidak memakai sample"] + [label for label, _ in demo_images]
demo_map = {label: path for label, path in demo_images}

with control_col:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Panel Demo</div>', unsafe_allow_html=True)

    selected_model_label = st.selectbox(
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

    selected_sample = st.selectbox(
        "Sample lokal",
        demo_labels,
        index=0,
        on_change=reset_prediction,
    )
    uploaded_file = st.file_uploader(
        "Upload gambar",
        type=["jpg", "jpeg", "png", "webp"],
        on_change=reset_prediction,
    )

    predict_clicked = st.button(
        "Prediksi",
        type="primary",
        disabled=not checkpoint_available,
        use_container_width=True,
    )

    st.markdown(
        f"""
        <div class="muted">
            Device: <b>{DEVICE}</b><br>
            Mode: <b>{selected_mode}</b><br>
            Test samples: <b>{metrics.get("num_test_samples", "-")}</b><br>
            Inferensi/gambar: <b>{millis(metrics.get("inference_time_per_image_seconds"))}</b>
        </div>
        <div class="checkpoint">{checkpoint_path}</div>
        """,
        unsafe_allow_html=True,
    )

    if not checkpoint_available:
        st.error("Checkpoint untuk model ini tidak ditemukan.")

    st.markdown("</div>", unsafe_allow_html=True)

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
            model, class_names = load_selected_model(str(checkpoint_path), selected_mode)
            result = predict_image(
                image_pil=image,
                model=model,
                device=DEVICE,
                mode=selected_mode,
            )

        st.session_state.prediction_result = {
            "result": result,
            "class_names": class_names,
            "source": image_source,
            "model_label": selected_model_label,
        }

with preview_col:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Preview Gambar</div>', unsafe_allow_html=True)
    if image is not None:
        st.image(image, use_container_width=True)
        if image_source:
            st.markdown(f'<div class="muted">{image_source}</div>', unsafe_allow_html=True)
    else:
        st.info("Belum ada gambar.")
    st.markdown("</div>", unsafe_allow_html=True)

with result_col:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Hasil Prediksi</div>', unsafe_allow_html=True)

    saved_result = st.session_state.prediction_result
    if saved_result is None:
        st.info("Hasil prediksi akan muncul setelah tombol Prediksi ditekan.")
    else:
        result = saved_result["result"]
        result_class = "result-ai" if result["predicted_label"] == "ai" else "result-human"
        st.markdown(
            f'<div class="result-box {result_class}">Prediksi: {result["display_label"]}</div>',
            unsafe_allow_html=True,
        )

        pred_cols = st.columns(3)
        pred_cols[0].metric("Confidence", f'{result["confidence"] * 100:.2f}%')
        pred_cols[1].metric("Prob. AI", f'{result["prob_ai"] * 100:.2f}%')
        pred_cols[2].metric("Prob. Human", f'{result["prob_human"] * 100:.2f}%')

        st.markdown(
            f'<div class="muted">Model prediksi: <b>{saved_result["model_label"]}</b></div>',
            unsafe_allow_html=True,
        )

    st.divider()
    st.markdown('<div class="section-title">Metrik Evaluasi Model</div>', unsafe_allow_html=True)

    metric_cols = st.columns(4)
    metric_cols[0].metric("Accuracy", percent(metrics.get("accuracy")))
    metric_cols[1].metric("Precision", percent(metrics.get("precision_macro")))
    metric_cols[2].metric("Recall", percent(metrics.get("recall_macro")))
    metric_cols[3].metric("F1-score", percent(metrics.get("f1_macro")))

    weighted_cols = st.columns(3)
    weighted_cols[0].metric("Weighted Precision", percent(metrics.get("precision_weighted")))
    weighted_cols[1].metric("Weighted Recall", percent(metrics.get("recall_weighted")))
    weighted_cols[2].metric("Weighted F1", percent(metrics.get("f1_weighted")))

    rows = report_rows(report)
    if rows:
        st.table(rows)
    else:
        st.caption("Classification report tidak ditemukan untuk model ini.")

    st.markdown("</div>", unsafe_allow_html=True)
