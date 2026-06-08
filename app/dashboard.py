from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
INDEX_PATH = ROOT / "data/processed/index.csv"
METRICS_PATH = ROOT / "reports/metrics/evaluation.json"
SOURCE_TRAINING_PATH = ROOT / "reports/metrics/source_training.json"
FINETUNE_PATH = ROOT / "reports/metrics/finetune_training.json"
AUTOENCODER_PATH = ROOT / "reports/metrics/autoencoder_training.json"
FIGURES_DIR = ROOT / "reports/figures"


st.set_page_config(
    page_title="Hydroacoustic Transfer Learning Dashboard",
    page_icon=None,
    layout="wide",
)

st.markdown(
    """
    <style>
    :root {
      --accent: #0f766e;
      --accent-2: #b45309;
      --ink: #172026;
      --muted: #5b6770;
      --panel: #f8fafc;
      --border: #d8dee4;
      --surface: #ffffff;
      --soft: #eef7f5;
    }
    html, body, [class*="css"] {
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }
    .block-container {
      padding-top: 1rem;
      padding-bottom: 2rem;
      max-width: 1440px;
    }
    h1, h2, h3 {
      color: var(--ink);
      letter-spacing: 0;
    }
    h1 {
      font-size: 1.9rem;
      line-height: 1.15;
      margin-bottom: 0.25rem;
    }
    h2 {
      font-size: 1.15rem;
      margin-top: 1.15rem;
      margin-bottom: 0.55rem;
    }
    h3 {
      font-size: 1rem;
      margin-bottom: 0.4rem;
    }
    .hero {
      background: linear-gradient(135deg, #f6fbfa 0%, #ffffff 55%, #fff8ed 100%);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 1.15rem 1.25rem;
      margin-bottom: 1rem;
    }
    .eyebrow {
      color: var(--accent);
      font-size: 0.78rem;
      font-weight: 750;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      margin-bottom: 0.45rem;
    }
    .subtitle {
      color: var(--muted);
      font-size: 0.98rem;
      line-height: 1.45;
      max-width: 980px;
      margin-top: 0.45rem;
    }
    .metric-panel {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 0.82rem 0.9rem 0.78rem;
      min-height: 106px;
      box-shadow: 0 1px 2px rgba(23, 32, 38, 0.04);
    }
    .metric-label {
      color: var(--muted);
      font-size: 0.76rem;
      font-weight: 650;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      margin-bottom: 0.35rem;
    }
    .metric-value {
      color: var(--ink);
      font-size: 1.62rem;
      font-weight: 760;
      line-height: 1.15;
    }
    .metric-caption {
      color: var(--muted);
      font-size: 0.82rem;
      margin-top: 0.35rem;
      line-height: 1.3;
    }
    .section-note {
      color: var(--muted);
      font-size: 0.91rem;
      line-height: 1.45;
      margin-top: -0.2rem;
      margin-bottom: 0.75rem;
    }
    .takeaway {
      border: 1px solid var(--border);
      border-top: 3px solid var(--accent);
      background: var(--surface);
      padding: 0.9rem 1rem;
      border-radius: 8px;
      color: var(--ink);
      min-height: 118px;
      box-shadow: 0 1px 2px rgba(23, 32, 38, 0.04);
    }
    .takeaway-title {
      color: var(--ink);
      font-size: 0.88rem;
      font-weight: 750;
      margin-bottom: 0.35rem;
    }
    .takeaway-body {
      color: var(--muted);
      font-size: 0.9rem;
      line-height: 1.45;
    }
    .small-note {
      color: var(--muted);
      font-size: 0.9rem;
      margin-top: -0.25rem;
    }
    div[data-testid="stTabs"] button p {
      font-size: 0.9rem;
      font-weight: 650;
      text-transform: none;
    }
    div[data-testid="stDataFrame"] {
      border: 1px solid var(--border);
      border-radius: 8px;
    }
    section[data-testid="stSidebar"] {
      background: #fbfcfd;
      border-right: 1px solid var(--border);
    }
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
      font-size: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


@st.cache_data
def load_index() -> pd.DataFrame:
    if not INDEX_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(INDEX_PATH)


def format_pct(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:.1f}%"


def title_label(value: str) -> str:
    return value.replace("_", " ").title()


def safe_get(mapping: dict[str, Any], *keys: str, default: Any = None) -> Any:
    current: Any = mapping
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def metric_panel(label: str, value: str, caption: str = "") -> None:
    st.markdown(
        f"""
        <div class="metric-panel">
          <div class="metric-label">{label}</div>
          <div class="metric-value">{value}</div>
          <div class="metric-caption">{caption}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def takeaway_panel(title: str, body: str) -> None:
    st.markdown(
        f"""
        <div class="takeaway">
          <div class="takeaway-title">{title}</div>
          <div class="takeaway-body">{body}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def metric_delta_text(train_loss: float | None, val_loss: float | None) -> str | None:
    if train_loss is None or val_loss is None:
        return None
    gap = val_loss - train_loss
    return f"val-train gap {gap:.3f}"


def plot_confusion_from_metrics(matrix: list[list[int]], labels: list[str]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    image = ax.imshow(matrix, cmap="Blues")
    pretty_labels = [title_label(label) for label in labels]
    ax.set_xticks(range(len(labels)), labels=pretty_labels, rotation=35, ha="right")
    ax.set_yticks(range(len(labels)), labels=pretty_labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            ax.text(j, i, str(value), ha="center", va="center", fontsize=9)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def show_image(path: Path, caption: str) -> None:
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.info(f"Missing artifact: `{path.relative_to(ROOT)}`")


index = load_index()
metrics = read_json(METRICS_PATH)
source_training = read_json(SOURCE_TRAINING_PATH)
finetune = read_json(FINETUNE_PATH)
autoencoder = read_json(AUTOENCODER_PATH)
source_metrics = metrics.get("source_cnn", {})
domain_shift = metrics.get("domain_shift", {})

st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">Maritime Situational Awareness</div>
      <h1>Hydroacoustic Transfer Learning Dashboard</h1>
      <div class="subtitle">
        DeepShip underwater vessel acoustics analyzed through log-mel spectrograms,
        recording-safe splits, simulated source-target domain shift, CNN classifiers,
        CORAL alignment, and convolutional autoencoder reconstruction.
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if index.empty:
    st.error(
        "No processed index found. Run `python scripts/prepare_data.py --config configs/default.yaml` first."
    )
    st.stop()

labels = sorted(index["label_mapped"].unique().tolist())
total_recordings = index["recording_id"].nunique()
total_windows = len(index)
source_windows = int((index["domain"] == "source_deepship").sum())
target_windows = int((index["domain"] == "target_simulated").sum())

st.sidebar.header("Run Summary")
st.sidebar.caption("Current artifacts loaded from local pipeline outputs.")
st.sidebar.write(f"Processed Windows: `{total_windows:,}`")
st.sidebar.write(f"Unique Recordings: `{total_recordings:,}`")
st.sidebar.write(f"Classes: `{', '.join(title_label(label) for label in labels)}`")
st.sidebar.write(f"Metrics File: `{METRICS_PATH.relative_to(ROOT)}`")

top = st.columns(5)
with top[0]:
    metric_panel("Processed Windows", f"{total_windows:,}", "5-second log-mel samples")
with top[1]:
    metric_panel("Source Recordings", f"{total_recordings:,}", "Split by recording ID")
with top[2]:
    metric_panel("Vessel Classes", f"{len(labels)}", ", ".join(title_label(label) for label in labels))
with top[3]:
    metric_panel("Source Domain", f"{source_windows:,}", "DeepShip source windows")
with top[4]:
    metric_panel("Target Domain", f"{target_windows:,}", "Simulated shifted windows")

perf_cols = st.columns(4)
with perf_cols[0]:
    metric_panel("Source CNN Accuracy", format_pct(source_metrics.get("accuracy")), "Held-out test split")
with perf_cols[1]:
    metric_panel("Source CNN Macro F1", format_pct(source_metrics.get("macro_f1")), "Class-balanced signal")
with perf_cols[2]:
    metric_panel(
        "Embedding Centroid Distance",
        f"{domain_shift.get('embedding_centroid_distance', 0.0):.3f}",
        "Source-target separation",
    )
with perf_cols[3]:
    metric_panel(
        "CORAL Feature Distance",
        f"{domain_shift.get('coral_distance', 0.0):.5f}",
        "Second-order shift",
    )

st.subheader("Executive Takeaways")
recall_by_class = source_metrics.get("recall_by_class", {})
weakest_class = min(recall_by_class, key=recall_by_class.get) if recall_by_class else "n/a"
strongest_class = max(recall_by_class, key=recall_by_class.get) if recall_by_class else "n/a"
takeaway_cols = st.columns(3)
with takeaway_cols[0]:
    takeaway_panel(
        "Baseline Performance",
        f"The source-only CNN reaches {format_pct(source_metrics.get('accuracy'))} accuracy and "
        f"{format_pct(source_metrics.get('macro_f1'))} macro F1 on a held-out recording-level split.",
    )
with takeaway_cols[1]:
    takeaway_panel(
        "Class Behavior",
        f"Recall is strongest for {title_label(str(strongest_class))} and weakest for "
        f"{title_label(str(weakest_class))}. Macro F1 is the main score because it exposes this imbalance.",
    )
with takeaway_cols[2]:
    takeaway_panel(
        "Transfer-Learning Signal",
        f"The source-target embedding centroid distance is "
        f"{domain_shift.get('embedding_centroid_distance', 0.0):.3f}, giving a measurable domain-shift target.",
    )

tab_overview, tab_data, tab_models, tab_figures, tab_artifacts = st.tabs(
    ["Overview", "Data Quality", "Model Runs", "Visual Evidence", "Artifacts"]
)

with tab_overview:
    left, right = st.columns([1.1, 0.9])
    with left:
        st.subheader("Class-Wise Precision and Recall")
        st.markdown(
            "<div class='section-note'>Precision shows prediction reliability; recall shows class coverage. Both are needed because the test set is class-imbalanced.</div>",
            unsafe_allow_html=True,
        )
        precision = pd.Series(source_metrics.get("precision_by_class", {}), name="precision")
        recall = pd.Series(source_metrics.get("recall_by_class", {}), name="recall")
        class_perf = pd.concat([precision, recall], axis=1).fillna(0.0)
        class_perf.index = [title_label(label) for label in class_perf.index]
        class_perf.columns = ["Precision", "Recall"]
        st.bar_chart(class_perf)
        st.dataframe(class_perf.style.format("{:.3f}"), width="stretch")
    with right:
        st.subheader("Confusion Matrix")
        st.markdown(
            "<div class='section-note'>The matrix shows where source-only training confuses vessel categories under the current split.</div>",
            unsafe_allow_html=True,
        )
        matrix = source_metrics.get("confusion_matrix", [])
        if matrix:
            st.pyplot(plot_confusion_from_metrics(matrix, labels), width="stretch")
        else:
            st.info("No confusion matrix found in evaluation metrics.")

with tab_data:
    left, right = st.columns(2)
    with left:
        st.subheader("Recording-Safe Train Validation Test Split")
        st.markdown(
            "<div class='section-note'>Windows from the same recording stay in one split to avoid leakage.</div>",
            unsafe_allow_html=True,
        )
        split_class = index.groupby(["split", "label_mapped"]).size().unstack(fill_value=0)
        split_class.columns = [title_label(col) for col in split_class.columns]
        split_class.index = [title_label(idx) for idx in split_class.index]
        st.dataframe(split_class, width="stretch")
        st.bar_chart(split_class)
    with right:
        st.subheader("Source and Target Domain Balance")
        st.markdown(
            "<div class='section-note'>Target windows are simulated from non-overlapping DeepShip recordings to emulate a shifted acoustic domain.</div>",
            unsafe_allow_html=True,
        )
        domain_split = index.groupby(["domain", "split"]).size().unstack(fill_value=0)
        domain_split.columns = [title_label(col) for col in domain_split.columns]
        domain_split.index = [title_label(idx) for idx in domain_split.index]
        st.dataframe(domain_split, width="stretch")
        st.bar_chart(domain_split)

    st.subheader("Processed Metadata Sample")
    visible_cols = [
        "feature_path",
        "domain",
        "label_mapped",
        "recording_id",
        "window_index",
        "split",
    ]
    metadata = index[visible_cols].head(100).copy()
    metadata.columns = [title_label(col) for col in metadata.columns]
    st.dataframe(metadata, width="stretch", height=300)

with tab_models:
    source_train_loss = source_training.get("train_loss")
    source_val_loss = source_training.get("val_loss")
    model_cols = st.columns(3)
    with model_cols[0]:
        metric_panel(
            "Source Train Loss",
            f"{source_train_loss:.3f}" if source_train_loss is not None else "n/a",
            "Final epoch",
        )
    with model_cols[1]:
        metric_panel(
            "Source Validation Loss",
            f"{source_val_loss:.3f}" if source_val_loss is not None else "n/a",
            metric_delta_text(source_train_loss, source_val_loss) or "No loss gap available",
        )
    recon_loss = autoencoder.get("train_reconstruction_loss")
    with model_cols[2]:
        metric_panel(
            "Autoencoder Reconstruction Loss",
            f"{recon_loss:.3f}" if recon_loss is not None else "n/a",
            "Denoising-style reconstruction",
        )

    st.subheader("Limited Target Fine-Tuning")
    st.markdown(
        "<div class='section-note'>This curve tracks train and validation loss as the target-label budget increases.</div>",
        unsafe_allow_html=True,
    )
    if finetune:
        rows = [
            {
                "target_fraction": float(fraction),
                "Target Label Budget": f"{float(fraction) * 100:.0f}%",
                "target_samples": values.get("target_samples", 0),
                "train_loss": values.get("train_loss"),
                "val_loss": values.get("val_loss"),
            }
            for fraction, values in finetune.items()
        ]
        fine_df = pd.DataFrame(rows).sort_values("target_fraction")
        chart_df = fine_df.set_index("Target Label Budget")[["train_loss", "val_loss"]]
        chart_df.columns = ["Train Loss", "Validation Loss"]
        st.line_chart(chart_df)
        table_df = fine_df.drop(columns=["target_fraction"]).rename(
            columns={
                "target_samples": "Target Samples",
                "train_loss": "Train Loss",
                "val_loss": "Validation Loss",
            }
        )
        st.dataframe(table_df, width="stretch")
    else:
        st.info("No fine-tuning metrics found.")

    st.subheader("CORAL Domain Adaptation Baseline")
    coral_training = read_json(ROOT / "reports/metrics/coral_training.json")
    coral_df = pd.DataFrame([coral_training]).rename(
        columns={"train_loss": "Train Loss", "val_loss": "Validation Loss"}
    )
    st.dataframe(coral_df, width="stretch")

with tab_figures:
    fig_cols = st.columns(2)
    with fig_cols[0]:
        show_image(FIGURES_DIR / "example_spectrogram.png", "Example Log-Mel Spectrogram")
        show_image(FIGURES_DIR / "source_cnn_confusion.png", "Source CNN Confusion Matrix")
    with fig_cols[1]:
        show_image(FIGURES_DIR / "source_cnn_embeddings.png", "CNN Embedding PCA Projection")
        show_image(FIGURES_DIR / "autoencoder_reconstruction.png", "Autoencoder Reconstruction")

with tab_artifacts:
    st.subheader("Generated Project Artifacts")
    artifact_paths = [
        INDEX_PATH,
        METRICS_PATH,
        SOURCE_TRAINING_PATH,
        FINETUNE_PATH,
        AUTOENCODER_PATH,
        ROOT / "reports/metrics/coral_training.json",
        ROOT / "outputs/models/source_cnn.pt",
        ROOT / "outputs/models/coral_adapted_cnn.pt",
        ROOT / "outputs/models/autoencoder.pt",
    ]
    artifact_table = pd.DataFrame(
        [
            {
                "artifact": str(path.relative_to(ROOT)),
                "exists": path.exists(),
                "size_kb": round(path.stat().st_size / 1024, 1) if path.exists() else 0.0,
            }
            for path in artifact_paths
        ]
    )
    artifact_table.columns = ["Artifact", "Exists", "Size KB"]
    st.dataframe(artifact_table, width="stretch")

    st.subheader("Portfolio Framing")
    st.write(
        "This dashboard turns the research pipeline into an inspectable engineering artifact: "
        "it connects DeepShip preprocessing, leakage-aware splits, baseline classification, "
        "limited-label transfer learning, domain-shift metrics, and reconstruction-based representation learning."
    )
