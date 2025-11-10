import streamlit as st
import torch
import torch.nn as nn
import librosa
import numpy as np
import pandas as pd
import json
import timm
import os
from typing import Tuple, Optional, Callable, Dict, Any

# --- Page Config ---
st.set_page_config(
    layout="wide",
    page_title="BirdCLEF Species Classifier",
    page_icon="🐦"
)


# --- Model Definitions ---
# We must include all model classes, including the MLflow wrapper,
# or torch.load() will fail.

class ModelWrapperForMLflow(nn.Module):
    """
    This wrapper class is what MLflow saved.
    torch.load() will return an instance of this.
    Its forward() method returns a single tensor (logits).
    """

    def __init__(self, model_to_wrap):
        super().__init__()
        self.model = model_to_wrap

    def forward(self, x):
        # The original model returns (logits, _), but
        # this wrapper only returns the logits.
        logits, _ = self.model(x)
        return logits


class AudioEncoder:
    """
    Encodes a raw audio waveform into a 2D representation (spectrogram).
    Supports log-Mel spectrogram ('mel') and PCEN ('pcen').
    """

    def __init__(
            self,
            sr: int = 32000,
            n_mels: int = 128,
            n_fft: int = 1024,
            hop: int = 320,
            encoding_type: str = "mel",
            fmin: int = 20,
            fmax: int | None = None,
            log_eps: float = 1e-6
    ):
        self.sr, self.n_mels, self.n_fft, self.hop = sr, n_mels, n_fft, hop
        self.fmin, self.fmax, self.log_eps = fmin, (fmax or sr // 2), log_eps
        if encoding_type not in ["mel", "pcen"]:
            raise ValueError(f"Unknown encoding_type: {encoding_type}")
        self.encoding_type = encoding_type

    def __call__(self, y: np.ndarray) -> torch.Tensor:
        S = librosa.feature.melspectrogram(
            y=y, sr=self.sr, n_fft=self.n_fft, hop_length=self.hop,
            n_mels=self.n_mels, fmin=self.fmin, fmax=self.fmax, power=2.0
        )
        if self.encoding_type == "mel":
            logmel = np.log(S + self.log_eps).astype(np.float32)
            return torch.from_numpy(logmel)
        elif self.encoding_type == "pcen":
            pcen_S = librosa.pcen(S, sr=self.sr, hop_length=self.hop)
            return torch.from_numpy(pcen_S.astype(np.float32))


class TemporalAttentionPooling(nn.Module):
    """Learns a soft attention weight per time step."""

    def __init__(self, input_channels: int = 256, hidden_channels: int = 64) -> None:
        super().__init__()
        self.attention_mlp = nn.Sequential(
            nn.Conv1d(input_channels, hidden_channels, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden_channels, 1, kernel_size=1)
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        attention_logits = self.attention_mlp(x)
        attention_weights = torch.softmax(attention_logits, dim=-1)
        pooled_features = (x * attention_weights).sum(dim=-1)
        return pooled_features, attention_weights


class SpectrogramCNN(nn.Module):
    """The baseline CNN model from your notebook."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        channel_sizes = [32, 64, 128, 256]
        self.cnn_backbone = nn.Sequential(
            nn.Conv2d(1, channel_sizes[0], kernel_size=3, padding=1),
            nn.BatchNorm2d(channel_sizes[0]), nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2)),
            nn.Conv2d(channel_sizes[0], channel_sizes[1], kernel_size=3, padding=1),
            nn.BatchNorm2d(channel_sizes[1]), nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2)),
            nn.Conv2d(channel_sizes[1], channel_sizes[2], kernel_size=3, padding=1),
            nn.BatchNorm2d(channel_sizes[2]), nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2)),
            nn.Conv2d(channel_sizes[2], channel_sizes[3], kernel_size=3, padding=1),
            nn.BatchNorm2d(channel_sizes[3]), nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2)),
        )
        self.temporal_refine = nn.Conv2d(
            in_channels=channel_sizes[3], out_channels=channel_sizes[3],
            kernel_size=(1, 3), padding=(0, 1)
        )
        self.dropout = nn.Dropout(p=0.20)
        self.temporal_attention = TemporalAttentionPooling(input_channels=channel_sizes[3])
        self.classifier = nn.Linear(channel_sizes[3], num_classes)

    def forward(self, inputs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self.cnn_backbone(inputs)
        features = self.temporal_refine(features)
        features_time = features.mean(dim=2)
        features_time = self.dropout(features_time)
        pooled_features, attention_weights = self.temporal_attention(features_time)
        logits = self.classifier(pooled_features)
        return logits, attention_weights


class EfficientNetModel(nn.Module):
    """The EfficientNet model from your notebook."""

    def __init__(self, num_classes: int, model_name: str = 'efficientnet_b0', pretrained: bool = True):
        super().__init__()
        self.backbone = timm.create_model(
            model_name, pretrained=pretrained, in_chans=1,
            num_classes=0, global_pool=''
        )
        self.backbone_channels = self.backbone.num_features
        self.temporal_attention = TemporalAttentionPooling(
            input_channels=self.backbone_channels, hidden_channels=64
        )
        self.classifier = nn.Linear(self.backbone_channels, num_classes)
        self.dropout = nn.Dropout(p=0.3)

    def forward(self, inputs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self.backbone(inputs)
        features_time = features.mean(dim=2)
        pooled_features, attention_weights = self.temporal_attention(features_time)
        pooled_features = self.dropout(pooled_features)
        logits = self.classifier(pooled_features)
        return logits, attention_weights


# --- Caching ---
# @st.cache_resource is used for things that are slow to load (like models)
@st.cache_resource
def load_model(weights_file):
    """
    Loads the MLflow-wrapped model from a .pth file.
    This function is cached so it only runs once per model.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        # MLflow saves the *entire* wrapped model, not just the state dict
        model = torch.load(weights_file, map_location=device)
        model.to(device)
        model.eval()
        return model
    except Exception as e:
        st.error(f"Failed to load model from {weights_file}. Error: {e}")
        st.error("Ensure all model class definitions (including ModelWrapperForMLflow) are in app.py.")
        return None


# --- Inference Functions ---
def run_inference(audio_file, model, encoder, device):
    """
    Processes a full audio file, chunks it, and returns
    the average prediction across all chunks.
    """
    # 1. Load and resample audio
    try:
        y, sr = librosa.load(audio_file, sr=32000, mono=True)
    except Exception as e:
        st.error(f"Error loading audio file: {e}")
        return None

    target_len = 32000  # 1 second

    # 2. Pad if shorter than 1 second
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)), mode='constant')

    # 3. Create non-overlapping 1-second chunks
    chunks = librosa.util.frame(y, frame_length=target_len, hop_length=target_len, axis=0)
    all_preds = []

    # Show a progress bar for long files
    progress_bar = st.progress(0, text="Analyzing chunks...")

    for i, chunk in enumerate(chunks):
        # 4. Create spectrogram
        spec = encoder(chunk)

        # 5. Add Batch and Channel dimensions
        # --- FIX: 'spec' is already a tensor, so we remove torch.from_numpy() ---
        spec_tensor = spec.unsqueeze(0).unsqueeze(0).to(device)

        # 6. Get model output
        with torch.no_grad():
            # --- FIX: The loaded model is the wrapper, so it returns logits directly ---
            logits = model(spec_tensor)
            probs = torch.sigmoid(logits)
            all_preds.append(probs)

        # Update progress bar
        progress_bar.progress((i + 1) / len(chunks), text=f"Analyzing chunk {i + 1}/{len(chunks)}")

    progress_bar.empty()  # Clear progress bar

    # 7. Average predictions across all chunks
    if not all_preds:
        return None

    # avg_preds = torch.cat(all_preds, dim=0).mean(dim=0)
    # return avg_preds

    # Get the maximum probability for each class across all chunks
    max_preds, _ = torch.cat(all_preds, dim=0).max(dim=0)
    return max_preds


# --- App UI ---

# --- Sidebar (for configuration) ---
with st.sidebar:
    st.title("🐦 BirdCLEF Classifier")
    st.header("⚙️ Model Selection")

    # Hard-coded paths to your models and their required settings
    MODEL_CONFIG = {
        "Fine-Tuned EfficientNet (Mel)": {
            "path": "./models/efficient_net.pth",
            "encoding": "mel"
        },
        "Baseline CNN (Mel)": {
            "path": "./models/mel.pth",
            "encoding": "mel"
        },
        "Baseline CNN (PCEN)": {
            "path": "./models/pcn.pth",
            "encoding": "pcen"
        }
    }

    selected_model_name = st.selectbox(
        "1. Choose a Pre-trained Model",
        MODEL_CONFIG.keys()
    )

    selected_config = MODEL_CONFIG[selected_model_name]

    # Hard-code the label map path
    LABEL_MAP_PATH = "./models/label_to_idx.json"

    # --- Check for files ---
    model_exists = os.path.exists(selected_config["path"])
    label_map_exists = os.path.exists(LABEL_MAP_PATH)

    # Display file status in sidebar
    if model_exists:
        st.sidebar.success(f"Model found: {selected_config['path']}")
    else:
        st.sidebar.error(f"Model not found. Please place it at: {selected_config['path']}")

    if label_map_exists:
        st.sidebar.success(f"Label map found: {LABEL_MAP_PATH}")
    else:
        st.sidebar.error(f"Label map not found. Please place it at: {LABEL_MAP_PATH}")

# --- Main Content Area ---
st.header("🔊 Audio Uploader & Analysis")
uploaded_audio = st.file_uploader(
    "Upload an audio file to classify:",
    type=["ogg", "wav", "mp3"]
)

# Only proceed if all files are ready
if model_exists and label_map_exists and uploaded_audio:
    st.divider()

    # --- 1. Load Setup Files ---
    try:
        with open(LABEL_MAP_PATH, 'r') as f:
            label_map = json.load(f)
        idx_to_label = {str(v): k for k, v in label_map.items()}
        num_classes = len(label_map)
    except Exception as e:
        st.error(f"Error loading label map: {e}")
        st.stop()  # Stop execution if label map fails

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- 2. Load Model (cached) ---
    with st.spinner(f"Loading {selected_model_name}..."):
        model = load_model(selected_config["path"])
        if model is None:
            st.stop()  # Stop if model failed to load

    # --- 3. Display Audio Player ---
    st.subheader("Uploaded Audio")
    st.audio(uploaded_audio)

    # --- 4. Run Inference ---
    st.subheader("🔍 Analysis")
    with st.spinner("Analyzing audio... This may take a moment for long files."):
        # Instantiate the correct encoder based on model config
        encoder = AudioEncoder(encoding_type=selected_config["encoding"])

        # Run inference
        probabilities = run_inference(uploaded_audio, model, encoder, device)

    # --- 5. Display Results ---
    if probabilities is not None:
        st.subheader("🏆 Top 10 Predictions")

        top_k_probs, top_k_indices = torch.topk(probabilities, 10)

        # Create a clean DataFrame for the results
        results_data = {
            "Rank": [f"#{i + 1}" for i in range(10)],
            "Species": [idx_to_label.get(str(i.item()), "Unknown") for i in top_k_indices],
            "Probability": top_k_probs.cpu().numpy()
        }
        results_df = pd.DataFrame(results_data)

        # Use st.data_editor for a modern, interactive table
        st.data_editor(
            results_df,
            column_config={
                "Probability": st.column_config.ProgressColumn(
                    "Probability",
                    min_value=0.0,
                    max_value=1.0,
                    format="%.2f%%"
                ),
            },
            hide_index=True,
            use_container_width=True
        )
    else:
        st.error("Could not process the audio file.")

elif not uploaded_audio:
    st.info("Please upload an audio file to begin analysis.")
else:
    st.warning("Please ensure your model and label map files are in the correct ./models/ directory.")