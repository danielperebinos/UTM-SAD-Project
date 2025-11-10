# 🐦 **BirdCLEF 2025: MLOps Training & Inference Pipeline**

A complete, end-to-end **MLOps project** to train, track, and deploy state-of-the-art audio classifiers for the *
*BirdCLEF 2025 Kaggle competition**.

---

## 🎈 **Live Demo**

This project is designed to be **fully runnable**.  
The final output is an **interactive Streamlit dashboard** that classifies uploaded audio files in real-time.


---

## 🚀 **Key Features**

- **End-to-End MLOps:**  
  Full experiment tracking using a **Dockerized MLflow stack**, complete with a **PostgreSQL database** for metadata and
  **MinIO S3** storage for model artifacts.

- **Modular Architectures:**  
  Easily experiment with multiple models — from a baseline **SpectrogramCNN** to a fine-tuned **EfficientNet (via timm)
  **.

- **Advanced Audio Pipeline:**  
  Implements multiple encodings (**Log-Mel**, **PCEN**) and robust **Noise Mixing augmentation** to bridge the gap
  between clean and noisy data.

- **Interactive Inference:**  
  A **simple yet powerful Streamlit app** that loads any trained model, uploads new audio, and performs **per-chunk
  species prediction analysis**.

---

## 🏛️ **Project Architecture**

This repository follows a **modern MLOps workflow**.  
Training and inference are fully decoupled, with **MLflow** acting as the central hub for storing models and tracking
results.

```yaml
training/
├── train.ipynb # Run experiments (Mel vs. PCEN)
├── mlflow/ # MLflow tracking server (Docker)
├── postgres/ # Stores metrics & parameters
└── minio/ # Stores model artifacts

inference/
├── app.py # Streamlit app for real-time predictions
└── models/ # Trained models and label mappings
```

---

## 🛠️ **Tech Stack**

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white" />
  <img src="https://img.shields.io/badge/MLflow-0196E3?style=for-the-badge&logo=mlflow&logoColor=white" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/PostgreSQL-4169E1?style=for-the-badge&logo=postgresql&logoColor=white" />
  <img src="https://img.shields.io/badge/MinIO-C8232C?style=for-the-badge&logo=minio&logoColor=white" />
  <img src="https://img.shields.io/badge/timm-000000?style=for-the-badge&logo=nvidia&logoColor=white" />
  <img src="https://img.shields.io/badge/librosa-FF5722?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white" />
</p>

---

## 🏁 **Getting Started**

Follow these steps to run the full pipeline — from backend services to training and inference.

### **Prerequisites**

- 🐳 Docker & Docker Compose
- 🐍 Python 3.11+
- ⚙️ `uv` (or `pip`)
- 🪶 Kaggle account (for dataset download)

---

### **1. Setup Data**

```bash
git clone https://github.com/danielperebinos/UTM-SAD-Project
cd UTM-SAD-Project
```

Download the dataset from the Kaggle competition page.
Then create the following structure:

```kotlin
.
├── data/
│   ├── train_audio/
│   ├── train_soundscapes/
│   └── train.csv
├── app.py
├── docker-compose.yml
└── ...
```

### **2. Launch MLOps Backend**
   This builds your MLflow image and starts all backend services.

```bash
docker-compose up -d --build
```

🔒 One-Time Setup: Create the MinIO Bucket
Open the MinIO console → http://localhost:9001

Log in with:

```
User: minio
Password: minio123
```

Go to Buckets → Create Bucket → name it mlflow-artifacts

Access the MLflow UI at http://localhost:5000

### **3. Run Training Experiments**
   Install dependencies:

```bash
uv pip install jupyter torch pandas librosa scikit-learn mlflow timm tqdm
```

Open train.ipynb and run all cells to:

Connect to your MLflow server (http://localhost:5000)

Preprocess data

Run multiple experiments (Mel vs. PCEN, CNN vs. EfficientNet)

Log all results, plots, and models automatically to MLflow

### **4. Launch the Streamlit App**
   🧩 Export Model Files
   From your MLflow UI:

Go to your best run → Artifacts → best_model → data

Download model.pth → place it in ./models/efficient_net.pth

Save label_to_idx.json → place it in ./models/

### 🧱 **Install App Dependencies**

```bash
uv pip install -r requirements.txt
```

### 🚦 **Run the App**

```bash
streamlit run app.py
```

Then open your browser at http://localhost:8501
and start classifying audio in real-time!

🔬 Experiment Results
You can visualize and compare all results in your MLflow Dashboard.

| Experiment | Model           | Encoding | Validation AUC     |
|------------|-----------------|----------|--------------------|
| Run 1      | SpectrogramCNN  | mel      | 0.8467795458609549 |
| Run 2      | SpectrogramCNN  | pcen     | 0.820563602185708  |
| Run 3      | EfficientNet-B0 | mel      | 0.8639620591357565 |

## 🗺️ **Future Work**
Pre-process Data: Cache spectrograms as .pt files for faster training

More Augmentations: Implement Mixup or CutMix for polyphonic audio

MLflow Model Registry: Pull models directly from MLflow Registry (models:/bird-classifier/production)

---

## 📜 **License**
Licensed under the MIT License.
See the LICENSE file for details.

