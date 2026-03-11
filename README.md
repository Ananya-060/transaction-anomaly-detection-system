# Sentinel AI: Transaction Anomaly Detection 🛡️

Sentinel AI is a precision-driven anomaly detection system designed to identify suspicious financial transactions using unsupervised machine learning. By bridging behavioral engineering and AI, this project mimics real-world fraud detection mechanisms.

## ✨ Features

- **Unsupervised Learning Models**: Utilizes `IsolationForest` and `LocalOutlierFactor` to detect statistical anomalies without relying on labeled fraud data.
- **Behavioral Feature Engineering**: Extracts temporal features (like time-of-day risk) and statistical scaling (Z-scores) to understand transaction context.
- **Explainable AI (XAI)**: Integrates `SHAP` (SHapley Additive exPlanations) to provide feature-level transparency into why a transaction was flagged as high-risk.
- **Interactive Dashboard**: A professional, responsive Streamlit dashboard for real-time data uploading, analysis, and visual reporting.

## 🛠️ Tech Stack
- **Data Science**: `pandas`, `numpy`, `scikit-learn`
- **Explainability**: `shap`
- **Visualization**: `matplotlib`, `streamlit`

## 🚀 Quick Start

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/transaction-anomaly-detection.git
   cd transaction-anomaly-detection
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Dashboard:**
   ```bash
   streamlit run app/streamlit_app.py
   ```

## 📊 Dataset
This project uses the [Kaggle Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). For demonstration purposes, you can generate a sample dataset using `generate_balanced_sample.py`.