from src.features import create_features
import streamlit as st
import pandas as pd
import joblib
import os
import sys
import matplotlib.pyplot as plt
import shap
import streamlit.components.v1 as components
from sklearn.metrics import precision_score, recall_score, accuracy_score

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


st.set_page_config(
    page_title="Sentinel AI | Precision Anomaly Detection",
    page_icon="S",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main {
        background-color: #f8f9fa;
    }
    h1, h2, h3 {
        color: #1e3a5f;
        font-family: 'Inter', sans-serif;
    }

    [data-testid="stMetricValue"] {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1e3a5f;
    }
    [data-testid="stMetricDelta"] {
        font-weight: 600;
    }

    section[data-testid="stSidebar"] {
        background-color: #f1f3f5;
        border-right: 1px solid #dee2e6;
    }

    .stDataFrame {
        border: 1px solid #dee2e6;
        border-radius: 8px;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 20px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: white;
        border-radius: 4px 4px 0px 0px;
        gap: 1px;
        padding-top: 10px;
        padding-bottom: 10px;
        border: 1px solid #dee2e6;
        border-bottom: none;
        color: #495057;
    }
    .stTabs [aria-selected="true"] {
        background-color: #e7f5ff !important;
        border-bottom: 3px solid #228be6 !important;
        color: #1971c2 !important;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    logo_path = os.path.join(
        os.getcwd(), ".gemini", "antigravity", "brain",
        "fca95d37-1132-42c5-bb68-e119b53c60fc",
        "sentinel_ai_logo_png_1773170308129.png"
    )
    if os.path.exists(logo_path):
        st.image(logo_path, width=200)
    else:
        st.markdown("## Sentinel AI")

    st.divider()
    st.markdown("### System Status")
    st.success("Operational")
    st.info("Model: Isolation Forest")

    st.divider()
    st.markdown("### Parameters")
    st.write("**Contamination:** 0.01")
    st.write("**Base Model:** Scikit-Learn")

    st.divider()
    st.markdown("### Quick Links")
    st.markdown("[Documentation](https://github.com/microsoft/shap)")
    st.markdown(
        "[Anomaly Research](https://en.wikipedia.org/wiki/Anomaly_detection)")

col_head1, col_head2 = st.columns([1, 6])
with col_head1:
    if os.path.exists(logo_path):
        st.image(logo_path, width=100)
    else:
        st.title("S")
with col_head2:
    st.title("Sentinel AI: Transaction Anomaly Detection")
    st.markdown(
        "##### Bridging behavioral engineering and "
        "unsupervised AI to identify high-risk financial activities."
    )

st.divider()

uploaded_file = st.file_uploader(
    "Upload Transaction Data (CSV)", type="csv",
    help="Upload a CSV file containing transaction data "
         "(must include 'Time' and 'Amount' columns)."
)

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    df_features = create_features(df)

    base_path = os.path.join(os.getcwd(), "src")
    model_path = os.path.join(base_path, "isolation_forest.pkl")
    scaler_path = os.path.join(base_path, "scaler.pkl")

    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        st.error("Model files not found. "
                 "Please run the training script first.")
    else:
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)

        X = df_features.drop("Class", axis=1, errors="ignore")
        X = X.select_dtypes(include=['number'])

        X_scaled = scaler.transform(X)
        preds = model.predict(X_scaled)
        scores = model.decision_function(X_scaled)

        y_pred = [1 if p == -1 else 0 for p in preds]
        df["prediction"] = ["Anomaly" if p == -1 else "Normal" for p in preds]
        df["risk_score"] = scores

        def style_prediction(row):
            if row['prediction'] == 'Anomaly':
                color = 'background-color: #ffcccc'
            else:
                color = 'background-color: #ccffcc'
            return [color] * len(row)

        anomalies = df[df["prediction"] == "Anomaly"]
        anomalies_sorted = anomalies.sort_values(by="risk_score")

        tabs = st.tabs([
            "1. Summary Metrics",
            "2. All Transactions",
            "3. Flagged Transactions",
            "4. Evaluation Metrics",
            "5. SHAP Explanations"
        ])

        with tabs[0]:
            st.header("Executive Summary")
            col1, col2, col3 = st.columns(3)
            col1.metric("Total Transactions", len(df))
            col2.metric("Anomalies Detected", len(anomalies),
                        delta=len(anomalies), delta_color="inverse")
            col3.metric("Anomaly Rate", f"{len(anomalies)/len(df)*100:.2f}%")

            st.divider()
            st.subheader("Anomaly Score Distribution")
            fig, ax = plt.subplots(figsize=(10, 3))
            ax.hist(df[df['prediction'] == 'Normal']['risk_score'],
                    bins=50, label='Normal', color='#2ecc71', alpha=0.6)
            if not anomalies.empty:
                ax.hist(df[df['prediction'] == 'Anomaly']['risk_score'],
                        bins=50, label='Anomaly', color='#e74c3c', alpha=0.6)
            ax.set_xlabel("Anomaly Score (Lower = More Suspicious)")
            ax.set_ylabel("Frequency")
            ax.legend()
            st.pyplot(fig)

        with tabs[1]:
            st.header("Complete Transaction Audit")
            st.markdown(
                "Scroll horizontally to view behavioral features "
                "and risk scores."
            )
            st.dataframe(df.style.apply(style_prediction, axis=1),
                         use_container_width=True)

        with tabs[2]:
            st.header("High-Risk Alerts")
            if not anomalies.empty:
                st.write(
                    "Prioritized list of anomalies sorted by their "
                    "statistical distance from normal behavior."
                )
                st.dataframe(
                    anomalies_sorted.style.apply(
                        lambda x: ['background-color: #ffcccc'] * len(x),
                        axis=1
                    ),
                    use_container_width=True
                )
            else:
                st.success(
                    "Audit Complete: No behavioral anomalies detected "
                    "in this dataset."
                )

        with tabs[3]:
            st.header("Model Performance Audit")
            if "Class" in df.columns:
                st.write(
                    "Benchmarking Sentinel AI against ground-truth labels."
                )
                y_true = df["Class"]
                acc = accuracy_score(y_true, y_pred)
                prec = precision_score(y_true, y_pred, zero_division=0)
                rec = recall_score(y_true, y_pred, zero_division=0)

                m1, m2, m3 = st.columns(3)
                m1.metric("Accuracy", f"{acc:.2%}")
                m2.metric("Precision", f"{prec:.2%}")
                m3.metric("Recall", f"{rec:.2%}")
            else:
                st.warning(
                    "Ground-truth labels ('Class') not found. "
                    "Evaluation metrics unavailable."
                )

        with tabs[4]:
            st.header("Diagnostic Insights (SHAP)")
            if not anomalies.empty:
                st.write(
                    "Select a flagged index to visualize the specific "
                    "behavioral triggers."
                )
                selected_index = st.selectbox(
                    "Select Anomaly Index for Deep-Dive Analysis",
                    anomalies_sorted.index
                )

                if selected_index is not None:
                    row_pos = df.index.get_loc(selected_index)
                    X_row_scaled = X_scaled[row_pos].reshape(1, -1)

                    try:
                        explainer = shap.TreeExplainer(model)
                        shap_values = explainer.shap_values(X_row_scaled)
                        st.subheader(
                            "Feature Influence for Transaction "
                            f"#{selected_index}"
                        )

                        def st_shap(plot, height=None):
                            shap_html = (
                                f"<head>{shap.getjs()}</head>"
                                f"<body>{plot.html()}</body>"
                            )
                            components.html(shap_html, height=height)

                        p = shap.force_plot(
                            explainer.expected_value,
                            shap_values[0],
                            feature_names=X.columns
                        )
                        st_shap(p, height=200)
                    except Exception:
                        shap_v = (
                            shap_values[0] if 'shap_values' in locals()
                            else [0]*len(X.columns)
                        )
                        importance = pd.DataFrame({
                            "Feature": X.columns,
                            "SHAP Value": shap_v
                        }).sort_values(by="SHAP Value", ascending=False)
                        st.bar_chart(importance.set_index("Feature"))
            else:
                st.info("No anomalies found to explain.")
else:
    st.info(
        "Waiting for data upload. Please upload a CSV file to begin analysis."
    )
