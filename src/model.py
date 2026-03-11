import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor


def train_isolation_forest(X):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = IsolationForest(
        n_estimators=100,
        contamination=0.01,
        random_state=42
    )
    model.fit(X_scaled)

    return model, scaler


def predict_isolation_forest(model, scaler, X):
    X_scaled = scaler.transform(X)
    predictions = model.predict(X_scaled)
    predictions = np.where(predictions == -1, 1, 0)
    scores = model.decision_function(X_scaled)

    return predictions, scores


def train_lof(X):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    lof = LocalOutlierFactor(
        n_neighbors=20,
        contamination=0.01
    )
    preds = lof.fit_predict(X_scaled)
    preds = np.where(preds == -1, 1, 0)

    return preds


def save_model(model, scaler):
    joblib.dump(model, "src/isolation_forest.pkl")
    joblib.dump(scaler, "src/scaler.pkl")


def load_model():
    model = joblib.load("src/isolation_forest.pkl")
    scaler = joblib.load("src/scaler.pkl")

    return model, scaler
