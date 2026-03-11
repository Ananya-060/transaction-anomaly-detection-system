import shap


def shap_explain(model, X_scaled):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_scaled)

    return shap_values
