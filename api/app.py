"""
Credit Risk Scoring System - Flask REST API
"""

import joblib
import json
import numpy as np
from flask import Flask, request, jsonify
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import MODEL_DIR, RISK_THRESHOLDS

app = Flask(__name__)

model = None
feature_names = None


def load_model():
    global model, feature_names
    model_path = os.path.join(MODEL_DIR, "best_model.pkl")
    features_path = os.path.join(MODEL_DIR, "feature_names.json")

    if os.path.exists(model_path):
        model = joblib.load(model_path)
        print(f"  Model loaded: {model_path}")

    if os.path.exists(features_path):
        with open(features_path) as f:
            feature_names = json.load(f)
        print(f"  Features loaded: {len(feature_names)} features")


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy", "model_loaded": model is not None})


@app.route("/model-info", methods=["GET"])
def model_info():
    return jsonify({
        "model_type": type(model).__name__ if model else "Not loaded",
        "features": feature_names,
        "risk_thresholds": RISK_THRESHOLDS,
    })


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded"}), 500

    try:
        data = request.get_json()
        features = np.zeros(len(feature_names))
        for i, fname in enumerate(feature_names):
            if fname in data:
                features[i] = float(data[fname])

        prob = float(model.predict_proba(features.reshape(1, -1))[0][1])

        if prob < RISK_THRESHOLDS["LOW"]:
            tier, rec = "LOW", "Auto-approve"
        elif prob < RISK_THRESHOLDS["MEDIUM"]:
            tier, rec = "MEDIUM", "Manual review required"
        else:
            tier, rec = "HIGH", "Auto-deny or require collateral"

        return jsonify({
            "default_probability": round(prob, 4),
            "risk_tier": tier,
            "recommendation": rec,
            "model_used": type(model).__name__,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    load_model()
    print(f"\n  Starting Credit Risk API on http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=True)
    from flask import render_template

@app.route("/")
def home():
    return render_template("index.html")
