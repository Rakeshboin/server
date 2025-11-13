"""
Flask server for crop recommendation predictions.

This server loads a TensorFlow Keras model and serves predictions via REST API.
The model expects 5 features: N, P, K, pH, and rainfall.

Usage:
    python server/app.py

Environment variables:
    MODEL_PATH: Path to the .keras model file (default: deep_learning_crop_recommendation_model.keras)
    PORT: Server port (default: 5000)
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
from tensorflow import keras
import numpy as np
import os
import sys

app = Flask(__name__)
# Enable CORS for cross-origin requests (useful for web testing)
CORS(app)

# Configuration
MODEL_PATH = os.environ.get("MODEL_PATH", "deep_learning_crop_recommendation_model.keras")
PORT = int(os.environ.get("PORT", 5000))

# Crop labels mapping (update this to match your model's output classes)
# Common crop types for soil-based recommendations
CROP_LABELS = [
    "rice", "wheat", "maize", "cotton", "millets",
    "barley", "potato", "sugarcane", "coffee", "tea",
    "groundnut", "apple", "banana", "orange", "grapes",
    "papaya", "watermelon", "muskmelon", "mango", "pomegranate"
]

# Load model at startup
model = None
model_input_shape = None
model_output_shape = None

def load_model():
    """Load the Keras model from file."""
    global model, model_input_shape, model_output_shape
    try:
        if not os.path.exists(MODEL_PATH):
            print(f"ERROR: Model file not found at {MODEL_PATH}")
            print(f"Current working directory: {os.getcwd()}")
            return False
        
        print(f"Loading model from {MODEL_PATH}...")
        model = keras.models.load_model(MODEL_PATH)
        model_input_shape = model.input_shape
        model_output_shape = model.output_shape
        print(f"Model loaded successfully!")
        print(f"Input shape: {model_input_shape}")
        print(f"Output shape: {model_output_shape}")
        return True
    except Exception as e:
        print(f"ERROR: Failed to load model: {e}")
        return False

# Load model at startup
if not load_model():
    print("WARNING: Model could not be loaded. Server will run but predictions will fail.")
    print("Make sure the model file exists and is accessible.")

@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint."""
    return jsonify({
        "ok": True,
        "model_loaded": model is not None,
        "model_path": MODEL_PATH,
        "input_shape": str(model_input_shape) if model_input_shape else None,
        "output_shape": str(model_output_shape) if model_output_shape else None,
    })

@app.route("/predict", methods=["POST"])
def predict():
    """
    Prediction endpoint.
    
    Expected JSON request:
    {
      "features": {
        "n": 90,      # Nitrogen content
        "p": 42,      # Phosphorus content
        "k": 43,      # Potassium content
        "ph": 6.7,    # pH level
        "rainfall": 150.2  # Rainfall in mm
      }
    }
    
    Returns:
    {
      "prediction": "rice",
      "scores": [0.05, 0.80, 0.05, 0.05, 0.05],
      "confidence": 0.80
    }
    """
    if model is None:
        return jsonify({
            "error": "Model not loaded. Check server logs for details."
        }), 500
    
    # Parse request JSON
    try:
        data = request.get_json(force=True, silent=True)
        if data is None:
            return jsonify({"error": "Invalid JSON in request body"}), 400
        
        features = data.get("features")
        if features is None:
            return jsonify({"error": "Missing 'features' field in request"}), 400
    except Exception as e:
        return jsonify({"error": f"Failed to parse request: {e}"}), 400
    
    # Extract and validate features
    try:
        n = float(features.get("n", 0))
        p = float(features.get("p", 0))
        k = float(features.get("k", 0))
        ph = float(features.get("ph", 7.0))
        rainfall = float(features.get("rainfall", 100.0))
        
        # Basic validation
        if n < 0 or p < 0 or k < 0:
            return jsonify({"error": "N, P, K values must be non-negative"}), 400
        if ph < 0 or ph > 14:
            return jsonify({"error": "pH must be between 0 and 14"}), 400
        if rainfall < 0:
            return jsonify({"error": "Rainfall must be non-negative"}), 400
    except (ValueError, TypeError) as e:
        return jsonify({"error": f"Invalid feature values: {e}"}), 400
    
    # Prepare input array: shape [1, 5] for batch size 1
    try:
        x = np.array([[n, p, k, ph, rainfall]], dtype=np.float32)
        
        # Validate input shape matches model expectations
        expected_features = 5
        if x.shape[1] != expected_features:
            return jsonify({
                "error": f"Expected {expected_features} features, got {x.shape[1]}"
            }), 400
    except Exception as e:
        return jsonify({"error": f"Failed to prepare input: {e}"}), 500
    
    # Run prediction
    try:
        y = model.predict(x, verbose=0)
        predictions = y[0]
        
        # Get predicted class index (argmax)
        idx = int(np.argmax(predictions))
        confidence = float(predictions[idx])
        
        # Map index to crop label
        if idx < len(CROP_LABELS):
            prediction = CROP_LABELS[idx]
        else:
            prediction = f"crop_class_{idx}"
            print(f"WARNING: Prediction index {idx} exceeds label list length {len(CROP_LABELS)}")
        
        # Return response
        return jsonify({
            "prediction": prediction,
            "scores": predictions.tolist(),
            "confidence": confidence,
            "index": idx,
        })
    except Exception as e:
        print(f"ERROR during prediction: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"error": f"Inference failed: {e}"}), 500

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors."""
    return jsonify({"error": "Endpoint not found"}), 404

@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors."""
    return jsonify({"error": "Internal server error"}), 500

if __name__ == "__main__":
    print(f"Starting FarmSense prediction server on port {PORT}...")
    print(f"Model path: {MODEL_PATH}")
    print(f"Model loaded: {model is not None}")
    print(f"Access the API at http://localhost:{PORT}/predict")
    print(f"Health check: http://localhost:{PORT}/health")
    app.run(host="0.0.0.0", port=PORT, debug=True)


