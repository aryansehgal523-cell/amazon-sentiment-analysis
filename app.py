from flask import Flask, request, jsonify, send_from_directory
import os
from joblib import load
import sys
import pickle
import importlib
import json

SAVED_DIR = 'saved_models'
VECT_PATH = os.path.join(SAVED_DIR, 'vectorizer.joblib')  # optional
MODEL_PATH = os.path.join(SAVED_DIR, 'best_model.joblib')
METRICS_PATH = os.path.join(SAVED_DIR, 'metrics.json')

app = Flask(__name__, static_folder='static', template_folder='static')

# Try to load model and vectorizer; if not found, tell user to run training
def load_artifacts():
    # vectorizer is optional (models may include preprocessing inside pipeline)
    if not os.path.exists(MODEL_PATH) or not os.path.exists(METRICS_PATH):
        return None, None, None

    def try_load(path):
        try:
            return load(path)
        except Exception as e:
            # If unpickling fails due to missing custom classes, try to import `train`
            err_msg = str(e)
            if isinstance(e, (pickle.UnpicklingError, AttributeError)) or "Can't get attribute" in err_msg or 'No module named' in err_msg:
                try:
                    train_mod = importlib.import_module('train')
                    sys.modules['__main__'] = train_mod
                    return load(path)
                except Exception:
                    # re-raise original
                    raise
            else:
                raise

    vect = None
    if os.path.exists(VECT_PATH):
        try:
            vect = try_load(VECT_PATH)
        except Exception:
            vect = None
    model = try_load(MODEL_PATH)
    with open(METRICS_PATH, 'r', encoding='utf-8-sig') as f:
        metrics = json.load(f)
    return vect, model, metrics

@app.route('/')
def index():
    return send_from_directory('static', 'index.html')

@app.route('/metrics', methods=['GET'])
def metrics():
    _, _, metrics = load_artifacts()
    if metrics is None:
        return jsonify({'error':'models not trained. Run python train.py first.'}), 400
    return jsonify(metrics)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({'error':'send JSON with `text` field'}), 400
    text = data['text']
    vect, model, metrics = load_artifacts()
    if model is None:
        return jsonify({'error':'models not trained. Run python train.py first.'}), 400
    if vect is None:
        # If no separate vectorizer, the model pipeline should accept raw text
        # lists directly. Proceed with model only.
        model_input = [text]
    else:
        model_input = vect.transform([text])

    try:
        proba = None
        if hasattr(model, 'predict_proba'):
            try:
                probs = model.predict_proba(model_input).tolist()[0]
                # map probabilities to class labels if available
                if hasattr(model, 'classes_'):
                    classes = [str(c) for c in model.classes_]
                    proba = dict(zip(classes, probs))
                else:
                    proba = probs
            except Exception:
                proba = None
        pred = model.predict(model_input)
        # if predict returns array-like
        if hasattr(pred, '__iter__'):
            pred_val = pred[0]
        else:
            pred_val = pred
        return jsonify({'prediction': str(pred_val), 'probabilities': proba})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print('Starting Flask app. If models are not trained, run python train.py first.')
    # Run without the reloader to avoid restart loops while we debug startup errors
    app.run(host='127.0.0.1', port=5000, debug=False)
