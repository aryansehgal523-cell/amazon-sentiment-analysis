from flask import Flask, request, jsonify, send_from_directory
import os
from joblib import load
import json

SAVED_DIR = 'saved_models'
MODEL_PATH = os.path.join(SAVED_DIR, 'best_model.joblib')
METRICS_PATH = os.path.join(SAVED_DIR, 'metrics.json')

app = Flask(__name__, static_folder='static', template_folder='static')

# Cache loaded model
_model_cache = {}

def get_model():
    if 'model' not in _model_cache:
        if not os.path.exists(MODEL_PATH):
            return None
        try:
            _model_cache['model'] = load(MODEL_PATH)
        except Exception as e:
            print(f'Error loading model: {e}')
            return None
    return _model_cache.get('model')

def get_metrics():
    if not os.path.exists(METRICS_PATH):
        return None
    try:
        with open(METRICS_PATH, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return None

@app.route('/')
def index():
    return send_from_directory('static', 'index.html')

@app.route('/metrics', methods=['GET'])
def metrics():
    m = get_metrics()
    if m is None:
        return jsonify({'error':'models not trained. Run python train_full.py first.'}), 400
    return jsonify(m)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({'error':'send JSON with `text` field'}), 400
    
    text = data['text']
    model = get_model()
    
    if model is None:
        return jsonify({'error':'model not loaded. Run python train_full.py first.'}), 400
    
    try:
        # Model is a pipeline; pass list of strings
        input_data = [text]
        pred = model.predict(input_data)
        
        result = {'prediction': str(pred[0])}
        
        # Try to get probabilities
        if hasattr(model, 'predict_proba'):
            try:
                probs = model.predict_proba(input_data)[0]
                if hasattr(model, 'classes_'):
                    classes = [str(c) for c in model.classes_]
                    result['probabilities'] = dict(zip(classes, [float(p) for p in probs]))
                else:
                    result['probabilities'] = [float(p) for p in probs]
            except Exception:
                pass
        
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

if __name__ == '__main__':
    print('Starting Flask app on http://127.0.0.1:5000')
    print('Press Ctrl+C to stop')
    app.run(host='127.0.0.1', port=5000, debug=False, use_reloader=False)
