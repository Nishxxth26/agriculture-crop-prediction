from flask import Flask, request, render_template, jsonify
import pickle
import numpy as np

app = Flask(__name__)

# Load model and encoders at startup to improve request latency
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('crop_encoder.pkl', 'rb') as f:
    crop_encoder = pickle.load(f)
with open('state_encoder.pkl', 'rb') as f:
    state_encoder = pickle.load(f)

@app.route('/')
def home():
    # Convert labels for template rendering
    crops = sorted(crop_encoder.classes_.tolist())
    states = sorted(state_encoder.classes_.tolist())
    return render_template('index.html', crops=crops, states=states)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        crop = data['crop']
        state = data['state']
        
        # We need to transform the string values to numerical values using our encoders
        # .transform expects an array-like
        crop_encoded = crop_encoder.transform([crop])[0]
        state_encoded = state_encoder.transform([state])[0]
        
        # Predict the yield
        features = np.array([[crop_encoded, state_encoded]])
        prediction = model.predict(features)[0]
        
        return jsonify({'success': True, 'prediction': round(prediction, 2)})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

if __name__ == "__main__":
    app.run(debug=True, port=8000)
