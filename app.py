from flask import Flask, render_template, request, jsonify
import cv2, numpy as np, base64
from tensorflow.keras.models import load_model

app = Flask(__name__)
model = load_model('hand_gesture_model.h5')
labels = ['Palm', 'I', 'Fist', 'L', 'OK']  # Match your gesture_map

def preprocess_image(data_url):
    encoded = data_url.split(',')[1]
    nparr = np.frombuffer(base64.b64decode(encoded), np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(cv2.resize(img,(64,64)), cv2.COLOR_BGR2GRAY)/255.0
    img = np.expand_dims(img, axis=0)
    img = np.expand_dims(img, axis=-1)
    return img

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    img = preprocess_image(data['image'])
    pred_prob = model.predict(img)[0]        # Prediction probabilities
    max_prob = np.max(pred_prob)             # Highest probability
    if max_prob < 0.6:                       # Confidence threshold (60%)
        gesture = "No Hand Detected"
    else:
        gesture = labels[np.argmax(pred_prob)]
    return jsonify({'gesture': gesture})


if __name__ == '__main__':
    app.run(debug=True)
