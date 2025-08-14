from flask import Flask, request, render_template, redirect, send_from_directory
from werkzeug.utils import secure_filename
import os
import cv2
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from skimage.feature import hog
from skimage.color import rgb2gray

# Flask setup
app = Flask(__name__)
UPLOAD_FOLDER = 'uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load models
mobilenet_model = load_model(r"C:\Users\sneha\Downloads\flask_update\flask_update\best_mobilenet_model.h5")

with open(r"C:\Users\sneha\Downloads\flask_update\flask_update\logistic_model.pkl", "rb") as f:
    log_model = pickle.load(f)

with open(r"C:\Users\sneha\Downloads\flask_update\flask_update\random_forest_model.pkl", "rb") as f:
    rf_model = pickle.load(f)

with open(r"C:\Users\sneha\Downloads\flask_update\flask_update\svm_model.pkl", "rb") as f:
    svm_model = pickle.load(f)

with open(r"C:\Users\sneha\Downloads\flask_update\flask_update\hog_scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# Feature extractor for HOG
def extract_hog_features(image):
    image = cv2.resize(image, (64, 64))
    gray = rgb2gray(image)
    features = hog(gray, orientations=9, pixels_per_cell=(8, 8),
                   cells_per_block=(2, 2), block_norm='L2-Hys')
    return features

# Home page with upload form
@app.route('/')
def home():
    return render_template('index.html')

# Route to serve uploaded images
@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

# Prediction route (runs all models)
@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return redirect('/')

    file = request.files['file']

    if file.filename == '':
        return redirect('/')

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    # Load image
    img = cv2.imread(filepath)
    if img is None:
        return "❌ Could not load image."

    # --- MobileNet prediction ---
    img_resized = cv2.resize(img, (128, 128))
    img_array = img_resized.astype('float32') / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    pred_mobilenet = mobilenet_model.predict(img_array)[0][0]
    label_mobilenet = 'Smiling 😊' if pred_mobilenet > 0.5 else 'Not Smiling 😐'
    confidence_mobilenet = pred_mobilenet if pred_mobilenet > 0.5 else 1 - pred_mobilenet

    # --- HOG features for classical models ---
    hog_feat = extract_hog_features(img)
    hog_scaled = scaler.transform([hog_feat])

    # Logistic Regression
    pred_log = log_model.predict(hog_scaled)[0]
    prob_log = log_model.predict_proba(hog_scaled)[0]
    label_log = 'Smiling 😊' if pred_log == 1 else 'Not Smiling 😐'
    confidence_log = prob_log[pred_log]

    # Random Forest
    pred_rf = rf_model.predict(hog_scaled)[0]
    prob_rf = rf_model.predict_proba(hog_scaled)[0]
    label_rf = 'Smiling 😊' if pred_rf == 1 else 'Not Smiling 😐'
    confidence_rf = prob_rf[pred_rf]

    # SVM
    pred_svm = svm_model.predict(hog_scaled)[0]
    try:
        prob_svm = svm_model.predict_proba(hog_scaled)[0]
        confidence_svm = prob_svm[pred_svm]
    except AttributeError:
        # SVM might not have predict_proba if not calibrated
        decision = svm_model.decision_function(hog_scaled)[0]
        confidence_svm = 1 / (1 + np.exp(-decision))
        confidence_svm = confidence_svm if pred_svm == 1 else 1 - confidence_svm
    label_svm = 'Smiling 😊' if pred_svm == 1 else 'Not Smiling 😐'

    return render_template('result.html',
                           image_file=filename,
                           label_mobilenet=label_mobilenet,
                           confidence_mobilenet=round(confidence_mobilenet*100, 2),
                           label_log=label_log,
                           confidence_log=round(confidence_log*100, 2),
                           label_rf=label_rf,
                           confidence_rf=round(confidence_rf*100, 2),
                           label_svm=label_svm,
                           confidence_svm=round(confidence_svm*100, 2))

if __name__ == '__main__':
    app.run(debug=True)
