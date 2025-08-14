# Facial Recognition Smile Detection Project
## Project Description
This project is a facial recognition application that detects whether a person is smiling or not. The system uses both a **MobileNet CNN** for deep learning and classical machine learning models (Logistic Regression, Random Forest, SVM) with **HOG features**. Users can upload an image through a Flask web application, select a model, and view the predicted class and confidence score.
---

## Setup and Run Instructions
### Prerequisites
- Python 3.8 or higher
- pip package manager

### Installation
1. Clone the repository:
```bash
git clone <your-repo-url>
cd <repo-folder>
Install required packages:

pip install -r requirements.txt
Make sure the models folder contains:
best_mobilenet_model.h5
logistic_model.pkl
random_forest_model.pkl
svm_model.pkl
hog_scaler.pkl
Run the Flask app:

python app.py
Open your browser and go to:
http://127.0.0.1:5000/

Dataset Information
The dataset consists of facial images labeled as Smiling or Not Smiling.
It was preprocessed to remove duplicates, balance classes, and resize images for CNN input.
HOG features were extracted from images for classical ML models.

Models and Performance:
Model	Accuracy:
MobileNet CNN	70%
Logistic Regression	71.5%
Random Forest	74%
SVM	70%

MobileNet CNN uses image augmentation for better generalization.
Logistic Regression, Random Forest, and SVM are trained on HOG features extracted from images.

Team Member Roles
Data Cleaning, GitHub Repo - Sneha Painuli (C0933116)
Preprocessing & Data Augmentation for CNN - Japjeet kaur (C0937720)
Feature Extraction (HOG) & Traditional ML Models - Fridolin Franklin (C0933030)
Model Integration & Prediction Logic in Flask - Naijel Roy (C0933080)
Flask UI & EDA - Aswin Sivakumar(C0935609)

Usage
Upload an image through the web app.
Select a model from the dropdown menu.
View the predicted class and confidence score.
Compare performance metrics across all models using the table on the UI.

