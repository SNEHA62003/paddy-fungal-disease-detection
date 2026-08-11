# 🌾 Fungal Disease Detection in Paddy Leaves

An AI-powered web app that detects fungal diseases in paddy (rice) leaves from a photo. Upload an image of a paddy leaf, and the app identifies the disease, estimates how severe the infection is, and gives you management tips to treat it.

## What it does

1. **Upload** a photo of a paddy leaf.
2. The app analyzes it using three different machine learning models and shows their predictions side by side.
3. It estimates the **severity** of the infection (Mild / Moderate / Severe / Profound) based on how much of the leaf area is affected.
4. It gives **management tips** — practical steps and fungicide treatments for the detected disease.

## Diseases it can detect

- Leaf Blast
- Brown Spot
- Leaf scald
- Sheath Blight
- (and Healthy Rice Leaf, for leaves with no infection)

## How it works

The app combines three models to make its prediction:

- **VANDER + XGBoost** — uses handcrafted image features (color histograms, brightness, and a vegetation index) fed into an XGBoost classifier.
- **Random Forest** — trained on the same handcrafted features, as a second opinion.
- **CNN (Convolutional Neural Network)** — a small deep learning model trained directly on the leaf images.

Severity is calculated separately by measuring how much of the leaf shows visible lesions/fungal damage using image thresholding.

## Project structure

```
plant_disease_streamlit/
├── app.py                  # The Streamlit app (loads saved models, no training)
├── train.py                # Run this once locally to train and save the models
├── requirements.txt        # Python dependencies
├── .gitignore               # Excludes venv/ and the dataset from git
├── README.md
├── saved_models/           # Created by train.py — small model files (deploy this)
│   ├── rf_model.joblib
│   ├── xgb_model.joblib
│   ├── cnn_model.keras
│   └── accuracies.json
└── plant disease dataset/  # Training images — used locally only, never deployed
    ├── Healthy Rice Leaf/
    ├── Leaf Blast/
    ├── Brown Spot/
    ├── Leaf scald/
    └── Sheath Blight/
```

## Setup

### 1. Install Python
Python 3.10 or 3.11 recommended.

### 2. Create a virtual environment
**Windows:**
```
python -m venv venv
venv\Scripts\activate
```
**macOS/Linux:**
```
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies
```
pip install -r requirements.txt
```

### 4. Add the dataset (for training only)
Place the `plant disease dataset` folder in the same directory as `train.py`, with one sub-folder per class as shown in the project structure above (folder names must match exactly, including capitalization — e.g. `Leaf scald` with a lowercase "s"), each containing the `.jpg`/`.png` training images for that class.

Alternatively, set an environment variable to point to a dataset stored elsewhere:
```
# Windows
set DATASET_PATH=D:\path\to\plant disease dataset

# macOS/Linux
export DATASET_PATH=/path/to/plant disease dataset
```

### 5. Train the models (run once, locally)
```
python train.py
```
This loads your dataset, trains all three models, and saves them into a `saved_models/` folder. This step can take a while for a large dataset — let it finish. You only need to re-run it if you change the dataset or the model code.

### 6. Run the app
```
streamlit run app.py
```
This opens the app in your browser at `http://localhost:8501`. The app loads the saved models from `saved_models/` — it does not retrain, so it starts up quickly.

## Usage

1. **Home page** — upload a paddy leaf image.
2. **Results page** — see predictions from all three models, plus the estimated severity and affected area.
3. **Measures page** — see recommended treatment and management tips for the detected fungal disease.

Navigate between pages using the on-screen buttons.

## Deployment

Because training happens separately (via `train.py`), you can deploy this app to a free hosting service like **Streamlit Community Cloud** without ever uploading your dataset:

1. Run `python train.py` locally to generate `saved_models/`.
2. Push `app.py`, `requirements.txt`, and the `saved_models/` folder to a GitHub repository. The `.gitignore` file already excludes `venv/` and the `plant disease dataset/` folder, so they won't be committed.
3. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, and click **Create app**.
4. Point it at your repository and `app.py`, then click **Deploy**.

Because the app just loads small saved model files instead of training on the server, it starts up fast and works well even on free hosting tiers.

## Tech stack

- **Streamlit** — web interface
- **OpenCV** — image processing and feature extraction
- **scikit-learn** — Random Forest classifier
- **XGBoost** — gradient boosting classifier
- **TensorFlow / Keras** — CNN model
- **joblib** — saving/loading the Random Forest and XGBoost models
- **Matplotlib** — severity and accuracy charts