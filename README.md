# CyP-Crop-Yield-Prediction

## 🌾 Description

This project predicts crop yields using machine learning and deep learning models.
It analyzes soil, climate, and crop parameters to provide accurate yield predictions.

## 📊 Dataset

The dataset is large and not included in the repository.


### Features

* State_Name
* Season
* Crop
* N, P, K (soil nutrients)
* pH
* Rainfall
* Temperature
* Area_in_hectares
* Humidity_calculated
* Yield_ton_per_hec (target)

## 🛠 Modeling

The project includes:

* Random Forest
* XGBoost
* Gradient Boosting
* MLP (scikit-learn)
* DNN (PyTorch)
* CNN (PyTorch)
* Stacking ensemble

### Training

Training scripts are available in `src/train.py` and preprocessing in `src/preprocessing.py`.

### Evaluation

Evaluation is handled in `src/evaluate.py` with visualizations saved in `static/images/`.

## 💾 Saved Models

Trained models are not included due to size.


## 📈 Results
# CyP-Crop-Yield-Prediction

## Model Performance



* Feature importance plots

* Confusion matrices
* Learning curves
* Model comparison

## ⚙️ Installation

1. Clone the repository:

```bash
git clone https://github.com/USERNAME/CyP-Crop-Yield-Prediction.git
cd CyP-Crop-Yield-Prediction
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

## 🚀 Run Commands

### Train a model:

```bash
python src/train.py
```

### Evaluate a model:

```bash
python src/evaluate.py
```

### Run notebook experiments:

Open `notebooks/experiments.ipynb` in Jupyter.

## 📸 Images

Check `static/images/` for:

* Confusion matrices
* Feature importance plots
* Learning curves

## 📄 License

MIT License
