# ANN_house_Price_Prediction_dataset

# 🏠 California House Price Prediction using Artificial Neural Networks (ANN)

An end-to-end Deep Learning regression project built with Python, TensorFlow/Keras, and Scikit-Learn to predict California median house values based on demographic, geographic, and housing features.

---

## 📌 Project Overview

Accurate real estate valuation relies on capturing complex, non-linear relationships between location, income levels, and property characteristics. This project implements a multi-layer feedforward Artificial Neural Network (ANN) trained on the California Housing dataset (`20,640` records) to estimate median house prices and export the trained artifacts for deployment.

---

## 📊 Dataset & Features

The dataset (`housing.csv`) contains **20,640 samples** (20,433 after removing missing values) across **9 input features** and **1 target variable**:

* **Geographic Features:** `longitude`, `latitude`, `ocean_proximity` (`<1H OCEAN`, `INLAND`, `NEAR OCEAN`, `NEAR BAY`, `ISLAND`)
* **Property Metrics:** `housing_median_age`, `total_rooms`, `total_bedrooms`
* **Demographic Metrics:** `population`, `households`, `median_income`
* **Target Variable:** `Price` (renamed from `median_house_value`)

---

## ⚙️ Data Preprocessing Pipeline

1. **Data Cleaning:** Inspected null values (`207` missing entries in `total_bedrooms`) and removed incomplete rows to ensure clean model inputs.
2. **Categorical Encoding:** Mapped `ocean_proximity` categories to numerical representations (`0`–`4`).
3. **Train-Test Split:** Partitioned the dataset into **80% training (`16,346` rows)** and **20% testing (`4,087` rows)** (`random_state=42`).
4. **Feature Scaling:** Applied `MinMaxScaler` fitted strictly on `X_train` and transformed `X_test` to normalize feature ranges for stable neural network convergence.

---

## 🧠 Model Architecture & Training

Built a 4-layer `Sequential` neural network in **Keras**:

* **Input / Hidden Layer 1:** `Dense(1000, activation='relu')`
* **Hidden Layer 2:** `Dense(500, activation='relu')`
* **Hidden Layer 3:** `Dense(250, activation='relu')`
* **Output Layer:** `Dense(1, activation='linear')`
* **Total Trainable Parameters:** `636,001`

### Training Configuration
* **Optimizer:** `RMSprop`
* **Loss Function:** Mean Squared Error (`mse`)
* **Evaluation Metric:** Mean Absolute Error (`mae`)
* **Regularization / Callbacks:** `EarlyStopping` monitoring `val_loss` (`restore_best_weights=True`)
* **Visualization:** Plotted Training vs. Validation Loss curves using Matplotlib to monitor convergence and diagnose overfitting.

---

## 🚀 Inference & Model Persistence

* **Custom Prediction Pipeline:** Created a `pred()` helper function that accepts raw property features, scales them using the fitted `MinMaxScaler`, and outputs predicted house valuations.
* **Saved Artifacts:**
  * `ann_house.h5` — Serialized Keras ANN model
  * `scale.pkl` — Pickled `MinMaxScaler` instance for consistent inference preprocessing

---

## 🛠️ Tech Stack

* **Language:** Python 3
* **Data Manipulation & Visualization:** Pandas, NumPy, Matplotlib, Seaborn
* **Machine Learning & Preprocessing:** Scikit-Learn (`train_test_split`, `MinMaxScaler`, regression metrics)
* **Deep Learning:** TensorFlow / Keras (`Sequential`, `Dense`, `EarlyStopping`)

---

## 💻 How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com
   cd ann-house-price-prediction
   ```
2. Install dependencies:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn tensorflow
   ```
3. Open and run `ANN_house_Price_Prediction_iVfOLN.ipynb` in Jupyter Notebook or JupyterLab.
