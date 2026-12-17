# 📈 Linear Regression from Scratch

A hands-on implementation of **single-feature and multi-feature linear regression** using Python and NumPy.

## ⚡ TL;DR

Built linear regression models from scratch using gradient descent, without relying on ML frameworks for model training.

- Single-feature model: `TRIP_MILES`
- Two-feature model: `TRIP_MILES` + `TRIP_MINUTES`
- Dataset: Chicago Taxi Trips
- Training examples: 31,694

## 🧠 Models

### 1. Single-Feature Linear Regression

Uses trip distance to predict fare.

`predicted_fare = weight * trip_miles + bias`

### 2. Two-Feature Linear Regression

Uses both trip distance and trip duration.

`predicted_fare = w1 * trip_miles + w2 * trip_minutes + bias`

Implemented using NumPy operations, including `np.dot()` for vectorised predictions and gradient calculations.

## 📊 Results

| Metric | Single Feature | Two Features |
|---|---:|---:|
| Features | 1 | 2 |
| Learning rate | 0.003 | 0.0003 |
| Iterations | 20,000 | 20,000 |
| Training MSE | 14.0252 | **12.08** |

### Improvement

The two-feature model achieved approximately **13.87% lower training MSE** than the single-feature model.

Adding trip duration provided additional information that helped the model predict fares.

*Note: These are training-set results, obtained using different learning rates and iteration counts. They are not a controlled comparison of generalisation performance.*

## 🛠️ Concepts Implemented

- Linear regression
- Mean Squared Error (MSE)
- Gradient descent
- Weight and bias optimisation
- Multiple input features
- NumPy vectorisation and dot products
- Loss tracking and visualisation

## 📂 Project Structure

```text
Linear-Regression-from-scratch/
│
├── data/
│
├── single-feature-linear-regression/
│   ├── plots/
│   ├── main.py
│   ├── model.py
│   └── train.py
│
├── multi-feature-linear-regression/
│   ├── main.py
│   ├── model.py
│   └── train.py
│
├── README.md
└── requirements.txt
```

## 🚀 Run Locally

```bash
git clone https://github.com/Samrudh-081808/Linear-Regression-from-scratch.git

cd Linear-Regression-from-scratch

pip install -r requirements.txt

cd multi-feature-linear-regression

python main.py
```

## 🎯 Purpose

The goal of this project was to understand how linear regression works internally by implementing its core components rather than simply using a prebuilt machine learning library.

More experiments and models will be added as I continue learning machine learning.