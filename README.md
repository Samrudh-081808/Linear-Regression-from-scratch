# 📈 Linear Regression From Scratch

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat-square)

> Building Machine Learning algorithms from scratch to understand what's happening under the hood.

## ⚡ TL;DR

Built a Linear Regression model using NumPy to predict Chicago taxi fares based on trip distance.

**Implemented:**
- 🎯 Predictions and Mean Squared Error
- 📐 Gradient calculations using derivatives
- ⚙️ Gradient Descent
- 📊 Training and loss visualisation

**No Scikit-learn, TensorFlow or Keras used for training.**

## 📊 Results

| Metric | Before | After |
|---|---:|---:|
| MSE | 16.6584 | 14.0252 |

<badge color="success">15.8% reduction in training MSE</badge>

### ⚙️ Training Configuration

| Parameter | Value |
|---|---:|
| Learning rate | 0.003 |
| Iterations | 20,000 |
| Final weight | 2.2781 |
| Final bias | 5.0213 |

## 🧠 Project Structure

```text
Linear-Regression-from-scratch/
│
├── data/
├── single-feature-linear-regression/
│   ├── plots/
│   ├── experiments.py
│   ├── main.py
│   ├── model.py
│   └── train.py
│
├── multi-feature-linear-regression/
├── README.md
└── requirements.txt
```

## 🚀 Run Locally

```bash
git clone https://github.com/Samrudh-081808/Linear-Regression-from-scratch.git

cd Linear-Regression-from-scratch/single-feature-linear-regression

pip install -r ../requirements.txt

python main.py
```

---
