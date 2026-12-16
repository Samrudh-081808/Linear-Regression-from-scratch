import pandas as pd
import matplotlib.pyplot as plt

from train import train_model
from model import predict_fare


# Load dataset
data = pd.read_csv(
    "https://download.mlcc.google.com/mledu-datasets/chicago_taxi_train.csv"
)


# Select features and target variable
X = data["TRIP_MILES"].values
y = data["FARE"].values


# Initialise parameters
weight = 1
bias = 0

learning_rate = 0.003
iterations = 20000


# Generate predictions before training
predictions_before = predict_fare(X, weight, bias)


# Train model
weight, bias, iterations_history, mse_history = train_model(
    X, y, weight, bias, learning_rate, iterations
)


# Generate predictions after training
predictions_after = predict_fare(X, weight, bias)


# Display results
print("Final Weight:", weight)
print("Final Bias:", bias)
print("Final MSE:", mse_history[-1])


# Plot results
fig, axes = plt.subplots(1, 3, figsize=(18, 5))


# Before training
axes[0].scatter(predictions_before, y)
axes[0].set_title("Before Training")
axes[0].set_xlabel("Predicted Fares")
axes[0].set_ylabel("Actual Fares")
axes[0].grid(True)


# After training
axes[1].scatter(predictions_after, y)
axes[1].set_title("After Training")
axes[1].set_xlabel("Predicted Fares")
axes[1].set_ylabel("Actual Fares")
axes[1].grid(True)


# Gradient descent loss curve
axes[2].plot(iterations_history, mse_history)
axes[2].set_title("Gradient Descent - Loss Curve")
axes[2].set_xlabel("Iterations")
axes[2].set_ylabel("Mean Squared Error")
axes[2].grid(True)


plt.tight_layout()
plt.show()