import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from train import train_model
from model import predict_fare


# Load dataset
data = pd.read_csv(
    "https://download.mlcc.google.com/mledu-datasets/chicago_taxi_train.csv"
)

# Converting trip seconds to trip minutes
data["TRIP_MINUTES"] = data["TRIP_SECONDS"] / 60


X = data[["TRIP_MILES", "TRIP_MINUTES"]].values
Y = data["FARE"].values

# Initialise parameters
weights = np.array([0.0, 0.0])
bias = 0.0

learning_rate = 0.0003
iterations = 20000
# Predictions before training
predictions_before = predict_fare(X, weights, bias)

#Train model

weights, bias, iterations_history, mse_history = train_model(X, Y, weights, bias, learning_rate, iterations)

# Generate predictions after training
predictions_after = predict_fare(X, weights, bias)


# Plot
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Before training
axes[0].scatter(predictions_before, Y)
axes[0].set_title("Before Training")
axes[0].set_xlabel("Predicted Fares")
axes[0].set_ylabel("Actual Fares")
axes[0].grid(True)

# After training
axes[1].scatter(predictions_after, Y)
axes[1].set_title("After Training")
axes[1].set_xlabel("Predicted Fares")
axes[1].set_ylabel("Actual Fares")
axes[1].grid(True)

# Loss curve
axes[2].plot(iterations_history, mse_history)
axes[2].set_title("Gradient Descent - Loss Curve")
axes[2].set_xlabel("Iterations")
axes[2].set_ylabel("Mean Squared Error")
axes[2].grid(True)

plt.tight_layout()
plt.show()
