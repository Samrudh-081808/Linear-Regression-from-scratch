import numpy as np
from model import predict_fare, calculate_mse, calculate_gradients, update_parameters


def train_model(X, Y, weights, bias, learning_rate, iterations):
    iterations_history = []
    mse_history = []

    for i in range(iterations):
        predictions = predict_fare(X, weights, bias)

        dw, db = calculate_gradients(X, Y, predictions)

        weights, bias = update_parameters(
            weights, bias, dw, db, learning_rate
        )

        predictions = predict_fare(X, weights, bias)
        mse = calculate_mse(predictions, Y)

        iterations_history.append(i)
        mse_history.append(mse)

        if i % 1000 == 0:
            print(f"Iteration {i}: MSE = {mse}")

    return weights, bias, iterations_history, mse_history
