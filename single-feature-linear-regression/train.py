import numpy as np
from model import predict_fare, calculate_mse, calculate_gradients, update_parameters


def train_model(X, Y, weight, bias, learning_rate, iterations):
    
    weight = 0
    bias = 0
    learning_rate = 0.001
    mse_history = np.array([])
    iterations_history = np.array([])

    for i in range(iterations + 1):
        predictions = predict_fare(X, weight, bias)
        dw, db = calculate_gradients(X, Y, predictions)
        weight, bias = update_parameters(weight, bias, dw, db, learning_rate)

        # Checking Progress after every 1000 iterations
        if i % 1000 == 0:
            print(f"Iteration {i}: MSE = {calculate_mse(predictions, Y):.14f}")
            mse_history = np.append(mse_history, calculate_mse(predictions, Y))
            iterations_history = np.append(iterations_history, i)

    return weight, bias, iterations_history, mse_history
