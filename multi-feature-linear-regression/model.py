import numpy as np

def predict_fare(X, weights, bias):
    predictions = np.dot(X, weights) + bias
    return predictions

def calculate_gradients(X, Y, predictions):
    error = predictions - Y

    dw = (2 / len(X)) * np.dot(X.T, error)
    db = (2 / len(X)) * np.sum(error)

    return dw, db

def update_parameters(weights, bias, dw, db, learning_rate):
    weights = weights - learning_rate * dw
    bias = bias - learning_rate * db

    return weights, bias

def calculate_mse(predictions, Y):
    mse = np.mean((predictions - Y) ** 2)
    return mse
