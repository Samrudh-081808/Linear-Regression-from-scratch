import numpy as np

# Prediction Function

def predict_fare(trip_miles , weight , bias):

    # Calculate the predicted fare
    predicted_fare = weight * trip_miles + bias                          
    return predicted_fare

# MSE Function

def calculate_mse(predicted, actual):
    # Calculate the Mean Squared Error (MSE)
    mse = np.mean((predicted - actual) ** 2)
    return mse


# Gradient Calculation Function
def calculate_gradients(X, Y, predictions):

    error = predictions - Y

    dw = (2 / len(X)) * np.sum(X * error)
    db = (2 / len(X)) * np.sum(error)

    return dw, db

# Parameter Update Function
def update_parameters(weight, bias, dw, db, learning_rate):

    weight = weight - learning_rate * dw
    bias = bias - learning_rate * db

    return weight, bias
