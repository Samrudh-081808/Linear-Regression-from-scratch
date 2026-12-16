import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
chicago_taxi_dataset = pd.read_csv("https://download.mlcc.google.com/mledu-datasets/chicago_taxi_train.csv")    


# # print(chicago_taxi_dataset.head())  # first five columns also can state head(10)
# # print(chicago_taxi_dataset.shape)
# # print(chicago_taxi_dataset.columns)

# # print(chicago_taxi_dataset.describe()) # gives out mean, std, min, max, 25%, 50%, 75% of the dataset
# # chicago_taxi_dataset.info() # tells about the dataset, how many rows, columns, data types, and memory usage
# # print(chicago_taxi_dataset.isnull().sum()) # tells about the null values in the dataset, if any column has null values it will show the count of null values in that column


# # Visualizing Fare
# # plt.figure(figsize=(10, 5))

# # plt.hist(chicago_taxi_dataset["FARE"], bins=50)

# # plt.xlabel("Fare ($)")
# # plt.ylabel("Number of trips")
# # plt.title("Distribution of Taxi Fares")

# # plt.show()


# # Fare vs Trip Distance

# # plt.figure(figsize=(10, 5))

# # plt.scatter(
# #     chicago_taxi_dataset["TRIP_MILES"],
# #     chicago_taxi_dataset["FARE"]
# # )

# # plt.xlabel("Trip Distance (miles)")
# # plt.ylabel("Fare ($)")
# # plt.title("Trip Distance vs Fare")

# # plt.show()


# # Reducing the dataset columns to only the relevant ones for our analysis

training_df = chicago_taxi_dataset[["TRIP_MILES", "FARE" , "TRIP_SECONDS" , "COMPANY" , "PAYMENT_TYPE" , "TIP_RATE"]]

# print(training_df.describe(include="all"))


# # Now to see which features have the strongest correlation with the fare, we can use the corr() method to compute the correlation matrix for our dataset.

# print(training_df.corr(numeric_only=True))

# # Fare has strong linear correlation with trip distance and trip seconds, which makes sense since longer trips should cost more. The tip rate almost is not correlated with the fare, which is also expected since tips are usually a percentage of the fare. The company and payment type features are categorical, so they don't have a correlation value.

# # matrix 

# fig = px.scatter_matrix(
#     training_df,
#     dimensions=["FARE", "TRIP_MILES", "TRIP_SECONDS"]
# )

# fig.write_html("scatter_matrix.html", auto_open=False)

# # 9 graphs each com[aring each other, so we can see the correlation between each feature and the fare. The diagonal shows the distribution of each feature. ]

# # TRIP_MILES shows 0.975 very postive correlation with FARE


finalized_training_df = training_df[["TRIP_MILES", "FARE"]]




# print(X.shape)
# print(y.shape)






# predicted_fare = predict_fare(10, 2.5, 3.0)

# print(f"Predicted fare for a 10-mile trip: ${predicted_fare:.2f}")

# error

# def calculate_error(predicted, actual):
#     # Calculate the error between predicted and actual fare
#     error = predicted - actual
#     return error

# since this can be negative or positive, we can take the absolute value of the error to get the magnitude of the error without considering its direction. This is useful when we want to measure how far off our predictions are from the actual values, regardless of whether they are overestimations or underestimations.

def predict_fare(trip_miles , weight , bias):

    # Calculate the predicted fare
    predicted_fare = weight * trip_miles + bias                           # its a whole array numpy array, so we can use vectorized operations to calculate the predicted fare for all trip distances at once. This is more efficient than using a loop to calculate the predicted fare for each trip distance individually.
    return predicted_fare

def calculate_mse(predicted, actual):
    # Calculate the Mean Squared Error (MSE)
    mse = np.mean((predicted - actual) ** 2)
    return mse



X = finalized_training_df["TRIP_MILES"].values
Y = finalized_training_df["FARE"].values


weight = 2.5  # Example weight (slope)
bias = 3.0    # Example bias (intercept)

def calculate_gradients(X, Y, predictions):

    error = predictions - Y

    dw = (2 / len(X)) * np.sum(X * error)
    db = (2 / len(X)) * np.sum(error)

    return dw, db

def update_parameters(weight, bias, dw, db, learning_rate):

    weight = weight - learning_rate * dw
    bias = bias - learning_rate * db

    return weight, bias

weight = 2.5
bias = 3.0
learning_rate = 0.003


# # One time run of the gradient descent algorithm to update the weight and bias parameters based on the gradients calculated from the predictions and actual values.
# predictions = predict_fare(X, weight, bias)

# dw, db = calculate_gradients(X, Y, predictions)

# weight, bias = update_parameters(
#     weight, bias, dw, db, learning_rate
# )


for i in range(20000):
    predictions = predict_fare(X, weight, bias)
    dw, db = calculate_gradients(X, Y, predictions)
    weight, bias = update_parameters(weight, bias, dw, db, learning_rate)

    # To Check the progress of the gradient descent algorithm, we can print the mean squared error (MSE) every 1000 iterations. This will allow us to see how the MSE decreases over time as the weight and bias parameters are updated to minimize the error between the predicted fares and the actual fares in the dataset.
    if i % 1000 == 0:
        print(f"Iteration {i}: MSE = {calculate_mse(predictions, Y):.14f}")
    

# after 5000 iterations of gradient descent, the weight and bias parameters have been updated to minimize the mean squared error between the predicted fares and the actual fares in the dataset. The final values of weight and bias can be used to make predictions for new trip distances.

# lets try checking out the mse

mse = calculate_mse(predictions, Y)

print(f"mse: {mse:.14f}")
print(f"Final weight: {weight:.4f}")
print(f"Final bias: {bias:.4f}")
