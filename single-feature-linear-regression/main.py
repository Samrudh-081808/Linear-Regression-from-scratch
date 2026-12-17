import pandas as pd
import matplotlib.pyplot as plt

from train import train_model
from model import predict_fare


# Load dataset
data = pd.read_csv(
    "data/chicago_taxi_train.csv"
)


