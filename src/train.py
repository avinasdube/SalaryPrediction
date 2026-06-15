from src.model import LinearRegressionModel
from src.load_data import load_data, extract_features_labels, split_train_test

import numpy as np

def train_model(data_path):
    data = load_data(data_path)
    X, y = extract_features_labels(data)
    X_train, y_train, X_test, y_test = split_train_test(X, y, train_ratio=0.7)

    # Example normalization in your train_model function (not in model.py)
    X_mean = X_train.mean()
    X_std = X_train.std()
    y_mean = y_train.mean()
    y_std = y_train.std()

    X_train_norm = (X_train - X_mean) / X_std
    y_train_norm = (y_train - y_mean) / y_std

    model = LinearRegressionModel()
    model.fit(X_train_norm, y_train_norm, epochs=10000, lr=0.001)

    return model, X_test, y_test
