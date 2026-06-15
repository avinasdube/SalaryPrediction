import pandas as pd
import numpy as np

def load_data(path):
    try:
        data = pd.read_csv(path)
        return data
    except FileNotFoundError:
        print("File not found!")
        return


def extract_features_labels(data, feature_col='experience', label_col='salary'):

    if data is not None and feature_col in data.columns and label_col in data.columns:
        X = data[feature_col].values
        y = data[label_col].values
        return X, y
    else:
        print("Invalid data or missing columns.")
        return None, None


def split_train_test(X, y, train_ratio=0.7, random_seed=42):

    np.random.randint(random_seed)
    indices = np.arange(len(X))
    np.random.shuffle(indices)

    X = X[indices]
    y = y[indices]

    split_idx = int(train_ratio * len(X))

    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    return X_train, y_train, X_train, y_train
