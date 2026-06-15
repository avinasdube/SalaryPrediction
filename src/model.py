import numpy as np

class LinearRegressionModel:
    def __init__(self):
        self.weight = 0
        self.bias = 0

    def fit(self, X, y, epochs=100, lr=0.0001):
        X = np.array(X)
        y = np.array(y)
        n = len(X)
        for _ in range(epochs):
            y_pred = self.weight * X + self.bias

            # Use numpy operations for gradients
            dw = (-2/n) * np.dot((y - y_pred), X)
            db = (-2/n) * np.sum(y - y_pred)

            self.weight -= lr * dw
            self.bias -= lr * db

    def predict(self, X):
        X = np.array(X)
        return self.weight * X + self.bias
