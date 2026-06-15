import matplotlib.pyplot as plt

def mean_squarred_error(y_true, y_pred):
    return ((y_true - y_pred)**2) / len(y_pred)

def plot_predictions(X, y_true, y_pred, path):
    plt.figure(figsize=(8, 5))
    plt.scatter(X, y_true, color='blue', label='Actual')
    plt.plot(X, y_pred, color='red', label='Predicted')
    plt.xlabel("Experience")
    plt.ylabel("Salary")
    plt.legend()
    plt.savefig(path)
    plt.close()
