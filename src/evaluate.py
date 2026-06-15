import numpy as np
from src.utils import mean_squarred_error, plot_predictions

def evaluate_model(model, X_test, y_test, output_path="results/"):
    predictions = model.predict(X_test)
    mse = mean_squarred_error(y_test, predictions)
    plot_predictions(X_test, y_test, predictions, output_path + "plot.png")

    import pandas as pd
    df = pd.DataFrame({'Experience': X_test, 'Actual Salary': y_test, 'Predicted Salary': predictions})
    df.to_csv(output_path + "predictions.csv", index=False)

    corr = np.corrcoef(y_test, predictions)[0, 1]
    mse = float(np.mean(mse))  # Ensure mse is a scalar
    print(f"MSE: {mse:.4f}")
    print(f"Corrrelation Coefficient: {corr:.4f}")

    return mse
