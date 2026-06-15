from src.train import train_model
from src.evaluate import evaluate_model

def main():
    data_path = "data/salary_data.csv"
    print("Starting training...")
    try:
        model, X_test, y_test = train_model(data_path)
        print("Training completed.")

        mse = evaluate_model(model, X_test, y_test)
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
