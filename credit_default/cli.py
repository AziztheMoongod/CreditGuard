import argparse
import pickle
import numpy as np
import os

print("started")
def load_model(model_path="models/xgb_credit_model.pkl"):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}. Train it first.")
    with open(model_path, "rb") as f:
        return pickle.load(f)

def main():
    parser = argparse.ArgumentParser(description="Predict credit default risk")

    parser.add_argument("--age", type=int, required=True, help="Age of the person")
    parser.add_argument("--debt_ratio", type=float, required=True, help="Debt ratio")
    parser.add_argument("--monthly_income", type=float, required=True, help="Monthly income")
    parser.add_argument("--dependents", type=int, required=True, help="Number of dependents")

    args = parser.parse_args()

    # Put features into correct order (must match training features!)
    features = np.array([[args.age, args.debt_ratio, args.monthly_income, args.dependents]])

    model = load_model()
    prob = model.predict_proba(features)[0, 1]
    pred = model.predict(features)[0]

    print(f"➡️ Default Probability: {prob:.4f}")
    print(f"➡️Prediction: {'Default' if pred == 1 else 'No Default'}")

if __main__ == "__main__":
    main()