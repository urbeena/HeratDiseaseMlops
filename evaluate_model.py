
import os
import json
import pickle
import numpy as np
import joblib

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    precision_score,
    recall_score
)


def evaluate_model(model_path, X_test, y_test):

    model_files = [
        f for f in os.listdir(model_path)
        if f.endswith("_model.pkl")
    ]

    results = {}
    models_dict = {}

    for model_file in model_files:

        with open(
            os.path.join(model_path, model_file), "rb"
        ) as f:
            model = pickle.load(f)

        models_dict[model_file] = model

        print(f"\nEvaluating: {model_file}")

        y_pred = model.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        precision = precision_score(
            y_test, y_pred, zero_division=0
        )
        recall = recall_score(
            y_test, y_pred, zero_division=0
        )

        # Use predicted probabilities for ROC-AUC
        if hasattr(model, "predict_proba"):
            y_score = model.predict_proba(X_test)[:, 1]
            auc_score = roc_auc_score(y_test, y_score)
        else:
            auc_score = roc_auc_score(y_test, y_pred)

        print("Accuracy:", round(accuracy, 2))
        print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
        print("F1 Score:", round(f1, 2))
        print("ROC AUC:", round(auc_score, 2))
        print("Precision:", round(precision, 2))
        print("Recall:", round(recall, 2))

        results[model_file] = {
            "accuracy": float(accuracy),
            "f1_score": float(f1),
            "roc_auc_score": float(auc_score),
            "precision_score": float(precision),
            "recall_score": float(recall)
        }

    # Select best model using accuracy
    best_model_name = max(
        results,
        key=lambda x: results[x]["accuracy"]
    )

    best_model = models_dict[best_model_name]

    os.makedirs("models", exist_ok=True)
    os.makedirs("metrics", exist_ok=True)

    joblib.dump(best_model, "models/best_model.pkl")

    with open("metrics/scores.json", "w") as f:
        json.dump(results, f, indent=4)

    print("\nBest model:", best_model_name)
    print("Evaluation completed!")


def main():

    data = np.load("processed/train_test.npz")

    X_test = data["X_test"]
    y_test = data["y_test"]

    evaluate_model(
        "models/trained",
        X_test,
        y_test
    )


if __name__ == "__main__":
    main()
