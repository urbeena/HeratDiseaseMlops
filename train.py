
import os
import pickle
import numpy as np

from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV


def train_models(X_train, y_train):

    models = {
        "XGBoost": {
            "model": XGBClassifier(
                random_state=42,
                eval_metric="logloss"
            ),
            "params": {
                "n_estimators": [100],
                "max_depth": [3, 5],
                "learning_rate": [0.05],
                "subsample": [0.8]
            }
        },

        "RandomForest": {
            "model": RandomForestClassifier(
                random_state=42
            ),
            "params": {
                "n_estimators": [100],
                "max_depth": [5],
                "min_samples_split": [5]
            }
        },

        "DecisionTree": {
            "model": DecisionTreeClassifier(
                random_state=42
            ),
            "params": {
                "max_depth": [3, 5],
                "min_samples_split": [2, 4]
            }
        }
    }

    os.makedirs("models/trained", exist_ok=True)

    for name, cfg in models.items():

        print(f"\nTraining {name}...")

        grid = GridSearchCV(
            cfg["model"],
            cfg["params"],
            cv=3,
            scoring="accuracy",
            n_jobs=-1
        )

        grid.fit(X_train, y_train)

        best_model = grid.best_estimator_

        print("Best parameters:", grid.best_params_)

        model_path = f"models/trained/{name}_model.pkl"

        with open(model_path, "wb") as f:
            pickle.dump(best_model, f)

    print("\nAll models trained successfully!")


def main():

    data = np.load("processed/train_test.npz")

    X_train = data["X_train"]
    y_train = data["y_train"]

    train_models(X_train, y_train)


if __name__ == "__main__":
    main()
