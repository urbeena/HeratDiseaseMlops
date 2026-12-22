
import pandas as pd
import numpy as np
import os
import pickle

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectFromModel


def preprocessing_split(path):

    df = pd.read_csv(path)

    print("Original shape:", df.shape)

    # 1. Handle missing values
    missing_values = df.isnull().sum().sum()

    if missing_values > 0:
        df.dropna(inplace=True)
        print("Missing values removed:", missing_values)

    # 2. Remove duplicates
    duplicate_count = df.duplicated().sum()

    if duplicate_count > 0:
        df.drop_duplicates(inplace=True)
        print("Duplicates removed:", duplicate_count)

    # 3. Separate categorical and numerical columns
    categorical_cols = df.select_dtypes(
        include="object"
    ).columns.tolist()

    numeric_cols = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    numeric_cols.remove("HeartDisease")

    # 4. Encode categorical columns
    encoders = {}

    for col in categorical_cols:
        encoder = LabelEncoder()
        df[col] = encoder.fit_transform(df[col])
        encoders[col] = encoder

    # 5. Separate features and target
    X = df.drop("HeartDisease", axis=1)
    Y = df["HeartDisease"]

    # 6. Scale numerical features
    scaler = StandardScaler()

    X_scaled = X.copy()

    X_scaled[numeric_cols] = scaler.fit_transform(
        X[numeric_cols]
    )

    # 7. Feature selection
    rf = RandomForestClassifier(random_state=42)
    rf.fit(X_scaled, Y)

    selector = SelectFromModel(
        rf,
        threshold="median",
        prefit=True
    )

    X_selected = selector.transform(X_scaled)

    selected_features = (
        X_scaled.columns[selector.get_support()].tolist()
    )

    print("Selected features:", selected_features)

    # 8. Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_selected,
        Y,
        test_size=0.2,
        stratify=Y,
        random_state=42
    )

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        selected_features,
        scaler,
        encoders,
        selector
    )


def main():

    data_path = "data/heart.csv"

    os.makedirs("processed", exist_ok=True)
    os.makedirs("models/preprocessing", exist_ok=True)

    (
        X_train,
        X_test,
        y_train,
        y_test,
        selected_features,
        scaler,
        encoders,
        selector
    ) = preprocessing_split(data_path)

    # Save processed datasets
    np.savez_compressed(
        "processed/train_test.npz",
        X_train=X_train,
        X_test=X_test,
        y_train=np.asarray(y_train),
        y_test=np.asarray(y_test)
    )

    # Save preprocessing objects
    with open(
        "models/preprocessing/scaler.pkl", "wb"
    ) as f:
        pickle.dump(scaler, f)

    with open(
        "models/preprocessing/encoders.pkl", "wb"
    ) as f:
        pickle.dump(encoders, f)

    with open(
        "models/preprocessing/selector.pkl", "wb"
    ) as f:
        pickle.dump(selector, f)

    with open( "models/preprocessing/selected_features.txt", "w" ) as f:
        for feature in selected_features:
            f.write(f"{feature}\n")

    print("\nPreprocessing completed successfully!")


if __name__ == "__main__":
    main()
