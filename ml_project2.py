from os import path
import os
import pandas as pd
# pyrefly: ignore [missing-import]
import numpy

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def main():

    print("LOADING DATASET")

    script_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(script_dir, "titanic.csv")

    if not os.path.exists(file_path):
        print(f"ERROR: File not found -> {file_path}")
        return

    df = pd.read_csv(file_path)

    print(f"Dataset Loaded: {df.shape}")
    print(df.head(), "\n")


    # HANDLING MISSING VALUES
    
    print("HANDLING MISSING VALUES")

    # Age (numeric) → fill with median
    age_imputer = SimpleImputer(strategy="median")
    df["Age"] = age_imputer.fit_transform(df[["Age"]])

    # Embarked (categorical) → fill with mode
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

    # Fare (just in case missing)
    df["Fare"] = df["Fare"].fillna(df["Fare"].median())

    print("Missing values handled\n")


    # ENCODING CATEGORICAL DATA

    print("ENCODING CATEGORICAL VARIABLES")

    le = LabelEncoder()

    df["Sex"] = le.fit_transform(df["Sex"])         # male=1, female=0 (or reverse)
    df["Embarked"] = le.fit_transform(df["Embarked"])

    
    # FEATURE SELECTION
    
    print("SELECTING FEATURES")

    features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]

    X = df[features]
    y = df["Survived"]

    print("Features:", features)

    
    # TRAIN TEST SPLIT
    
    print("\nSPLITTING DATA")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("Train shape:", X_train.shape)
    print("Test shape:", X_test.shape)

    
    # MODEL TRAINING
    print("\nTRAINING MODEL (Logistic Regression)")

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    
    # PREDICTIONS

    print("\nMAKING PREDICTIONS")

    y_pred = model.predict(X_test)

    # EVALUATION
    print("\nEVALUATION")

    acc = accuracy_score(y_test, y_pred)

    print("Accuracy:", acc)
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))


if __name__ == "__main__":
    main()
