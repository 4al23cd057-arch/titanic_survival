from os import path
import pandas as pd
# pyrefly: ignore [missing-import]
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, mutual_info_regression
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import os

try:
    # pyrefly: ignore [missing-import]
    from category_encoders import TargetEncoder
except ImportError:
    TargetEncoder = None
    print("Warning: category_encoders not installed. Target Encoding will not work.")

def main():

    print("Loading Dataset:")

    # Look for train.csv in the same directory as the script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(script_dir, "train.csv")

    if not os.path.exists(file_path):
        print(f"Error: Cannot find '{file_path}'")
        return

    df = pd.read_csv(file_path)

    print(f"Dataset Loaded Successfully. Rows: {df.shape[0]}, Features: {df.shape[1]}\n")
    print(f"Columns found: {list(df.columns)}\n")

    # ─── Handling Missing Data ───────────────────────────────────────────────
    print("HANDLING MISSING DATA")
    print("Artificially Deleting some 'Age' data to demonstrate creating missing data.")

    df["Age"] = pd.to_numeric(df["Age"], errors="coerce")
    df.loc[0:3, "Age"] = np.nan

    imputer = SimpleImputer(strategy="median")
    df["Age"] = imputer.fit_transform(df[["Age"]]).ravel()

    print(f"Imputation complete. 'Age' now has {df['Age'].isnull().sum()} null values.\n")

    # ─── Log Transformation ──────────────────────────────────────────────────
    print("Evaluating the skewness of the Salary distribution...")

    df["Salary"] = pd.to_numeric(df["Salary"], errors="coerce")
    df["LogSalary"] = np.log1p(df["Salary"])

    print(f"Log Transformation applied. New skewness: {df['LogSalary'].skew():.2f} (Closer to 0 is better).\n")

    # ─── Feature Selection ───────────────────────────────────────────────────
    print("FEATURE SELECTION")

    feature_to_test = ['Age', 'Experience', 'Salary']
    x_features = df[feature_to_test].apply(pd.to_numeric, errors='coerce').fillna(0)
    y_target = df['Salary']

    selector = SelectKBest(score_func=mutual_info_regression, k=2)
    selector.fit(x_features, y_target)

    winning_features = selector.get_support()
    best_features = x_features.columns[winning_features].tolist()
    print(f"Best 2 features selected: {best_features}\n")

    # ─── Splitting Data ──────────────────────────────────────────────────────
    print("SPLITTING DATA")

    x = df[best_features]
    y = df["Salary"]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42
    )

    print(f"Training Data Size: {x_train.shape}")
    print(f"Testing Data Size:  {x_test.shape}\n")

    # ─── Linear Regression Model ─────────────────────────────────────────────
    print("LINEAR REGRESSION MODEL")

    model = LinearRegression()
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)

    mse = mean_squared_error(y_test, y_pred)
    r2  = r2_score(y_test, y_pred)

    print(f"Predictions:        {y_pred.round(0).tolist()}")
    print(f"Actual Values:      {y_test.tolist()}")
    print(f"Mean Squared Error: {mse:.2f}")
    print(f"R² Score:           {r2:.4f}  (1.0 = perfect, 0 = no better than mean)\n")

    # ─── Comparing Predictions vs Actual ─────────────────────────────────────
    print("COMPARING PREDICTIONS VS ACTUAL")

    actual_data    = y_test.values          # all actual salary values from test set
    predicted_wins = y_pred                 # all predicted salary values

    for i in range(len(actual_data)):
        predicted  = round(predicted_wins[i])   # round() is a function, use ()
        actual     = actual_data[i]
        difference = abs(actual - predicted)

        print(f"  Model Guessed: {predicted:>10,.0f}")
        print(f"  Actual Answer: {actual:>10,.0f}")
        print(f"  Difference:    {difference:>10,.0f}\n")

if __name__ == "__main__":
    main()
