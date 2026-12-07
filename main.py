import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


# Step 1: Load and preprocess the dataset
def load_and_preprocess(file_path):
    """

    Load dataset and prepare features and target.
    TODO:
    - Read CSV file
    - Separate features (X) and target (y)
    - Identify numerical and categorical columns
    - Create preprocessing pipelines
    - Return X, y, and preprocessor
    """
    df = pd.read_csv(file_path)
    X = df.drop(columns=["Revenue"])
    y = df["Revenue"]
    numerical_cols = X.select_dtypes(include=[np.number]).columns
    categorical_cols = X.select_dtypes(include=[object]).columns
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ]
    )
    return X, y, preprocessor


# Step 2: Train the Linear Regression model
def train_model(X_train, y_train, preprocessor):
    """
    Train Linear Regression using a pipeline.
    TODO:
    - Create pipeline with preprocessor + LinearRegression
    - Fit model on training data
    - Return trained model
    """

    # TODO: model = Pipeline([...])
    # TODO: model.fit(X_train, y_train)
    model = Pipeline(
        steps=[("preprocessor", preprocessor), ("regressor", LinearRegression())]
    )
    model.fit(X_train, y_train)
    return model


# Step 3: Evaluate model performance
def evaluate_model(model, X_test, y_test):
    """
    Evaluate the trained model.
    TODO:
    - Generate predictions
    - Calculate MAE, RMSE, R²
    - Print evaluation metrics
    """

    # TODO: y_pred = model.predict(X_test)
    # TODO: compute evaluation metrics
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    print(f"Testing MAE: {mae:.2f}")
    print(f"Testing MSE: {mse:.4f}")
    print(f"Testing RMSE: {rmse:.4f}")
    print(f"Testing R^2: {r2:.2f}")


# Step 4: Predict revenue for new input
def predict_revenue(model, user_input):
    """
    Predict revenue for a single user input.
    TODO:
    - Convert input dictionary to DataFrame
    - Predict revenue
    - Display result
    """
    # TODO: input_df = pd.DataFrame([user_input])
    # TODO: model.predict(input_df)
    input_df = pd.DataFrame([user_input])
    prediction = model.predict(input_df)
    print(f"Predicted Revenue: {prediction[0]:.2f}")


# Step 5: Main program
def main():
    """
    Main execution flow.
    TODO:
    - Load and preprocess data
    - Split into train and test sets
    - Train model
    - Evaluate model
    - Accept user input in loop and predict revenue
    """
    X, y, preprocessor = load_and_preprocess("788438_data.csv")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = train_model(X_train, y_train, preprocessor)
    evaluate_model(model, X_test, y_test)
    user_input = {
        "Marketing_Spend": 5000,
        "Number_of_Employees": 50,
        "R&D_Spend": 20000,
        "Administration_Costs": 10000,
        "Region": "North America",
    }
    predict_revenue(model, user_input)


if __name__ == "__main__":
    main()
