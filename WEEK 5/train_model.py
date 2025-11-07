import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score, precision_score, roc_auc_score

# Import the preprocessing function to get the data
from data_preprocessing import load_and_preprocess_data

MODEL_FILENAME = 'readmission_risk_model.joblib'
SCALER_FILENAME = 'feature_scaler.joblib'
FEATURE_NAMES_FILENAME = 'feature_names.joblib'

def train_and_save_model():
    """Trains the Regularized Logistic Regression model and saves its artifacts."""
    
    # 1. Load Preprocessed Data
    X_train, X_test, y_train, y_test, scaler, feature_names = load_and_preprocess_data()

    # 2. Initialize and Train Model (L2 Regularization via penalty='l2')
    REGULARIZATION_C = 0.5  # Inverse of regularization strength (lambda). Tuned for optimization.
    
    model = LogisticRegression(
        penalty='l2',
        C=REGULARIZATION_C,
        solver='liblinear', # Good solver for small datasets with L2 penalty
        random_state=42
    )
    
    model.fit(X_train, y_train)
    print("Model Training Complete.")

    # 3. Evaluation on Test Set (Important for validation)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print("\n--- Final Model Evaluation ---")
    print(f"Recall (Sensitivity): {recall_score(y_test, y_pred, zero_division=0):.3f}")
    print(f"Precision: {precision_score(y_test, y_pred, zero_division=0):.3f}")
    print(f"AUC-ROC: {roc_auc_score(y_test, y_proba):.3f}")

    # 4. Save Model Artifacts for Deployment (using joblib for efficiency)
    joblib.dump(model, MODEL_FILENAME)
    joblib.dump(scaler, SCALER_FILENAME)
    joblib.dump(feature_names, FEATURE_NAMES_FILENAME)
    
    print(f"\nModel, Scaler, and Feature Names saved as {MODEL_FILENAME}, {SCALER_FILENAME}, {FEATURE_NAMES_FILENAME}")

if __name__ == '__main__':
    train_and_save_model()