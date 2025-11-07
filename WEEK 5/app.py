import joblib
import pandas as pd
from flask import Flask, request, jsonify

# --- Load Model Artifacts ---
# These are loaded ONCE when the API starts up
try:
    model = joblib.load('readmission_risk_model.joblib')
    scaler = joblib.load('feature_scaler.joblib')
    FEATURE_NAMES = joblib.load('feature_names.joblib')
except FileNotFoundError:
    print("CRITICAL: Model files not found. Run train_model.py first!")
    exit()

app = Flask(__name__)

def preprocess_and_predict(patient_data: dict) -> float:
    """Preprocesses a single patient's data and returns the risk score."""
    
    # 1. Convert new patient data into a DataFrame
    new_df = pd.DataFrame([patient_data])

    # 2. Apply the same encoding steps (must match training data)
    new_df = pd.get_dummies(new_df, columns=['insurance_type'], drop_first=True)
    
    # 3. Ensure all features from training data exist (fill new/missing dummies with 0)
    for feature in FEATURE_NAMES:
        if feature not in new_df.columns:
            new_df[feature] = 0
            
    # 4. Select and order features exactly as the model was trained
    X_new = new_df[FEATURE_NAMES] 

    # 5. Apply the saved Scaler to numerical features
    numerical_features = ['age', 'length_of_stay', 'comorbidity_index', 'new_meds_count']
    X_new[numerical_features] = scaler.transform(X_new[numerical_features])
    
    # 6. Predict Probability and return
    risk_score = model.predict_proba(X_new)[:, 1][0] 
    return float(risk_score)

# --- API Endpoint ---
@app.route('/predict_readmission', methods=['POST'])
def predict():
    """Receives patient data and returns the readmission risk score."""
    
    # In a real environment, this request MUST be secured (HTTPS/TLS) and validated
    try:
        data = request.get_json(force=True)
        # Example data structure expected: {"age": 85, "length_of_stay": 7, ...}
        
        risk_score = preprocess_and_predict(data)
        
        # Log the prediction for auditing (HIPAA/compliance requirement)
        print(f"Prediction logged: Patient Risk Score {risk_score:.2f}")

        return jsonify({
            'patient_id': data.get('patient_id', 'N/A'), # Example placeholder
            'readmission_risk_score': round(risk_score, 4),
            'recommendation': 'Prioritize Intervention' if risk_score > 0.5 else 'Standard Discharge'
        })
    
    except Exception as e:
        return jsonify({'error': str(e), 'message': 'Invalid data format or server error.'}), 400

if __name__ == '__main__':
    # Run the API server. In production, a secure server (Gunicorn/uWSGI) is used.
    app.run(debug=False, host='0.0.0.0', port=5000)