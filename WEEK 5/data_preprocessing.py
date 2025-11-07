import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def load_and_preprocess_data():
    """
    Loads simulated patient data, engineers necessary features,
    applies scaling, and splits the data.
    """
    # 1. Simulate Loading Raw Data (from EHRs, demographics, etc.)
    data = {
        'age': [75, 55, 82, 60, 45, 68, 90, 50, 78, 62],
        'length_of_stay': [5, 2, 9, 3, 1, 7, 10, 2, 4, 6],
        'comorbidity_index': [4, 1, 6, 2, 0, 5, 8, 1, 3, 4], # Engineered feature example
        'new_meds_count': [8, 3, 10, 4, 1, 9, 12, 2, 6, 7],
        'insurance_type': ['Medicare', 'Commercial', 'Medicare', 'Medicaid', 'Commercial', 'Medicare', 'Medicaid', 'Commercial', 'Medicare', 'Medicaid'],
        'readmitted_30d': [1, 0, 1, 0, 0, 1, 1, 0, 1, 0] # Target (1=Readmitted)
    }
    df = pd.DataFrame(data)

    # 2. Encoding: One-Hot Encoding for categorical features
    df = pd.get_dummies(df, columns=['insurance_type'], drop_first=True)

    # Define features (X) and target (y)
    X = df.drop('readmitted_30d', axis=1)
    y = df['readmitted_30d']
    
    # Identify features needing scaling
    numerical_features = ['age', 'length_of_stay', 'comorbidity_index', 'new_meds_count']
    scaler = StandardScaler()
    
    # 3. Scaling: Fit the scaler on the whole dataset (or just the training set if using a pipeline)
    X[numerical_features] = scaler.fit_transform(X[numerical_features])

    # 4. Splitting Data (using random split for this conceptual example)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    # Return the split data, the fitted scaler, and the final feature names
    return X_train, X_test, y_train, y_test, scaler, X_train.columns.tolist()

if __name__ == '__main__':
    # This block runs only when you execute this file directly
    X_train, X_test, y_train, y_test, _, _ = load_and_preprocess_data()
    print("Data Preprocessing complete. Training set shape:", X_train.shape)