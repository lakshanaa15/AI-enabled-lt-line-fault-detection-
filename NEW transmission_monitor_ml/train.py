import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib

# --- CONFIGURATION ---
DATA_FILE = "raw_training_data.csv"
TIME_STEPS = 5  # Must match the TIME_STEPS in your main Arduino script

def create_sliding_windows(data, labels, time_steps):
    """
    Converts a continuous 2D array of data into sliding windows.
    Example: With time_steps=5 and 4 features, each X row becomes 20 features long.
    """
    X = []
    y =[]
    
    # Slide a window of size 'time_steps' over the data
    for i in range(len(data) - time_steps + 1):
        window = data[i : i + time_steps]
        # Flatten the window from (5, 4) to (20,)
        X.append(window.flatten())
        
        # The label for this window is the label of the MOST RECENT reading in the window
        target_label = labels[i + time_steps - 1]
        y.append(target_label)
        
    return np.array(X), np.array(y)

def main():
    print("Loading data...")
    df = pd.read_csv(DATA_FILE)
    
    # Extract features and labels
    features = df[['Voltage(V)', 'Current(A)', 'Temperature(C)', 'Humidity(%)']].values
    labels = df['Anomaly_Status'].values
    
    print("Creating sliding windows for scikit-learn...")
    X, y = create_sliding_windows(features, labels, TIME_STEPS)
    print(f"Data shape after sliding windows: X={X.shape}, y={y.shape}")
    
    # Split into training and testing sets (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scale the data (Highly recommended for machine learning)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("Training Random Forest Classifier...")
    # Random Forest is excellent for this kind of multi-class tabular data
    model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    model.fit(X_train_scaled, y_train)
    
    print("Evaluating Model...")
    y_pred = model.predict(X_test_scaled)
    print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Normal", "V_Abnorm", "I_Abnorm", "T_Abnorm", "H_Abnorm"]))
    
    # Save the Model and the Scaler
    joblib.dump(model, 'my_sklearn_model.pkl')
    joblib.dump(scaler, 'my_sklearn_scaler.pkl')
    print("✅ Model saved to 'my_sklearn_model.pkl'")
    print("✅ Scaler saved to 'my_sklearn_scaler.pkl'")

if __name__ == "__main__":
    main()