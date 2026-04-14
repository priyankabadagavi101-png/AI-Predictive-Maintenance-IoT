import os
from sklearn.ensemble import RandomForestClassifier
import joblib

def train_model(X_train, y_train):

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    os.makedirs("models", exist_ok=True)

    joblib.dump(model, "models/predictive_model.pkl")

    print("Model trained and saved")

    return model