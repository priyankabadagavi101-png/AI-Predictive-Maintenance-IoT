import joblib

def predict(X_test):

    model = joblib.load("models/predictive_model.pkl")

    predictions = model.predict(X_test)

    return predictions