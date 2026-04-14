from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def preprocess(df):

    # remove identifiers + leakage columns
    df = df.drop(["UDI", "Product ID", "Type", "TWF", "HDF", "PWF", "OSF", "RNF"], axis=1)

    X = df.drop("Machine failure", axis=1)
    y = df["Machine failure"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    return X_train, X_test, y_train, y_test