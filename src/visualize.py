import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

def plot_confusion_matrix(y_test, preds):

    cm = confusion_matrix(y_test, preds)

    plt.figure(figsize=(6,4))
    sns.heatmap(cm, annot=True, fmt="d")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.savefig("images/confusion_matrix.png")
    plt.show()

def plot_failure_distribution(df):

    import matplotlib.pyplot as plt
    import seaborn as sns

    plt.figure(figsize=(6,4))

    sns.countplot(x="Machine failure", data=df)

    plt.title("Failure Distribution")
    plt.xlabel("Machine Failure")
    plt.ylabel("Count")

    plt.savefig("images/failure_distribution.png")

    plt.show()

def plot_correlation_heatmap(df):

    import matplotlib.pyplot as plt
    import seaborn as sns

    plt.figure(figsize=(10,8))

    corr = df.corr(numeric_only=True)

    sns.heatmap(corr, cmap="coolwarm")

    plt.title("Sensor Correlation Heatmap")

    plt.savefig("images/correlation_heatmap.png")

    plt.show()

def plot_feature_importance(model, feature_names):

    import matplotlib.pyplot as plt
    import pandas as pd

    importance = model.feature_importances_

    feature_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance
    })

    feature_df = feature_df.sort_values(by="Importance", ascending=False)

    plt.figure(figsize=(8,5))

    plt.barh(feature_df["Feature"], feature_df["Importance"])

    plt.title("Feature Importance")

    plt.gca().invert_yaxis()

    plt.savefig("images/feature_importance.png")

    plt.show()

def plot_sensor_trends(df):

    import matplotlib.pyplot as plt

    sensors = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]"
    ]

    df[sensors].plot(subplots=True, figsize=(10,8))

    plt.suptitle("Sensor Trends")

    plt.savefig("images/sensor_trends.png")

    plt.show()