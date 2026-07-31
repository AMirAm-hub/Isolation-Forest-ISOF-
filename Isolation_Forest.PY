import pandas as pd
from sklearn.ensemble import IsolationForest
import seaborn as sns
import matplotlib.pyplot as plt

# Read Dataset
ds = pd.read_csv("winequality-red.csv", sep=";").dropna()
ds = ds.drop(columns=["quality"])


def iso(ds):

    model = IsolationForest(
        n_estimators=100,
        max_samples=512,
        contamination="auto",
        random_state=42
    )

    model.fit(ds)

    result = ds.copy()
    result["Outlier"] = model.predict(ds)

    return result


def show_iso():

    result = iso(ds)

    normal = result[result["Outlier"] == 1]
    outlier = result[result["Outlier"] == -1]

    plt.figure(figsize=(10, 7))

    # Normal Points
    sns.scatterplot(
        data=normal,
        x="alcohol",
        y="density",
        color="royalblue",
        alpha=0.6,
        s=60,
        label="Normal"
    )

    # Outlier Points
    sns.scatterplot(
        data=outlier,
        x="alcohol",
        y="density",
        color="red",
        marker="X",
        s=120,
        label="Outlier"
    )

    plt.title(
        f"Isolation Forest - Wine Quality\n"
        f"Normal: {len(normal)} | Outliers: {len(outlier)}",
        fontsize=14
    )

    plt.xlabel("Alcohol")
    plt.ylabel("Density")

    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()

    plt.tight_layout()
    plt.show()


show_iso()