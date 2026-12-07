from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).parent / "data" / "dry_bean.csv"
# the model folder is mounted from the host in docker run, so the model is still there after the container stops
MODEL_DIR = Path(__file__).parent / "model"


def load_split():
    data = pd.read_csv(DATA_PATH)
    X = data.drop(columns=["Class"])
    y = data["Class"]
    # stratify keeps the same mix of bean types in both sets, since some types have a lot fewer beans
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


if __name__ == '__main__':
    X_train, X_test, y_train, y_test = load_split()

    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print(f"Test accuracy: {accuracy_score(y_test, y_pred):.3f}")
    print(classification_report(y_test, y_pred))

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / "dry_bean_model.pkl")

    print("The model training was successful")
