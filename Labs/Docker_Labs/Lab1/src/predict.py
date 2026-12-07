import joblib

from main import MODEL_DIR, load_split

MODEL_PATH = MODEL_DIR / "dry_bean_model.pkl"

if __name__ == '__main__':
    if not MODEL_PATH.exists():
        raise SystemExit(f"No model at {MODEL_PATH}. Run main.py first with the model folder mounted.")

    model = joblib.load(MODEL_PATH)

    # one bean of each type from the test set, so none of them were used for training
    _, X_test, _, y_test = load_split()
    sample = y_test.groupby(y_test).head(1).index
    predictions = model.predict(X_test.loc[sample])

    for actual, predicted in zip(y_test.loc[sample], predictions):
        print(f"actual: {actual:<9} predicted: {predicted}")
