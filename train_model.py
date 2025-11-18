# train_model.py
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import joblib

def main():
    data = load_iris()
    X = data['data']
    y = data['target']
    feature_names = data['feature_names']
    target_names = data['target_names']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipe = make_pipeline(
        StandardScaler(),
        RandomForestClassifier(n_estimators=100, random_state=42)
    )

    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Test accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred, target_names=target_names))

    joblib.dump({
        'pipeline': pipe,
        'feature_names': feature_names,
        'target_names': target_names.tolist()
    }, "model.joblib")

    print("Saved model to model.joblib")

if __name__ == '__main__':
    main()
