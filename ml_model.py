# ml_model.py -- end-to-end training & evaluation
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib

def main():
    # Load dataset
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Models
    lr = LogisticRegression(max_iter=1000, random_state=42)
    rf = RandomForestClassifier(n_estimators=200, random_state=42)

    # Train
    lr.fit(X_train_scaled, y_train)
    rf.fit(X_train, y_train)

    # Evaluate
    print("\n=== Evaluation on test set ===")
    for name, model, X_eval in [
        ("Logistic Regression", lr, X_test_scaled),
        ("Random Forest", rf, X_test)
    ]:
        preds = model.predict(X_eval)
        print(f"\n{name}:")
        print("Accuracy:", accuracy_score(y_test, preds))
        print(classification_report(y_test, preds, digits=4))
        print("Confusion Matrix:\n", confusion_matrix(y_test, preds))

    # Cross-validation
    print("\n=== 5-fold CV on full data ===")
    scores_lr = cross_val_score(lr, scaler.transform(X), y, cv=5, scoring='accuracy')
    scores_rf = cross_val_score(rf, X, y, cv=5, scoring='accuracy')
    print(f"LR CV accuracy: {scores_lr.mean():.4f} (+/- {scores_lr.std():.4f})")
    print(f"RF CV accuracy: {scores_rf.mean():.4f} (+/- {scores_rf.std():.4f})")

    # Save models
    joblib.dump(lr, "logistic_model.joblib")
    joblib.dump(rf, "rf_model.joblib")
    joblib.dump(scaler, "scaler.joblib")
    print("\nSaved models: logistic_model.joblib, rf_model.joblib, scaler.joblib")

if __name__ == "__main__":
    main()
