"""Simple beginner-friendly script demonstrating Decision Tree and Random
Forest classification with multiple outputs for learners.

Outputs produced:
- One-line summary of accuracies
- `outputs/simple_dt_rf/metrics.json` with detailed metrics
- First 5 predicted probabilities from the Random Forest printed
- Top 5 feature importances printed
- Saved PNGs for confusion matrix and feature importances

Run with: python scripts/simple_dt_rf.py
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def main():
    out_dir = os.path.join(os.path.dirname(__file__), '..', 'outputs', 'simple_dt_rf')
    os.makedirs(out_dir, exist_ok=True)

    # Load dataset
    data = load_breast_cancer()
    X = data.data
    y = data.target

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Decision Tree
    dt = DecisionTreeClassifier(random_state=42)
    dt.fit(X_train, y_train)
    y_pred_dt = dt.predict(X_test)
    acc_dt = accuracy_score(y_test, y_pred_dt)
    report_dt = classification_report(y_test, y_pred_dt, target_names=data.target_names, output_dict=True)

    # Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    acc_rf = accuracy_score(y_test, y_pred_rf)
    report_rf = classification_report(y_test, y_pred_rf, target_names=data.target_names, output_dict=True)
    proba_rf = rf.predict_proba(X_test)

    # One-line summary
    print(f"Summary: DecisionTree acc={acc_dt:.3f}, RandomForest acc={acc_rf:.3f}")

    # Save metrics to JSON
    metrics = {
        'decision_tree': {'accuracy': acc_dt, 'classification_report': report_dt},
        'random_forest': {'accuracy': acc_rf, 'classification_report': report_rf}
    }
    metrics_path = os.path.join(out_dir, 'metrics.json')
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)

    # Print first 5 predicted probabilities (for Random Forest)
    proba_df = pd.DataFrame(proba_rf[:5], columns=[f'prob_{c}' for c in data.target_names])
    print('\nFirst 5 predicted probabilities (Random Forest):')
    print(proba_df)

    # Top 5 features by importance (Random Forest)
    importances = pd.Series(rf.feature_importances_, index=data.feature_names)
    top5 = importances.sort_values(ascending=False).head(5)
    print('\nTop 5 feature importances (Random Forest):')
    for name, val in top5.items():
        print(f" - {name}: {val:.4f}")

    # Save confusion matrix plot for Random Forest
    cm = confusion_matrix(y_test, y_pred_rf)
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=data.target_names, yticklabels=data.target_names)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Random Forest - Confusion Matrix')
    cm_path = os.path.join(out_dir, 'confusion_matrix_rf.png')
    plt.tight_layout()
    plt.savefig(cm_path)
    plt.close()

    # Save feature importances plot
    plt.figure(figsize=(6,4))
    top_importances = top5.sort_values()
    top_importances.plot(kind='barh')
    plt.title('Top 5 Feature Importances')
    plt.xlabel('Importance')
    fi_path = os.path.join(out_dir, 'feature_importances_top5.png')
    plt.tight_layout()
    plt.savefig(fi_path)
    plt.close()

    # Also save predicted probabilities for first 100 samples
    proba_save_path = os.path.join(out_dir, 'predicted_probabilities.csv')
    pd.DataFrame(proba_rf[:100], columns=[f'prob_{c}' for c in data.target_names]).to_csv(proba_save_path, index=False)

    print(f"\nSaved outputs to {out_dir}:")
    print(' -', metrics_path)
    print(' -', cm_path)
    print(' -', fi_path)
    print(' -', proba_save_path)


if __name__ == '__main__':
    main()
