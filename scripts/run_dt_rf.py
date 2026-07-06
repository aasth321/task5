import os
os.environ['PATH'] += os.pathsep + r'C:\Program Files\Graphviz\bin'

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree, export_graphviz
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, mean_squared_error, r2_score
from sklearn.datasets import load_breast_cancer, fetch_california_housing
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import joblib

RANDOM_STATE = 42
sns.set(style='whitegrid')

out_dir = os.path.join(os.path.dirname(__file__), '..', 'notebooks')
os.makedirs(out_dir, exist_ok=True)

# Load data
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name='target')

reg = fetch_california_housing()
X_reg = pd.DataFrame(reg.data, columns=reg.feature_names)
y_reg = pd.Series(reg.target, name='target')

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

# Train Decision Tree
dt = DecisionTreeClassifier(random_state=RANDOM_STATE)
dt.fit(X_train, y_train)
y_pred = dt.predict(X_test)

print('Decision Tree test accuracy:', accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=data.target_names))

# Confusion matrix plot
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=data.target_names, yticklabels=data.target_names)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Decision Tree - Confusion Matrix')
plt.tight_layout()
cm_path = os.path.join(out_dir, 'confusion_matrix.png')
plt.savefig(cm_path)
plt.close()

# Tree plot (matplotlib)
plt.figure(figsize=(20,10))
plot_tree(dt, feature_names=data.feature_names, class_names=data.target_names, filled=True, max_depth=3)
plt.title('Decision Tree (first 3 levels)')
plt.tight_layout()
tree_plot_path = os.path.join(out_dir, 'tree_plot.png')
plt.savefig(tree_plot_path)
plt.close()

# Export DOT
dot_data = export_graphviz(dt, out_file=None, feature_names=data.feature_names, class_names=data.target_names, filled=True, rounded=True)
dot_path = os.path.join(out_dir, 'decision_tree.dot')
with open(dot_path, 'w', encoding='utf-8') as f:
    f.write(dot_data)

# Random Forest
rf = RandomForestClassifier(n_estimators=200, oob_score=True, random_state=RANDOM_STATE, n_jobs=-1)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
print('Random Forest test accuracy:', accuracy_score(y_test, y_pred_rf))
print('Random Forest OOB score:', getattr(rf, 'oob_score_', None))

# Feature importances
importances = pd.Series(rf.feature_importances_, index=data.feature_names).sort_values(ascending=False)
plt.figure(figsize=(8,6))
sns.barplot(x=importances.values[:10], y=importances.index[:10])
plt.title('Top 10 Feature Importances (Random Forest)')
plt.xlabel('Importance')
plt.tight_layout()
fi_path = os.path.join(out_dir, 'feature_importances.png')
plt.savefig(fi_path)
plt.close()

# Cross-validation
from sklearn.model_selection import cross_val_score
scores_dt = cross_val_score(DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE), X, y, cv=5, scoring='accuracy')
scores_rf = cross_val_score(RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1), X, y, cv=5, scoring='accuracy')
print('Decision Tree CV mean/std:', scores_dt.mean(), scores_dt.std())
print('Random Forest CV mean/std:', scores_rf.mean(), scores_rf.std())

# Regressor example
Xr_train, Xr_test, yr_train, yr_test = train_test_split(X_reg, y_reg, test_size=0.2, random_state=RANDOM_STATE)
dtr = DecisionTreeRegressor(random_state=RANDOM_STATE, max_depth=10)
dtr.fit(Xr_train, yr_train)
yr_pred = dtr.predict(Xr_test)
print('Regressor RMSE:', np.sqrt(mean_squared_error(yr_test, yr_pred)))
print('Regressor R2:', r2_score(yr_test, yr_pred))

# Save models
joblib.dump(dt, os.path.join(out_dir, 'decision_tree_default.joblib'))
joblib.dump(rf, os.path.join(out_dir, 'random_forest.joblib'))

print('Saved outputs:')
print(' -', cm_path)
print(' -', tree_plot_path)
print(' -', dot_path)
print(' -', fi_path)
print(' - models in', out_dir)
