import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score
)
import pickle
import numpy as np

# ===========================
# 1. Load dataset
# ===========================
df = pd.read_csv('phishing_urls_dataset.csv')

# ===========================
# 2. Prepare features & labels
# ===========================
X = df.drop('label', axis=1)
y = df['label']

# ===========================
# 3. Train-test split
# ===========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ===========================
# 4. Train Random Forest model
# ===========================
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# ===========================
# 5. Make predictions
# ===========================
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)
y_test_proba = model.predict_proba(X_test)[:, 1]  # For ROC curve

# ===========================
# 6. Accuracy
# ===========================
train_acc = accuracy_score(y_train, y_train_pred)
test_acc = accuracy_score(y_test, y_test_pred)

# ===========================
# 7. Precision & Recall
# ===========================
precision = precision_score(y_test, y_test_pred)
recall = recall_score(y_test, y_test_pred)

# ===========================
# 8. Confusion Matrix
# ===========================
cm = confusion_matrix(y_test, y_test_pred)
TN, FP, FN, TP = cm.ravel()
false_positive_rate = FP / (FP + TN)

# ===========================
# 9. Print metrics
# ===========================
print("==== MODEL EVALUATION ====")
print(f"Training Accuracy   : {train_acc * 100:.2f}%")
print(f"Testing Accuracy    : {test_acc * 100:.2f}%")
print(f"Precision           : {precision * 100:.2f}%")
print(f"Recall              : {recall * 100:.2f}%")
print(f"False Positive Rate : {false_positive_rate * 100:.2f}%")

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(y_test, y_test_pred))

# ===========================
# 10. Confusion Matrix Heatmap
# ===========================
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Legit', 'Phish'], yticklabels=['Legit', 'Phish'])
plt.title('Confusion Matrix Heatmap')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('confusion_matrix.png')  # Saves for report
plt.close()

# ===========================
# 11. ROC Curve & AUC
# ===========================
fpr, tpr, thresholds = roc_curve(y_test, y_test_proba)
roc_auc = roc_auc_score(y_test, y_test_proba)

plt.figure(figsize=(6,5))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC)')
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig('roc_curve.png')
plt.close()

print(f"ROC-AUC Score: {roc_auc:.2f}")

# ===========================
# 12. Feature Importance
# ===========================
importances = model.feature_importances_
feature_names = X.columns
feat_imp_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
feat_imp_df.sort_values(by='Importance', ascending=False, inplace=True)

plt.figure(figsize=(10,6))
sns.barplot(x='Importance', y='Feature', data=feat_imp_df.head(15), palette='viridis')
plt.title('Top 15 Feature Importances')
plt.tight_layout()
plt.savefig('feature_importance.png')
plt.close()

# ===========================
# 13. Save model
# ===========================
with open('phishing_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("\nModel saved as phishing_model.pkl")
print("Evaluation plots saved: confusion_matrix.png, roc_curve.png, feature_importance.png")
