# ==========================================================
# Breast Cancer Prediction using Decision Tree, PCA & t-SNE
# ==========================================================

# -----------------------------
# Import Libraries
# -----------------------------

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import StandardScaler

from sklearn.decomposition import PCA

from sklearn.manifold import TSNE

from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import plot_tree

from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.metrics import roc_curve
from sklearn.metrics import auc


# -----------------------------
# Load Dataset
# -----------------------------

cancer = load_breast_cancer()

X = cancer.data
y = cancer.target

df = pd.DataFrame(X, columns=cancer.feature_names)
df["Target"] = y

print("="*60)
print("First Five Rows")
print("="*60)
print(df.head())


print("\nDataset Shape")
print(df.shape)

print("\nColumn Names")
print(df.columns)

print("\nTarget Classes")
print(cancer.target_names)


# -----------------------------
# Check Missing Values
# -----------------------------

print("\nMissing Values")
print(df.isnull().sum())


# -----------------------------
# Dataset Information
# -----------------------------

print("\nDataset Information")
print(df.info())


# -----------------------------
# Statistical Summary
# -----------------------------

print("\nStatistical Summary")
print(df.describe())


# -----------------------------
# Feature Scaling
# -----------------------------

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("\nFeature Scaling Completed")


# ==========================================================
# PCA
# ==========================================================

print("\nApplying PCA...")

pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_scaled)

print("PCA Shape :", X_pca.shape)

print("Explained Variance Ratio")
print(pca.explained_variance_ratio_)


plt.figure(figsize=(8,6))

plt.scatter(
    X_pca[:,0],
    X_pca[:,1],
    c=y,
    cmap="viridis"
)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")

plt.title("PCA Visualization")

plt.colorbar()

plt.show()


# ==========================================================
# t-SNE
# ==========================================================

print("\nApplying t-SNE...")

tsne = TSNE(
    n_components=2,
    random_state=42,
    perplexity=30
)

X_tsne = tsne.fit_transform(X_scaled)

print("t-SNE Shape :", X_tsne.shape)


plt.figure(figsize=(8,6))

plt.scatter(
    X_tsne[:,0],
    X_tsne[:,1],
    c=y,
    cmap="plasma"
)

plt.title("t-SNE Visualization")

plt.colorbar()

plt.show()


# ==========================================================
# Train Test Split
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.20,
    random_state=42
)


print("\nTraining Samples :", len(X_train))
print("Testing Samples :", len(X_test))


# ==========================================================
# Decision Tree Model
# ==========================================================

model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=4,
    random_state=42
)

model.fit(X_train, y_train)

print("\nModel Training Completed")


# ==========================================================
# Prediction
# ==========================================================

y_pred = model.predict(X_test)


# ==========================================================
# Accuracy
# ==========================================================

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy")

print(round(accuracy*100,2), "%")


# ==========================================================
# Confusion Matrix
# ==========================================================

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix")

print(cm)


disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=cancer.target_names
)

disp.plot(cmap="Blues")

plt.title("Confusion Matrix")

plt.show()


# ==========================================================
# Classification Report
# ==========================================================

print("\nClassification Report")

print(classification_report(
    y_test,
    y_pred,
    target_names=cancer.target_names
))


# ==========================================================
# ROC Curve
# ==========================================================

y_prob = model.predict_proba(X_test)[:,1]

fpr, tpr, thresholds = roc_curve(
    y_test,
    y_prob
)

roc_auc = auc(fpr, tpr)

plt.figure(figsize=(7,6))

plt.plot(
    fpr,
    tpr,
    label="AUC = %.2f"%roc_auc
)

plt.plot([0,1],[0,1],"--")

plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.title("ROC Curve")

plt.legend()

plt.show()


# ==========================================================
# Feature Importance
# ==========================================================

importance = pd.DataFrame({

    "Feature":cancer.feature_names,

    "Importance":model.feature_importances_

})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 10 Important Features")

print(importance.head(10))


plt.figure(figsize=(10,6))

plt.barh(
    importance["Feature"][:10],
    importance["Importance"][:10]
)

plt.title("Top 10 Feature Importance")

plt.xlabel("Importance")

plt.gca().invert_yaxis()

plt.show()


# ==========================================================
# Decision Tree Visualization
# ==========================================================

plt.figure(figsize=(20,10))

plot_tree(

    model,

    filled=True,

    feature_names=cancer.feature_names,

    class_names=cancer.target_names,

    rounded=True,

    fontsize=8

)

plt.title("Decision Tree")

plt.show()


# ==========================================================
# Predict New Patient
# ==========================================================

print("\nPredicting First Patient")

sample = X[0].reshape(1,-1)

sample = scaler.transform(sample)

prediction = model.predict(sample)

if prediction[0] == 1:
    print("Prediction : Benign")
else:
    print("Prediction : Malignant")


# ==========================================================
# End
# ==========================================================

print("\nProject Completed Successfully")