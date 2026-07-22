import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report,
                             confusion_matrix,
                             roc_curve,
                             auc)
from sklearn.preprocessing import LabelEncoder
import joblib
import os

# ====================================
# Create Output Folder
# ====================================

os.makedirs("outputs", exist_ok=True)

# ====================================
# Load Dataset
# ====================================

df = pd.read_csv("migraine_dataset.csv")

# ====================================
# Dataset Information
# ====================================

with open("outputs/dataset_information.txt","w") as f:
    df.info(buf=f)

# ====================================
# Missing Values
# ====================================

missing = df.isnull().sum()

missing.to_csv("outputs/missing_values.csv")

# ====================================
# Remove Missing Values
# ====================================

df = df.dropna()

df.to_csv("outputs/clean_dataset.csv",
          index=False)

# ====================================
# Summary Statistics
# ====================================

df.describe().to_csv("outputs/summary_statistics.csv")

# ====================================
# Encode Categorical Columns
# ====================================

encoder = LabelEncoder()

for col in df.select_dtypes(exclude=[np.number]).columns:
    df[col] = encoder.fit_transform(df[col].astype(str))

# ====================================
# Histograms and Boxplots
# ====================================

for column in df.columns:

    plt.figure(figsize=(6,4))
    plt.hist(df[column],bins=20,color='skyblue',edgecolor='black')
    plt.title(column+" Histogram")
    plt.xlabel(column)
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(f"outputs/{column}_histogram.png")
    plt.close()

    plt.figure(figsize=(5,4))
    sns.boxplot(y=df[column],color="orange")
    plt.title(column+" Boxplot")
    plt.tight_layout()
    plt.savefig(f"outputs/{column}_boxplot.png")
    plt.close()

# ====================================
# Diagnosis Distribution
# ====================================

if "Diagnosis" in df.columns:

    plt.figure(figsize=(6,4))
    sns.countplot(x="Diagnosis",data=df)
    plt.title("Diagnosis Distribution")
    plt.tight_layout()
    plt.savefig("outputs/diagnosis_distribution.png")
    plt.close()

# ====================================
# Correlation Matrix
# ====================================

corr=df.select_dtypes(include=[np.number]).corr()

corr.to_csv("outputs/correlation_matrix.csv")

plt.figure(figsize=(10,8))

sns.heatmap(corr,
            annot=True,
            cmap="coolwarm")

plt.title("Correlation Heatmap")

plt.tight_layout()

plt.savefig("outputs/correlation_heatmap.png")

plt.close()

# ====================================
# Machine Learning
# ====================================

target="Diagnosis"

X=df.drop(target,axis=1)

y=df[target]

X_train,X_test,y_train,y_test=train_test_split(
X,y,
test_size=0.2,
random_state=42)

model=RandomForestClassifier(random_state=42)

model.fit(X_train,y_train)

joblib.dump(model,
            "outputs/migraine_model.pkl")

# ====================================
# Predictions
# ====================================

y_pred=model.predict(X_test)

# ====================================
# Classification Report
# ====================================

report=classification_report(y_test,
                             y_pred)

with open("outputs/classification_report.txt","w") as f:
    f.write(report)

# ====================================
# Confusion Matrix
# ====================================

cm=confusion_matrix(y_test,y_pred)

plt.figure(figsize=(6,5))

sns.heatmap(cm,
            annot=True,
            fmt="d",
            cmap="Blues")

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.tight_layout()

plt.savefig("outputs/confusion_matrix.png")

plt.close()

# ====================================
# Feature Importance
# ====================================

importance=model.feature_importances_

feature_names=X.columns

indices=np.argsort(importance)

plt.figure(figsize=(8,6))

plt.barh(range(len(indices)),
         importance[indices])

plt.yticks(range(len(indices)),
           feature_names[indices])

plt.title("Feature Importance")

plt.tight_layout()

plt.savefig("outputs/feature_importance.png")

plt.close()

# ====================================
# ROC Curve
# ====================================

if len(np.unique(y))==2:

    probabilities=model.predict_proba(X_test)[:,1]

    fpr,tpr,_=roc_curve(y_test,
                        probabilities)

    roc_auc=auc(fpr,tpr)

    plt.figure(figsize=(6,5))

    plt.plot(fpr,tpr,
             label="AUC = %.2f"%roc_auc)

    plt.plot([0,1],[0,1],'--')

    plt.xlabel("False Positive Rate")

    plt.ylabel("True Positive Rate")

    plt.title("ROC Curve")

    plt.legend()

    plt.tight_layout()

    plt.savefig("outputs/ROC_Curve.png")

    plt.close()

print("All files generated successfully.")