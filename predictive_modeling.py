import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import roc_curve, auc, classification_report

def load_data():
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = data.target
    return X, y

def split_data(X, y):
    return train_test_split(X, y, test_size=0.2, random_state=42)

def train_models(X_train, y_train):
    dt = DecisionTreeClassifier(random_state=42)
    rf = RandomForestClassifier(random_state=42)
    dt.fit(X_train, y_train)
    rf.fit(X_train, y_train)
    return dt, rf

def evaluate_model(model, X_test, y_test, name):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    print(name)
    print(accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))
    cm = confusion_matrix(y_test, y_pred)
    ConfusionMatrixDisplay(cm).plot()
    plt.title(name)
    plt.show()
    return y_prob

def plot_roc(y_test, dt_prob, rf_prob):
    fpr_dt, tpr_dt, _ = roc_curve(y_test, dt_prob)
    fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_prob)
    auc_dt = auc(fpr_dt, tpr_dt)
    auc_rf = auc(fpr_rf, tpr_rf)
    plt.plot(fpr_dt, tpr_dt, label=f"DT AUC = {auc_dt:.2f}")
    plt.plot(fpr_rf, tpr_rf, label=f"RF AUC = {auc_rf:.2f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.legend()
    plt.show()

X, y = load_data()
X_train, X_test, y_train, y_test = split_data(X, y)
dt_model, rf_model = train_models(X_train, y_train)
dt_prob = evaluate_model(dt_model, X_test, y_test, "Decision Tree")
rf_prob = evaluate_model(rf_model, X_test, y_test, "Random Forest")
plot_roc(y_test, dt_prob, rf_prob)