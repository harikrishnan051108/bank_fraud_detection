import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)
from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    RocCurveDisplay,
    precision_recall_curve,
    average_precision_score
)
np.random.seed(42)
data = {"amount":[],"transaction_hour":[],"distance_from_home":[],"previous_transactions":[],"is_international":[],"risk_score":[]}
n = 10000
data["amount"] = np.random.exponential(3000, n)
data["transaction_hour"] = np.random.randint(0, 24, n)
data["distance_from_home"] = np.random.exponential(20, n)
data["previous_transactions"] = np.random.poisson(5, n)
data["is_international"] = np.random.choice( [0, 1], size=n, p=[0.9, 0.1])
data["risk_score"] = (
    0.0001 * data["amount"]
    + 0.015 * data["distance_from_home"]
    + 0.8 * data["is_international"]
    + 0.5 * (data["transaction_hour"] < 5)
    + 0.1 * data["previous_transactions"]
    + np.random.normal(0,0.3, n)
)
cutoff=np.percentile(data["risk_score"], 98)
data["is_fraud"] =(data["risk_score"] > cutoff)
df=pd.DataFrame(data)
df.to_csv("synthetic_fraud_detection_v2.csv",index=False)
print(df.head())
print(df["is_fraud"].value_counts())


