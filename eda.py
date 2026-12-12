import numpy as np
import matplotlib.pyplot as plt 
import seaborn as sns 
import pandas as pd
from sklearn.model_selection import train_test_split 
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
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
from sklearn.ensemble import RandomForestClassifier
import joblib 
df=pd.read_csv("synthetic_fraud_detection_v2.csv")
print(df.head())
print(df.describe())
sns.countplot(data=df,x="is_fraud")
plt.show()
sns.barplot(data=df,x="is_fraud",y="amount")
plt.show()
sns.heatmap(df.corr(numeric_only=True), annot=True, fmt=".2f", cmap="coolwarm", vmax=1, vmin=-1)
plt.show()
sns.boxplot(data=df,x="is_fraud",y="amount")
plt.xlabel("is_fraud")
plt.ylabel("amount")    
plt.show()
sns.histplot(data=df,x="amount",bins=30)
plt.show()
df["is_night"]=((df["transaction_hour"]>=0)&(df["transaction_hour"]<=4)).astype(int)
x=df[["amount","transaction_hour","distance_from_home","previous_transactions","is_international","is_night"]]
y=df["is_fraud"]
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42,stratify=y)
model=make_pipeline(StandardScaler(),LogisticRegression( ))
model.fit(x_train,y_train)
y_pred=model.predict(x_test)
from sklearn.metrics import accuracy_score
accuracy = accuracy_score(y_test, y_pred)
print (accuracy*100,"%")
a=pd.DataFrame({"test_y":y_test,"predicted_y":y_pred})
print(df.groupby("transaction_hour")["is_fraud"].mean()*100)
a.to_csv("predicted_results.csv",index=False)
x_test.to_csv("test_data.csv",index=False)
joblib.dump(model,"balanced_fraud_detection_model.pkl")
print ("the model has been succesfully saved")
print(df.mean())
print(df.shape)
print(df.head())




