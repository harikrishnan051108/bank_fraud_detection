import joblib 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import  accuracy_score, precision_score, recall_score, f1_score, classification_report,confusion_matrix, ConfusionMatrixDisplay
from pathlib import Path
from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    RocCurveDisplay
)
from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score,
    PrecisionRecallDisplay
)
count=0 
count1=0
count2=0
count3=0
count4=0
data=pd.read_csv("synthetic_fraud_detection_v2.csv")
model=joblib.load("balanced_fraud_detection_model.pkl")
x_test=pd.read_csv("test_data.csv")
y_test=pd.read_csv("predicted_results.csv")["test_y"]
print(x_test.shape)
print(y_test.shape)
print("the no of fraud cases in the test data:", y_test[y_test == 1].value_counts())
print("the no of legitimate cases in the test data:", y_test[y_test == 0].value_counts())
y_pred = model.predict(x_test)
probs=model.predict_proba(x_test)[:,1]
prob=model.predict_proba(x_test)[:,0]
a=pd.DataFrame({"test_y":y_test,"predicted_y":y_pred,"probability_of_fraud":probs,"probability_of_legitimate":prob})
print(a.head(10))
for i in range (0, len(a)):
    if (a["test_y"][i]!=a["predicted_y"][i]):
        count+=1
print("the no of misclassified cases in the test data:",count)
print(y_test.head(10))
print(y_pred[:10])
print(probs[:10])
print(x_test.shape)
print(y_test.shape)
print (y_pred.shape)
print(probs.shape)
for i in range (0, len(a)):
    if a["test_y"][i] == 1 and a["predicted_y"][i] == 0:
        count1+=1
        print(f"Order {i+1} is a false negative.")
    elif a["test_y"][i] == 0 and a["predicted_y"][i] == 1:
        count2+=1
        print(f"Order {i+1} is a false positive.")
    elif a["test_y"][i] == 1 and a["predicted_y"][i] == 1:
        count3+=1
        print(f"Order {i+1} is a true positive.")
    elif a["test_y"][i] == 0 and a["predicted_y"][i] == 0:
        count4+=1
        print(f"Order {i+1} is a true negative.")
    print("the no of predicted fraud cases in the test data:",(a["predicted_y"]==1).sum())
    print("the no of predicted legitimate cases in the test data:",(a["predicted_y"]==0).sum())
confusion=confusion_matrix(y_test,y_pred, labels=[0,1])
confusion_matrix_display=ConfusionMatrixDisplay(confusion_matrix=confusion,display_labels=["Legitimate","Fraud"])
plt.title("confusion matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
confusion_matrix_display.plot()
plt.show()
accuracy=accuracy_score(y_test,y_pred)
precision=precision_score(y_test,y_pred)
recall=recall_score(y_test,y_pred)
f1=f1_score(y_test,y_pred)
print("Accuracy:",accuracy*100,"%")
print("Precision:",precision*100,"%")   
print("Recall:",recall*100,"%")
print("F1 Score:",f1*100,"%")
roc_auc=roc_auc_score(y_test,probs)
print("ROC AUC Score:",roc_auc*100,"%")
fpr,tpr,thresholds=roc_curve(y_test,probs)
RocCurveDisplay.from_predictions(y_test,probs)
plt.plot([0,0],[1,1],"--")
plt.show()
pr_precision, pr_recall, pr_thresholds = precision_recall_curve(y_test,probs)
b=pd.DataFrame({"false_positive_rate":fpr,"true_positive_rate":tpr,"threshold":thresholds})
print("the average precision score",average_precision_score(y_test,probs))
PrecisionRecallDisplay.from_predictions(y_test,probs)
plt.show()
c=(count3+count1)/(count1+count2+count3+count4)
print("the fraud percentage is ",c*100,"%")
mean = a[a["predicted_y"] == 1]["probability_of_fraud"].mean()
median =a[a["predicted_y"]==1]["probability_of_fraud"].median()
mean1=a[a["predicted_y"]==0]["probability_of_fraud"].mean()
median1=a[a["predicted_y"]==0]["probability_of_fraud"].median()
print("mean of fraudelent case",mean,"whereas its median",median)
print("mean of the legitimate case",mean1,"whereas its median ",median1)
thresholds= thresholds = [0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15]
for threshold in thresholds:
    probs = model.predict_proba(x_test)[:, 1]
    y_pred = (probs >= threshold).astype(int)
    recall1=recall_score(y_test,y_pred)
    f1_score1=f1_score(y_test,y_pred)
    print("for the threshold",threshold," recall:",recall1)
    print("for the threshold f1.score",f1_score1)
    ac=accuracy_score(y_test,y_pred)
    print("accuracy:",ac*100)
    precision=precision_score(y_test,y_pred)
    print("the precision for the threshold", threshold, "is", precision)
"""   print(probs.max())
print(probs.mean())
print(np.median(probs))"""
