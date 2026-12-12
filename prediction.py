import joblib 
from pathlib import Path 
import pandas as pd

 
model = joblib.load(Path(__file__).resolve().with_name("balanced_fraud_detection_model.pkl"))
def predict_fraud(amount, transaction_hour, distance_from_home,
                  previous_transactions, is_international):

    
    if amount < 0 or distance_from_home < 0 or previous_transactions < 0:
        raise ValueError("Invalid transaction details")

    if transaction_hour < 0 or transaction_hour > 23:
        raise ValueError("Invalid transaction hour")

    if is_international not in (0, 1):
        raise ValueError("Invalid international status")

    
    if transaction_hour < 5:
        is_night = 1
    else:
        is_night = 0

    
    transaction = pd.DataFrame({
        "amount": [amount],
        "transaction_hour": [transaction_hour],
        "distance_from_home": [distance_from_home],
        "previous_transactions": [previous_transactions],
        "is_international": [is_international],
        "is_night": [is_night]
    })

    
    fraud = float(model.predict_proba(transaction)[0][1])

    
    if fraud >= 0.5:
        risk_level = "HIGH"
        action = "Manual review"

    elif fraud >= 0.3:
        risk_level = "MODERATE"
        action = "Additional verification"

    else:
        risk_level = "LOW"
        action = "Routine processing"

    
    return {
        "fraud_probability": fraud,
        "risk_level": risk_level,
        "recommended_action": action
    }

if __name__ == "__main__":

    a = float(input("Enter amount: "))
    b = int(input("Enter transaction hour: "))
    c = float(input("Enter distance: "))
    d = int(input("Enter previous transactions: "))
    e = int(input("International (0/1): "))

    result = predict_fraud(a, b, c, d, e)

    print("Fraud probability:", result["fraud_probability"] * 100, "%")
    print("Risk level:", result["risk_level"])
    print("Recommended action:", result["recommended_action"])