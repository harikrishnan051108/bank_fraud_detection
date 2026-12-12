from typing import Literal
 
from fastapi import FastAPI
from pydantic import BaseModel, Field

from prediction import predict_fraud

app = FastAPI(title="FraudLens API")
from fastapi.middleware.cors import CORSMiddleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500",
    ],
    allow_methods=["POST"],
    allow_headers=["Content-Type"],
)


class Transaction(BaseModel):
    amount: float = Field(ge=0, allow_inf_nan=False)
    transaction_hour: int = Field(ge=0, le=23)
    distance_from_home: float = Field(ge=0, allow_inf_nan=False)
    previous_transactions: int = Field(ge=0)
    is_international: Literal[0, 1]


@app.post("/predict")
def predict_transaction(transaction: Transaction):
    inputs = transaction.model_dump()
    return predict_fraud(**inputs)