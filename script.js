const apiUrl = "http://127.0.0.1:8000/predict";
const form = document.getElementById("transactionForm");
const button = document.getElementById("analyseBtn");
const statusText = document.getElementById("status");
const probability = document.getElementById("probability");
const riskLevel = document.getElementById("riskLevel");
const recommendation = document.getElementById("recommendation");
const historyList = document.getElementById("historyList");

form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (button.disabled) return;

    const transaction = {
        amount: document.getElementById("amount").valueAsNumber,
        transaction_hour: document.getElementById("transaction_hour").valueAsNumber,
        distance_from_home: document.getElementById("distance_from_home").valueAsNumber,
        previous_transactions: document.getElementById("previous_transactions").valueAsNumber,
        is_international: Number(document.getElementById("is_international").checked)
    };

    button.disabled = true;
    statusText.textContent = "Analysing transaction…";
    probability.textContent = "";
    riskLevel.textContent = "";
    delete riskLevel.dataset.risk;
    recommendation.textContent = "";

    try {
        const response = await fetch(apiUrl, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(transaction)
        });
        if (!response.ok) {
            let message = `Request failed (HTTP ${response.status}).`;
            if (response.status === 422) {
                const errorBody = await response.json();
                if (Array.isArray(errorBody.detail)) {
                    for (const issue of errorBody.detail) {
                        message += ` ${issue.loc.join(".")}: ${issue.msg}`;
                    }
                }
            }
            throw new Error(message);
        }

        const result = await response.json();
        const percentage = (result.fraud_probability * 100).toFixed(1) + "%";
        probability.textContent = percentage;
        riskLevel.textContent = result.risk_level;
        riskLevel.dataset.risk = result.risk_level;
        recommendation.textContent = result.recommended_action;
        statusText.textContent = "Analysis complete";

        if (!historyList.querySelector("[data-entry]")) {
            historyList.replaceChildren();
        }
        const entry = document.createElement("p");
        entry.dataset.entry = "true";
        entry.textContent = `$${transaction.amount.toFixed(2)} · ${result.risk_level} · ${percentage}`;
        historyList.prepend(entry);
    } catch (error) {
        statusText.textContent = error.message;
    } finally {
        button.disabled = false;
    }
});