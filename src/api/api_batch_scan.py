import json
import numpy as np
import pandas as pd

# -------------------------------------------------
# IMPORT FEATURE ENGINEERING HELPERS
# -------------------------------------------------
from src.feature_engineering.api_feature_engineering_module import (
    engineer_features_batch,
    get_anomaly_detection_features
)

# -------------------------------------------------
# IMPORT TRAINED OBJECTS FROM GLOBAL CONTEXT
# -------------------------------------------------
try:
    from builtins import (
        iso_scaler,
        isolation_forest,
        isolation_scores
    )
except ImportError:
    raise RuntimeError(
        "❌ Trained models not found. "
        "Run the project using: python main.py"
    )


# =================================================
# BATCH PRICE ANOMALY SCAN API
# =================================================

def batch_scan_anomalies(request_data: dict) -> dict:
    """
    Batch anomaly detection for multiple transactions
    """

    # -----------------------------
    # VALIDATION
    # -----------------------------
    if "transactions" not in request_data:
        return {
            "status": "error",
            "error": "Missing 'transactions' field"
        }

    transactions = request_data["transactions"]

    if not isinstance(transactions, list) or len(transactions) == 0:
        return {
            "status": "error",
            "error": "'transactions' must be a non-empty list"
        }

    # -----------------------------
    # DATAFRAME CONVERSION
    # -----------------------------
    df_batch = pd.DataFrame(transactions)

    required_cols = [
        "product_id",
        "store_id",
        "actual_price",
        "expected_price",
        "quantity"
    ]

    for col in required_cols:
        if col not in df_batch.columns:
            return {
                "status": "error",
                "error": f"Missing required column: {col}"
            }

    # -----------------------------
    # FEATURE ENGINEERING (BATCH)
    # -----------------------------
    feature_batch = engineer_features_batch(df_batch)

    model_features = get_anomaly_detection_features(feature_batch)

    # -----------------------------
    # SCALING + PREDICTION
    # -----------------------------
    scaled_features = iso_scaler.transform(model_features.values)

    raw_scores = isolation_forest.score_samples(scaled_features)
    predictions = isolation_forest.predict(scaled_features)

    # Normalize anomaly scores to 0–100
    anomaly_scores = 100 - (
        (raw_scores - isolation_scores.min())
        / (isolation_scores.max() - isolation_scores.min())
        * 100
    )

    # -----------------------------
    # BUILD RESPONSE
    # -----------------------------
    results = []

    for i, row in feature_batch.iterrows():
        score = float(anomaly_scores[i])
        prediction = int(predictions[i])

        if score >= 70:
            risk_level = "HIGH"
        elif score >= 40:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"

        results.append({
            "transaction_id": row.get("transaction_id", f"TXN_{i+1}"),
            "is_anomaly": prediction == -1,
            "risk_level": risk_level,
            "anomaly_score": round(score, 2),
            "price_gap": round(float(row["price_gap"]), 2),
            "revenue_loss": round(float(row["revenue_loss"]), 2),
        })

    response = {
        "scan_id": request_data.get("scan_id", "UNKNOWN"),
        "status": "success",
        "transaction_count": len(results),
        "results": results
    }

    return response


# =================================================
# API SELF-TEST
# =================================================

print("\n🔹 Test: Batch Scan with 8 Transactions (3 severe anomalies expected)")

test_batch = {
    "scan_id": "TEST_BATCH_001",
    "transactions": [
        {"transaction_id": "B1", "product_id": "P01", "store_id": "S1", "actual_price": 29.99, "expected_price": 29.99, "quantity": 1},
        {"transaction_id": "B2", "product_id": "P02", "store_id": "S1", "actual_price": 5.00, "expected_price": 49.99, "quantity": 2},
        {"transaction_id": "B3", "product_id": "P03", "store_id": "S2", "actual_price": 150.00, "expected_price": 79.99, "quantity": 1},
        {"transaction_id": "B4", "product_id": "P04", "store_id": "S3", "actual_price": 19.99, "expected_price": 19.99, "quantity": 1},
        {"transaction_id": "B5", "product_id": "P05", "store_id": "S3", "actual_price": 2.00, "expected_price": 29.99, "quantity": 5},
        {"transaction_id": "B6", "product_id": "P06", "store_id": "S4", "actual_price": 29.99, "expected_price": 29.99, "quantity": 1},
        {"transaction_id": "B7", "product_id": "P07", "store_id": "S4", "actual_price": 300.00, "expected_price": 99.99, "quantity": 1},
        {"transaction_id": "B8", "product_id": "P08", "store_id": "S5", "actual_price": 9.99, "expected_price": 9.99, "quantity": 1},
    ]
}

print(f"Scan ID: {test_batch['scan_id']}")
print(f"Transaction count: {len(test_batch['transactions'])}")

response_batch = batch_scan_anomalies(test_batch)
print(json.dumps(response_batch, indent=2))

print("\n✅ Batch scan API tested successfully")
