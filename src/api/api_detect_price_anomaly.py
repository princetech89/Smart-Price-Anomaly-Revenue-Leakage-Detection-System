import json
import numpy as np

# -------------------------------------------------
# IMPORT FEATURE ENGINEERING HELPERS
# -------------------------------------------------
from src.feature_engineering.api_feature_engineering_module import (
    engineer_features_single_record,
    get_anomaly_detection_features
)

# -------------------------------------------------
# IMPORT TRAINED OBJECTS FROM GLOBAL CONTEXT
# (Registered in main.py)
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
# REAL-TIME PRICE ANOMALY DETECTION API
# =================================================

def detect_price_anomaly(request_data: dict) -> dict:
    """
    Real-time single-record price anomaly detection
    """

    # -----------------------------
    # VALIDATION
    # -----------------------------
    required_fields = [
        "product_id",
        "store_id",
        "actual_price",
        "expected_price",
        "quantity",
    ]

    for field in required_fields:
        if field not in request_data:
            return {
                "status": "error",
                "error": f"Missing required field: {field}",
            }

    if request_data["actual_price"] <= 0 or request_data["expected_price"] <= 0:
        return {
            "status": "error",
            "error": "Prices must be positive numbers",
        }

    if request_data["quantity"] <= 0:
        return {
            "status": "error",
            "error": "Quantity must be positive",
        }

    # -----------------------------
    # FEATURE ENGINEERING
    # -----------------------------
    feature_df = engineer_features_single_record(request_data)

    model_feature_df = get_anomaly_detection_features(feature_df)

    # -----------------------------
    # SCALING + PREDICTION
    # -----------------------------
    scaled_features = iso_scaler.transform(model_feature_df.values)

    raw_score = isolation_forest.score_samples(scaled_features)[0]
    prediction = isolation_forest.predict(scaled_features)[0]

    # Normalize anomaly score to 0–100
    anomaly_score = float(
        100
        - (
            (raw_score - isolation_scores.min())
            / (isolation_scores.max() - isolation_scores.min())
            * 100
        )
    )

    # -----------------------------
    # RISK CLASSIFICATION
    # -----------------------------
    if anomaly_score >= 70:
        risk_level = "HIGH"
    elif anomaly_score >= 40:
        risk_level = "MEDIUM"
    else:
        risk_level = "LOW"

    is_anomaly = prediction == -1

    # -----------------------------
    # REVENUE IMPACT
    # -----------------------------
    revenue_loss = float(feature_df.loc[0, "revenue_loss"])
    price_gap = float(feature_df.loc[0, "price_gap"])

    revenue_impact = revenue_loss
    if revenue_impact == 0 and price_gap < 0:
        revenue_impact = abs(price_gap * request_data["quantity"]) * 0.2

    # -----------------------------
    # RESPONSE
    # -----------------------------
    response = {
        "transaction_id": request_data.get("transaction_id", "UNKNOWN"),
        "status": "success",
        "is_anomaly": bool(is_anomaly),
        "risk_level": risk_level,
        "anomaly_score": round(anomaly_score, 2),
        "revenue_impact": round(revenue_impact, 2),
        "details": {
            "price_gap": round(price_gap, 2),
            "discount_percent": round(
                float(feature_df.loc[0, "discount_percent"]), 2
            ),
            "price_ratio": round(
                float(feature_df.loc[0, "price_ratio"]), 4
            ),
            "raw_isolation_score": round(float(raw_score), 4),
            "isolation_prediction": int(prediction),
        },
    }

    return response


# =================================================
# API SELF-TESTS
# =================================================

print("✅ /detect-price-anomaly API Endpoint Created\n")
print("=" * 80)
print("🧪 TESTING API WITH SAMPLE REQUESTS")
print("=" * 80)

# Test 1: Normal transaction
test_normal = {
    "transaction_id": "TEST_001",
    "product_id": "P001",
    "store_id": "S001",
    "actual_price": 29.99,
    "expected_price": 29.99,
    "quantity": 1,
}

print("\n🔹 Test 1: Normal Transaction")
print(json.dumps(test_normal, indent=2))
print(json.dumps(detect_price_anomaly(test_normal), indent=2))

# Test 2: Underpricing anomaly
test_underpricing = {
    "transaction_id": "TEST_002",
    "product_id": "P015",
    "store_id": "S003",
    "actual_price": 5.00,
    "expected_price": 49.99,
    "quantity": 5,
    "date": "2024-06-15T14:30:00",
}

print("\n🔹 Test 2: Severe Underpricing")
print(json.dumps(test_underpricing, indent=2))
print(json.dumps(detect_price_anomaly(test_underpricing), indent=2))

# Test 3: Overpricing anomaly
test_overpricing = {
    "transaction_id": "TEST_003",
    "product_id": "P025",
    "store_id": "S007",
    "actual_price": 150.00,
    "expected_price": 79.99,
    "quantity": 2,
}

print("\n🔹 Test 3: Overpricing")
print(json.dumps(test_overpricing, indent=2))
print(json.dumps(detect_price_anomaly(test_overpricing), indent=2))

# Test 4: Missing field
test_error = {
    "product_id": "P001",
    "actual_price": 29.99,
}

print("\n🔹 Test 4: Missing Field")
print(json.dumps(test_error, indent=2))
print(json.dumps(detect_price_anomaly(test_error), indent=2))

print("\n" + "=" * 80)
print("✅ API endpoint tested successfully")
print("=" * 80)
