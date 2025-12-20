import pandas as pd
import numpy as np

# =========================================================
# SINGLE RECORD FEATURE ENGINEERING (REAL-TIME API)
# =========================================================

def engineer_features_single_record(record: dict) -> pd.DataFrame:
    """
    Engineer features for a single transaction record
    Used by real-time anomaly detection APIs
    """

    df = pd.DataFrame([record])

    # Ensure correct data types
    df["actual_price"] = df["actual_price"].astype(float)
    df["expected_price"] = df["expected_price"].astype(float)
    df["quantity"] = df["quantity"].astype(int)

    # -----------------------------
    # CORE PRICE FEATURES
    # -----------------------------
    df["price_gap"] = df["actual_price"] - df["expected_price"]

    df["discount_percent"] = (
        (df["expected_price"] - df["actual_price"])
        / df["expected_price"]
    ) * 100

    df["price_ratio"] = df["actual_price"] / df["expected_price"]
    df["abs_price_deviation"] = df["price_gap"].abs()

    # -----------------------------
    # REVENUE FEATURES
    # -----------------------------
    df["revenue_loss"] = np.maximum(
        0,
        (df["expected_price"] - df["actual_price"]) * df["quantity"]
    )

    # -----------------------------
    # DEFAULT FEATURES (NO HISTORY)
    # -----------------------------
    df["daily_price_change"] = 0.0
    df["store_avg_discount"] = 0.0
    df["product_price_volatility"] = 0.0

    # -----------------------------
    # TEMPORAL FEATURES (OPTIONAL)
    # -----------------------------
    if "date" in df.columns and pd.notnull(df.loc[0, "date"]):
        df["date"] = pd.to_datetime(df["date"])
        df["day_of_week"] = df["date"].dt.dayofweek
        df["month"] = df["date"].dt.month
    else:
        df["day_of_week"] = 0
        df["month"] = 1

    return df


# =========================================================
# BATCH FEATURE ENGINEERING (BATCH SCAN / PIPELINE)
# =========================================================

def engineer_features_batch(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer features for batch processing
    """

    feature_df = df.copy()

    # Ensure datetime
    if "date" in feature_df.columns:
        feature_df["date"] = pd.to_datetime(feature_df["date"])

    # -----------------------------
    # CORE FEATURES
    # -----------------------------
    feature_df["price_gap"] = feature_df["actual_price"] - feature_df["expected_price"]

    feature_df["discount_percent"] = (
        (feature_df["expected_price"] - feature_df["actual_price"])
        / feature_df["expected_price"]
    ) * 100

    feature_df["price_ratio"] = feature_df["actual_price"] / feature_df["expected_price"]
    feature_df["abs_price_deviation"] = feature_df["price_gap"].abs()

    # Revenue loss
    feature_df["revenue_loss"] = np.maximum(
        0,
        (feature_df["expected_price"] - feature_df["actual_price"])
        * feature_df["quantity"]
    )

    # -----------------------------
    # DAILY PRICE CHANGE
    # -----------------------------
    if "date" in feature_df.columns:
        feature_df = feature_df.sort_values(["product_id", "date"])
        feature_df["daily_price_change"] = (
            feature_df.groupby("product_id")["actual_price"].diff().fillna(0)
        )
    else:
        feature_df["daily_price_change"] = 0.0

    # -----------------------------
    # TEMPORAL FEATURES
    # -----------------------------
    if "date" in feature_df.columns:
        feature_df["day_of_week"] = feature_df["date"].dt.dayofweek
        feature_df["month"] = feature_df["date"].dt.month
    else:
        feature_df["day_of_week"] = 0
        feature_df["month"] = 1

    # -----------------------------
    # STORE / PRODUCT STATISTICS
    # -----------------------------
    feature_df["store_avg_discount"] = (
        feature_df.groupby("store_id")["discount_percent"].transform("mean")
    )

    feature_df["product_price_volatility"] = (
        feature_df.groupby("product_id")["actual_price"]
        .transform("std")
        .fillna(0)
    )

    return feature_df


# =========================================================
# MODEL FEATURE EXTRACTION
# =========================================================

def get_anomaly_detection_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract features in the exact order expected by the Isolation Forest model
    """

    anomaly_features = [
        "price_gap",
        "discount_percent",
        "abs_price_deviation",
        "price_ratio",
        "daily_price_change",
        "revenue_loss",
        "product_price_volatility",
    ]

    return df[anomaly_features]


# =========================================================
# MODULE INFO
# =========================================================

print("✅ Feature Engineering API Module Loaded")
print("📌 Functions available:")
print("   • engineer_features_single_record()")
print("   • engineer_features_batch()")
print("   • get_anomaly_detection_features()")
