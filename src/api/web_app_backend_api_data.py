import pandas as pd
import json

# ============================================================================
# IMPORT SHARED PIPELINE OBJECTS (SAFE)
# ============================================================================
try:
    from builtins import combined_results
except ImportError:
    raise RuntimeError(
        "❌ combined_results not found. Run the project using: python main.py"
    )

# ============================================================================
# DERIVED CORE METRICS (SOURCE OF TRUTH)
# ============================================================================
total_impact = combined_results["revenue_impact"].sum()

high_risk_mask = combined_results["risk_level"] == "HIGH"
medium_risk_mask = combined_results["risk_level"] == "MEDIUM"
low_risk_mask = combined_results["risk_level"] == "LOW"

high_risk = int(high_risk_mask.sum())
medium_risk = int(medium_risk_mask.sum())
low_risk = int(low_risk_mask.sum())

high_risk_impact = combined_results.loc[high_risk_mask, "revenue_impact"].sum()
medium_risk_impact = combined_results.loc[medium_risk_mask, "revenue_impact"].sum()
low_risk_impact = combined_results.loc[low_risk_mask, "revenue_impact"].sum()

isolation_detected = int(combined_results["isolation_anomaly"].sum())

# ============================================================================
# 1. DASHBOARD KPIs
# ============================================================================
dashboard_kpis = {
    "total_revenue_leakage": float(total_impact),
    "anomaly_count": isolation_detected,
    "high_risk_count": high_risk,
    "medium_risk_count": medium_risk,
    "low_risk_count": low_risk,
    "high_risk_revenue": float(high_risk_impact),
    "medium_risk_revenue": float(medium_risk_impact),
    "low_risk_revenue": float(low_risk_impact),
}

print("✅ Dashboard KPIs prepared")

# ============================================================================
# 2. DAILY TRENDS
# ============================================================================
daily_trends_df = combined_results.groupby("date").agg(
    revenue_leakage=("revenue_impact", "sum"),
    anomaly_count=("isolation_anomaly", "sum"),
    high_risk_count=("risk_level", lambda x: (x == "HIGH").sum()),
).reset_index()

daily_trends_df["date"] = daily_trends_df["date"].dt.strftime("%Y-%m-%d")
daily_trends_json = daily_trends_df.to_dict("records")

print(f"✅ Daily trends prepared: {len(daily_trends_json)} days")

# ============================================================================
# 3. TOP 10 PRODUCTS BY LEAKAGE
# ============================================================================
top_products_df = combined_results.groupby("product_id").agg(
    total_leakage=("revenue_impact", "sum"),
    anomaly_count=("isolation_anomaly", "sum"),
).reset_index()

top_products_df = top_products_df.nlargest(10, "total_leakage")
top_products_json = top_products_df.to_dict("records")

print("✅ Top 10 products prepared")

# ============================================================================
# 4. RISK DISTRIBUTION
# ============================================================================
risk_distribution_json = [
    {
        "risk_level": level,
        "count": int((combined_results["risk_level"] == level).sum()),
        "revenue": float(
            combined_results.loc[
                combined_results["risk_level"] == level, "revenue_impact"
            ].sum()
        ),
    }
    for level in ["HIGH", "MEDIUM", "LOW"]
]

print("✅ Risk distribution prepared")

# ============================================================================
# 5. ANOMALY EXPLORER
# ============================================================================
anomaly_explorer_df = combined_results[
    combined_results["isolation_anomaly"] == True
][
    [
        "transaction_id",
        "date",
        "product_id",
        "store_id",
        "actual_price",
        "expected_price",
        "discount_percent",
        "revenue_impact",
        "risk_level",
        "ensemble_anomaly_score",
        "anomaly_type",
    ]
].copy()

anomaly_explorer_df["date"] = anomaly_explorer_df["date"].dt.strftime("%Y-%m-%d")
anomaly_explorer_df = anomaly_explorer_df.sort_values(
    "ensemble_anomaly_score", ascending=False
)

anomaly_explorer_json = anomaly_explorer_df.to_dict("records")

print(f"✅ Anomaly explorer prepared: {len(anomaly_explorer_json)} anomalies")

# ============================================================================
# 6. ANOMALY DETAIL LOOKUP
# ============================================================================
anomaly_details_lookup = {}

for _, row in combined_results[combined_results["isolation_anomaly"] == True].iterrows():
    anomaly_details_lookup[row["transaction_id"]] = {
        "transaction_id": row["transaction_id"],
        "date": row["date"].strftime("%Y-%m-%d"),
        "product_id": row["product_id"],
        "store_id": row["store_id"],
        "actual_price": float(row["actual_price"]),
        "expected_price": float(row["expected_price"]),
        "quantity": int(row["quantity"]),
        "discount_percent": float(row["discount_percent"]),
        "revenue_impact": float(row["revenue_impact"]),
        "anomaly_score": float(row["ensemble_anomaly_score"]),
        "risk_level": row["risk_level"],
        "anomaly_type": row["anomaly_type"],
    }

print("✅ Anomaly detail lookup prepared")

# ============================================================================
# 7. MODEL PERFORMANCE (SAFE FALLBACK)
# ============================================================================
model_performance = {
    "isolation_forest": {
        "precision": None,
        "recall": None,
        "f1_score": None,
        "detected_anomalies": isolation_detected,
        "note": "Metrics available in validation logs",
    },
    "zscore": {
        "precision": None,
        "recall": None,
        "f1_score": None,
        "note": "Metrics available in validation logs",
    },
}

print("✅ Model performance metrics prepared")

# ============================================================================
print("\n🎯 WEB APPLICATION BACKEND DATA READY")
