import pandas as pd
import numpy as np
from datetime import datetime
import json
from src.api.api_batch_scan import batch_scan_anomalies

print("=" * 80)
print("🔄 AUTOMATED DAILY MONITORING WORKFLOW")
print("=" * 80)

# ============================================================================
# STEP 1: LOAD LATEST PRICING DATA
# ============================================================================
print("\n📥 STEP 1: Loading Latest Pricing Data...")

latest_date = retail_data["date"].max()
print(f"   • Latest data date: {latest_date.date()}")

daily_data = retail_data[retail_data["date"] == latest_date].copy()
print(f"   • Transactions loaded: {len(daily_data):,}")

# ============================================================================
# STEP 2: DATA VALIDATION
# ============================================================================
print("\n✅ STEP 2: Running Data Validation Checks...")

validation_results = {"data_quality_score": 100.0}
negative_prices = (daily_data["actual_price"] <= 0).sum()
invalid_expected = (daily_data["expected_price"] <= 0).sum()

issues = negative_prices + invalid_expected
if issues > 0:
    validation_results["data_quality_score"] = 100 - (issues / len(daily_data) * 100)

print(f"   📊 Data Quality Score: {validation_results['data_quality_score']:.1f}%")

# ============================================================================
# STEP 3: BATCH ANOMALY DETECTION
# ============================================================================
print("\n🔍 STEP 3: Running Batch Anomaly Detection...")

batch_request = {
    "scan_id": f"DAILY_SCAN_{latest_date.strftime('%Y%m%d')}",
    "transactions": daily_data[
        [
            "transaction_id",
            "product_id",
            "store_id",
            "actual_price",
            "expected_price",
            "quantity",
            "date",
        ]
    ].to_dict("records"),
}

scan_results = batch_scan_anomalies(batch_request)
results_df = pd.DataFrame(scan_results["results"])

total_transactions = scan_results["transaction_count"]
anomalies_df = results_df[results_df["is_anomaly"] == True]

high_risk_df = anomalies_df[anomalies_df["risk_level"] == "HIGH"]
medium_risk_df = anomalies_df[anomalies_df["risk_level"] == "MEDIUM"]
low_risk_df = anomalies_df[anomalies_df["risk_level"] == "LOW"]

anomaly_rate = (len(anomalies_df) / total_transactions) * 100 if total_transactions else 0
total_revenue_impact = anomalies_df["revenue_loss"].sum()

print(f"   • Scan ID: {scan_results['scan_id']}")
print(f"   • Total transactions scanned: {total_transactions:,}")
print(f"   • Anomalies detected: {len(anomalies_df)} ({anomaly_rate:.2f}%)")

# ============================================================================
# STEP 4: DAILY KPIs
# ============================================================================
print("\n📊 STEP 4: Calculating Daily KPI Metrics...")

daily_kpis = {
    "date": latest_date.strftime("%Y-%m-%d"),
    "total_transactions": total_transactions,
    "total_revenue": float(daily_data["actual_price"].sum()),
    "expected_revenue": float(daily_data["expected_price"].sum()),
    "revenue_variance": float(
        daily_data["actual_price"].sum()
        - daily_data["expected_price"].sum()
    ),
    "total_anomalies": len(anomalies_df),
    "anomaly_rate": anomaly_rate,
    "high_risk_count": len(high_risk_df),
    "medium_risk_count": len(medium_risk_df),
    "low_risk_count": len(low_risk_df),
    "total_leakage": float(total_revenue_impact),
    "high_risk_leakage": float(high_risk_df["revenue_loss"].sum()),
    "avg_anomaly_score": float(anomalies_df["anomaly_score"].mean())
    if len(anomalies_df) > 0
    else 0,
    "max_anomaly_score": float(anomalies_df["anomaly_score"].max())
    if len(anomalies_df) > 0
    else 0,
    "data_quality_score": validation_results["data_quality_score"],
}

print(f"   • Total Leakage: ${daily_kpis['total_leakage']:,.2f}")

# ============================================================================
# STEP 5: SUMMARY REPORT
# ============================================================================
print("\n" + "=" * 80)
print("📝 DAILY SUMMARY REPORT")
print("=" * 80)

health_status = (
    "⚠️ ATTENTION REQUIRED" if daily_kpis["anomaly_rate"] > 5 else "✅ HEALTHY"
)

print(f"Overall Status: {health_status}")
print(f"Anomaly Rate: {daily_kpis['anomaly_rate']:.2f}%")
print(f"High Risk Count: {daily_kpis['high_risk_count']}")

# ============================================================================
# STEP 6: DASHBOARD METRICS OBJECT
# ============================================================================
dashboard_metrics = {
    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "scan_id": scan_results["scan_id"],
    "kpis": daily_kpis,
    "top_anomalies": anomalies_df.head(10).to_dict("records"),
}

# ============================================================================
print("\n" + "=" * 80)
print("✅ WORKFLOW EXECUTION COMPLETE")
print("=" * 80)
