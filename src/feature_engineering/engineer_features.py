import pandas as pd
import numpy as np

# ---------------------------------------
# SAFE IMPORT OF retail_data
# ---------------------------------------
try:
    from builtins import retail_data
except ImportError:
    raise RuntimeError(
        "❌ retail_data not found. "
        "Run the project using: python main.py"
    )

# ---------------------------------------
# FEATURE ENGINEERING
# ---------------------------------------
feature_df = retail_data.copy()

# Ensure date is datetime
feature_df["date"] = pd.to_datetime(feature_df["date"])

# 1. Price Gap: Difference between actual and expected price
feature_df["price_gap"] = feature_df["actual_price"] - feature_df["expected_price"]

# 2. Discount Percent: Percentage discount (negative for overcharge)
feature_df["discount_percent"] = (
    (feature_df["expected_price"] - feature_df["actual_price"])
    / feature_df["expected_price"]
) * 100

# 3. Daily Price Change: Price volatility for each product
feature_df = feature_df.sort_values(["product_id", "date"])
feature_df["daily_price_change"] = (
    feature_df.groupby("product_id")["actual_price"].diff().fillna(0)
)

# 4. Revenue Loss: Potential lost revenue from underpricing
feature_df["revenue_loss"] = feature_df.apply(
    lambda row: max(
        0,
        (row["expected_price"] - row["actual_price"]) * row["quantity"]
    ),
    axis=1
)

# 5. Additional features for robust anomaly detection

# Price ratio
feature_df["price_ratio"] = feature_df["actual_price"] / feature_df["expected_price"]

# Absolute price deviation
feature_df["abs_price_deviation"] = feature_df["price_gap"].abs()

# Temporal features
feature_df["day_of_week"] = feature_df["date"].dt.dayofweek
feature_df["month"] = feature_df["date"].dt.month

# Store-level statistics
feature_df["store_avg_discount"] = (
    feature_df.groupby("store_id")["discount_percent"].transform("mean")
)

# Product-level statistics
feature_df["product_price_volatility"] = (
    feature_df.groupby("product_id")["actual_price"].transform("std").fillna(0)
)

# Restore original order
feature_df = feature_df.sort_index()

# ---------------------------------------
# LOGGING / SUMMARY
# ---------------------------------------
print("✅ Feature Engineering Complete")

print(f"\n📊 Feature Summary:")
print(f"   • Total features: {len(feature_df.columns)}")
print(f"   • Total transactions: {len(feature_df):,}")

print(f"\n🔍 Critical Features Overview:")

print(f"\n1️⃣ Price Gap:")
print(f"   • Mean: ${feature_df['price_gap'].mean():.2f}")
print(f"   • Std: ${feature_df['price_gap'].std():.2f}")
print(f"   • Min: ${feature_df['price_gap'].min():.2f} | Max: ${feature_df['price_gap'].max():.2f}")

print(f"\n2️⃣ Discount Percent:")
print(f"   • Mean: {feature_df['discount_percent'].mean():.2f}%")
print(f"   • Std: {feature_df['discount_percent'].std():.2f}%")
print(f"   • Min: {feature_df['discount_percent'].min():.2f}% | Max: {feature_df['discount_percent'].max():.2f}%")

print(f"\n3️⃣ Daily Price Change:")
print(f"   • Mean: ${feature_df['daily_price_change'].mean():.2f}")
print(f"   • Std: ${feature_df['daily_price_change'].std():.2f}")
print(f"   • Non-zero changes: {(feature_df['daily_price_change'] != 0).sum():,}")

print(f"\n4️⃣ Revenue Loss:")
print(f"   • Total potential loss: ${feature_df['revenue_loss'].sum():,.2f}")
print(f"   • Transactions with loss: {(feature_df['revenue_loss'] > 0).sum():,}")
print(
    f"   • Avg loss per affected txn: "
    f"${feature_df[feature_df['revenue_loss'] > 0]['revenue_loss'].mean():.2f}"
)

print(f"\n📋 Sample Engineered Features:")
display_cols = [
    "transaction_id",
    "product_id",
    "actual_price",
    "expected_price",
    "price_gap",
    "discount_percent",
    "daily_price_change",
    "revenue_loss",
    "anomaly_type"
]
print(feature_df[display_cols].head(15).to_string(index=False))

# Expose for downstream imports
__all__ = ["feature_df"]
