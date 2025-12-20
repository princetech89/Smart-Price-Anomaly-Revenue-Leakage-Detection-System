import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# Select key features for anomaly detection
anomaly_features = [
    'price_gap', 
    'discount_percent', 
    'abs_price_deviation',
    'price_ratio',
    'daily_price_change',
    'revenue_loss',
    'product_price_volatility'
]

X_iso = feature_df[anomaly_features].copy()

# Handle any remaining NaN values
X_iso = X_iso.fillna(0)

# Standardize features for better model performance
iso_scaler = StandardScaler()
X_iso_scaled = iso_scaler.fit_transform(X_iso)

# Train Isolation Forest model
# contamination = expected proportion of anomalies (we know ~7% are anomalies)
isolation_forest = IsolationForest(
    contamination=0.07,  # Expected anomaly rate
    random_state=42,
    n_estimators=100,
    max_samples='auto',
    n_jobs=-1
)

print("🌲 Training Isolation Forest model...")
isolation_forest.fit(X_iso_scaled)

# Generate anomaly scores (lower = more anomalous)
# Score range: typically -0.5 to 0.5, where negative = anomaly
isolation_scores = isolation_forest.score_samples(X_iso_scaled)

# Generate predictions (-1 = anomaly, 1 = normal)
isolation_predictions = isolation_forest.predict(X_iso_scaled)

# Create results dataframe
isolation_results = feature_df.copy()
isolation_results['isolation_score'] = isolation_scores
isolation_results['isolation_prediction'] = isolation_predictions
isolation_results['isolation_anomaly'] = (isolation_predictions == -1)

# Calculate percentile-based anomaly scores (0-100, higher = more anomalous)
# Invert scores so lower raw scores get higher percentile scores
isolation_results['isolation_anomaly_score'] = 100 - ((isolation_scores - isolation_scores.min()) / 
                                                        (isolation_scores.max() - isolation_scores.min()) * 100)

print("✅ Isolation Forest Training Complete\n")

print(f"📊 Model Performance:")
iso_detected_anomalies = isolation_results['isolation_anomaly'].sum()
iso_actual_anomalies = (feature_df['anomaly_type'] != 'normal').sum()
print(f"   • Detected anomalies: {iso_detected_anomalies:,} ({iso_detected_anomalies/len(feature_df)*100:.2f}%)")
print(f"   • Actual anomalies: {iso_actual_anomalies:,} ({iso_actual_anomalies/len(feature_df)*100:.2f}%)")

print(f"\n🎯 Score Distribution:")
print(f"   • Raw score range: [{isolation_scores.min():.4f}, {isolation_scores.max():.4f}]")
print(f"   • Anomaly score range: [0-100]")
print(f"   • Mean anomaly score: {isolation_results['isolation_anomaly_score'].mean():.2f}")
print(f"   • Median anomaly score: {isolation_results['isolation_anomaly_score'].median():.2f}")

print(f"\n🔍 Top 10 Anomalies by Isolation Forest:")
top_isolation = isolation_results.nlargest(10, 'isolation_anomaly_score')[
    ['transaction_id', 'product_id', 'store_id', 'actual_price', 'expected_price', 
     'price_gap', 'revenue_loss', 'isolation_anomaly_score', 'anomaly_type']
]
print(top_isolation.to_string(index=False))