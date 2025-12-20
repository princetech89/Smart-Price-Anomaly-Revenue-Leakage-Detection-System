import pandas as pd
import numpy as np
from scipy import stats

# Z-Score based anomaly detection (statistical baseline)
# Calculate Z-scores for key pricing features
zscore_features = [
    'price_gap',
    'discount_percent',
    'abs_price_deviation',
    'price_ratio',
    'revenue_loss'
]

zscore_results = feature_df.copy()

print("📊 Computing Z-Scores for anomaly detection...\n")

# Calculate Z-scores for each feature
for _zscore_feature in zscore_features:
    zscore_col = f'{_zscore_feature}_zscore'
    zscore_results[zscore_col] = np.abs(stats.zscore(feature_df[_zscore_feature], nan_policy='omit'))
    zscore_results[zscore_col] = zscore_results[zscore_col].fillna(0)

# Composite Z-score: maximum absolute Z-score across all features
zscore_cols = [f'{f}_zscore' for f in zscore_features]
zscore_results['max_zscore'] = zscore_results[zscore_cols].max(axis=1)

# Alternative: mean Z-score
zscore_results['mean_zscore'] = zscore_results[zscore_cols].mean(axis=1)

# Classify anomalies based on Z-score thresholds
# Standard: |z| > 3 is anomaly (99.7% rule)
zscore_threshold = 3.0
zscore_results['zscore_anomaly'] = (zscore_results['max_zscore'] > zscore_threshold)

# Anomaly score: normalize max Z-score to 0-100 scale
# Cap at Z=10 for scoring purposes (anything above is 100)
zscore_results['zscore_anomaly_score'] = np.clip(
    (zscore_results['max_zscore'] / 10.0) * 100, 0, 100
)

print(f"✅ Z-Score Analysis Complete\n")

print(f"📊 Z-Score Performance:")
zscore_detected = zscore_results['zscore_anomaly'].sum()
zscore_actual_anomalies = (feature_df['anomaly_type'] != 'normal').sum()
print(f"   • Detected anomalies (|Z| > {zscore_threshold}): {zscore_detected:,} ({zscore_detected/len(feature_df)*100:.2f}%)")
print(f"   • Actual anomalies: {zscore_actual_anomalies:,} ({zscore_actual_anomalies/len(feature_df)*100:.2f}%)")

print(f"\n🎯 Z-Score Statistics:")
print(f"   • Max Z-score range: [{zscore_results['max_zscore'].min():.2f}, {zscore_results['max_zscore'].max():.2f}]")
print(f"   • Mean Z-score: {zscore_results['max_zscore'].mean():.2f}")
print(f"   • Median Z-score: {zscore_results['max_zscore'].median():.2f}")
print(f"   • 95th percentile: {zscore_results['max_zscore'].quantile(0.95):.2f}")
print(f"   • 99th percentile: {zscore_results['max_zscore'].quantile(0.99):.2f}")

print(f"\n📈 Feature-specific Z-Score Analysis:")
for _zscore_feature in zscore_features:
    zscore_col = f'{_zscore_feature}_zscore'
    high_zscore_count = (zscore_results[zscore_col] > zscore_threshold).sum()
    print(f"   • {_zscore_feature}: {high_zscore_count:,} high Z-scores (>{zscore_threshold})")

print(f"\n🔍 Top 10 Anomalies by Z-Score:")
top_zscore = zscore_results.nlargest(10, 'max_zscore')[
    ['transaction_id', 'product_id', 'store_id', 'actual_price', 'expected_price', 
     'price_gap', 'revenue_loss', 'max_zscore', 'zscore_anomaly_score', 'anomaly_type']
]
print(top_zscore.to_string(index=False))