import pandas as pd
import numpy as np

# Merge results from both models
combined_results = isolation_results.merge(
    zscore_results[['transaction_id', 'max_zscore', 'zscore_anomaly', 'zscore_anomaly_score']],
    on='transaction_id',
    how='left'
)

# Create ensemble anomaly score (weighted average of both models)
# Isolation Forest is primary (70%), Z-Score is secondary (30%)
combined_results['ensemble_anomaly_score'] = (
    0.7 * combined_results['isolation_anomaly_score'] + 
    0.3 * combined_results['zscore_anomaly_score']
)

# Risk Level Classification based on ensemble score
def classify_risk_level(score):
    if score >= 70:
        return 'HIGH'
    elif score >= 40:
        return 'MEDIUM'
    else:
        return 'LOW'

combined_results['risk_level'] = combined_results['ensemble_anomaly_score'].apply(classify_risk_level)

# Calculate revenue impact per anomaly
# For underpricing: revenue_loss already calculated
# For overpricing: potential lost sales (estimated conservatively)
# Assume 20% of customers don't purchase when overcharged significantly
combined_results['revenue_impact'] = combined_results.apply(
    lambda row: row['revenue_loss'] if row['revenue_loss'] > 0 
    else abs(row['price_gap'] * row['quantity']) * 0.2,  # Lost sale impact
    axis=1
)

print("✅ Risk Classification & Financial Impact Analysis Complete\n")

print("=" * 80)
print("📊 ENSEMBLE MODEL PERFORMANCE")
print("=" * 80)

# Detection statistics
isolation_detected = combined_results['isolation_anomaly'].sum()
zscore_detected = combined_results['zscore_anomaly'].sum()
high_risk = (combined_results['risk_level'] == 'HIGH').sum()
medium_risk = (combined_results['risk_level'] == 'MEDIUM').sum()
low_risk = (combined_results['risk_level'] == 'LOW').sum()

print(f"\n🎯 Detection Summary:")
print(f"   • Isolation Forest detected: {isolation_detected:,} anomalies ({isolation_detected/len(combined_results)*100:.2f}%)")
print(f"   • Z-Score detected: {zscore_detected:,} anomalies ({zscore_detected/len(combined_results)*100:.2f}%)")
print(f"   • Both models agreed: {(combined_results['isolation_anomaly'] & combined_results['zscore_anomaly']).sum():,} transactions")

print(f"\n🚦 Risk Level Distribution:")
print(f"   • HIGH risk: {high_risk:,} transactions ({high_risk/len(combined_results)*100:.2f}%)")
print(f"   • MEDIUM risk: {medium_risk:,} transactions ({medium_risk/len(combined_results)*100:.2f}%)")
print(f"   • LOW risk: {low_risk:,} transactions ({low_risk/len(combined_results)*100:.2f}%)")

print(f"\n💰 Financial Impact Analysis:")
total_impact = combined_results['revenue_impact'].sum()
high_risk_impact = combined_results[combined_results['risk_level'] == 'HIGH']['revenue_impact'].sum()
medium_risk_impact = combined_results[combined_results['risk_level'] == 'MEDIUM']['revenue_impact'].sum()
low_risk_impact = combined_results[combined_results['risk_level'] == 'LOW']['revenue_impact'].sum()

print(f"   • Total revenue impact: ${total_impact:,.2f}")
print(f"   • HIGH risk impact: ${high_risk_impact:,.2f} ({high_risk_impact/total_impact*100:.1f}%)")
print(f"   • MEDIUM risk impact: ${medium_risk_impact:,.2f} ({medium_risk_impact/total_impact*100:.1f}%)")
print(f"   • LOW risk impact: ${low_risk_impact:,.2f} ({low_risk_impact/total_impact*100:.1f}%)")

print(f"\n📈 Anomaly Type Breakdown by Risk Level:")
risk_anomaly_breakdown = combined_results.groupby(['risk_level', 'anomaly_type']).size().unstack(fill_value=0)
print(risk_anomaly_breakdown)

print("\n" + "=" * 80)
print("🔥 TOP 15 HIGH-RISK ANOMALIES (Ranked by Ensemble Score)")
print("=" * 80)
top_anomalies = combined_results.nlargest(15, 'ensemble_anomaly_score')[
    ['transaction_id', 'date', 'product_id', 'store_id', 'actual_price', 'expected_price', 
     'price_gap', 'quantity', 'revenue_impact', 'ensemble_anomaly_score', 'risk_level', 'anomaly_type']
]
print(top_anomalies.to_string(index=False))

print("\n" + "=" * 80)
print("💡 MODEL INSIGHTS")
print("=" * 80)
print(f"✓ Isolation Forest: Effective at detecting complex multivariate anomalies")
print(f"✓ Z-Score: Conservative baseline, catches extreme statistical outliers")
print(f"✓ Ensemble approach: Balances sensitivity and specificity")
print(f"✓ Risk levels enable prioritized investigation and remediation")
print(f"✓ Financial impact quantifies business value of anomaly detection")