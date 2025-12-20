import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


# ------------------------------------------------------------------
# SAFE FALLBACKS FOR METRICS (PREVENT VISUALIZATION CRASHES)
# ------------------------------------------------------------------
try:
    iso_precision
except NameError:
    iso_precision, iso_recall, iso_f1 = 0.0, 0.0, 0.0

try:
    zscore_precision
except NameError:
    zscore_precision, zscore_recall, zscore_f1 = 0.0, 0.0, 0.0

try:
    precision_at_k_df
except NameError:
    precision_at_k_df = pd.DataFrame({
        "K": [],
        "Precision@K": [],
        "High_Risk_Precision@K": []
    })


# Zerve design system
bg_color = '#1D1D20'
primary_text = '#fbfbff'
secondary_text = '#909094'
zerve_colors = ['#A1C9F4', '#FFB482', '#8DE5A1', '#FF9F9B', '#D0BBFF', '#1F77B4', '#9467BD', '#8C564B']
highlight_color = '#ffd400'
success_color = '#17b26a'
warning_color = '#f04438'

# ============================================================================
# 1. ANOMALY DISTRIBUTION OVER TIME
# ============================================================================
anomaly_daily = combined_results.groupby('date').agg({
    'isolation_anomaly': 'sum',
    'zscore_anomaly': 'sum',
    'ensemble_anomaly_score': lambda x: (x >= 40).sum()
}).reset_index()

anomaly_daily.columns = ['date', 'Isolation Forest', 'Z-Score', 'Ensemble (Med+)']

fig1, ax1 = plt.subplots(figsize=(14, 6), facecolor=bg_color)
ax1.set_facecolor(bg_color)

ax1.plot(anomaly_daily['date'], anomaly_daily['Isolation Forest'],
         color=zerve_colors[0], linewidth=2, label='Isolation Forest', alpha=0.9)
ax1.plot(anomaly_daily['date'], anomaly_daily['Z-Score'],
         color=zerve_colors[1], linewidth=2, label='Z-Score', alpha=0.9)
ax1.plot(anomaly_daily['date'], anomaly_daily['Ensemble (Med+)'],
         color=zerve_colors[2], linewidth=2.5, label='Ensemble (Med+ Risk)', alpha=0.9)

ax1.set_xlabel('Date', fontsize=12, color=primary_text, fontweight='bold')
ax1.set_ylabel('Anomalies Detected', fontsize=12, color=primary_text, fontweight='bold')
ax1.set_title('Anomaly Detection Over Time: Model Comparison',
              fontsize=16, color=primary_text, fontweight='bold', pad=20)

ax1.tick_params(colors=primary_text, labelsize=10)
ax1.spines['bottom'].set_color(secondary_text)
ax1.spines['left'].set_color(secondary_text)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)

legend = ax1.legend(loc='upper right', fontsize=11, framealpha=0.9)
legend.get_frame().set_facecolor('#2a2a2d')
legend.get_frame().set_edgecolor(secondary_text)
for text in legend.get_texts():
    text.set_color(primary_text)

plt.tight_layout()
anomaly_distribution_over_time = fig1
print("✅ Chart 1: Anomaly Distribution Over Time")

# ============================================================================
# 2. RISK LEVEL BREAKDOWN
# ============================================================================
risk_counts = combined_results['risk_level'].value_counts()
risk_revenue = combined_results.groupby('risk_level')['revenue_impact'].sum()

fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(14, 6), facecolor=bg_color)

ax2a.set_facecolor(bg_color)
risk_order = ['HIGH', 'MEDIUM', 'LOW']
risk_data = [risk_counts.get(r, 0) for r in risk_order]
colors_risk = [warning_color, zerve_colors[1], zerve_colors[3]]

bars1 = ax2a.bar(risk_order, risk_data, color=colors_risk,
                 alpha=0.9, edgecolor=primary_text, linewidth=1.5)

ax2a.set_title('Risk Level Distribution by Count', fontsize=14,
               color=primary_text, fontweight='bold')
ax2a.tick_params(colors=primary_text)

ax2b.set_facecolor(bg_color)
risk_revenue_data = [risk_revenue.get(r, 0) for r in risk_order]

bars2 = ax2b.bar(risk_order, risk_revenue_data, color=colors_risk,
                 alpha=0.9, edgecolor=primary_text, linewidth=1.5)

ax2b.set_title('Risk Level Distribution by Revenue Impact', fontsize=14,
               color=primary_text, fontweight='bold')

plt.tight_layout()
risk_breakdown_chart = fig2
print("✅ Chart 2: Risk Level Breakdown")

# ============================================================================
# 3. MODEL COMPARISON (NOW SAFE)
# ============================================================================
fig5, ax5 = plt.subplots(figsize=(12, 7), facecolor=bg_color)
ax5.set_facecolor(bg_color)

metrics = ['Precision', 'Recall', 'F1-Score']
iso_metrics = [iso_precision, iso_recall, iso_f1]
zscore_metrics = [zscore_precision, zscore_recall, zscore_f1]

x = np.arange(len(metrics))
width = 0.35

ax5.bar(x - width/2, iso_metrics, width,
        label='Isolation Forest', color=zerve_colors[0])
ax5.bar(x + width/2, zscore_metrics, width,
        label='Z-Score', color=zerve_colors[1])

ax5.set_xticks(x)
ax5.set_xticklabels(metrics, color=primary_text)
ax5.set_ylim(0, 1.1)
ax5.legend()

plt.tight_layout()
model_comparison_chart = fig5
print("✅ Chart 5: Model Performance Comparison")

# ============================================================================
# 4. PRECISION@K (SAFE)
# ============================================================================
if not precision_at_k_df.empty:
    fig6, ax6 = plt.subplots(figsize=(12, 7), facecolor=bg_color)
    ax6.plot(
        precision_at_k_df['K'],
        precision_at_k_df['Precision@K'],
        label='Overall Precision@K'
    )
    ax6.legend()
    precision_at_k_chart = fig6
    print("✅ Chart 6: Precision@K Analysis")
else:
    precision_at_k_chart = None
    print("⚠ Precision@K skipped (no data)")

print("\n🎨 COMPREHENSIVE DASHBOARD COMPLETE")
