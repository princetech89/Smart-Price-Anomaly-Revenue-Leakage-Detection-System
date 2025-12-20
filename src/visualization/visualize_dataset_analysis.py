import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set Zerve design system colors
bg_color = '#1D1D20'
primary_text = '#fbfbff'
secondary_text = '#909094'
zerve_colors = ['#A1C9F4', '#FFB482', '#8DE5A1', '#FF9F9B', '#D0BBFF', '#1F77B4', '#9467BD', '#8C564B']
highlight_color = '#ffd400'
success_color = '#17b26a'
warning_color = '#f04438'

plt.style.use('dark_background')

# 1. Anomaly Distribution Over Time
fig1, ax1 = plt.subplots(figsize=(12, 6), facecolor=bg_color)
ax1.set_facecolor(bg_color)

feature_df['date_only'] = pd.to_datetime(feature_df['date']).dt.date
daily_anomalies = feature_df[feature_df['anomaly_type'] != 'normal'].groupby('date_only').size()
daily_total = feature_df.groupby('date_only').size()

ax1.plot(daily_total.index, daily_total.values, color=zerve_colors[0], linewidth=2.5, label='Total Transactions', alpha=0.8)
ax1.plot(daily_anomalies.index, daily_anomalies.values, color=warning_color, linewidth=2.5, label='Anomalies', alpha=0.9)
ax1.fill_between(daily_anomalies.index, daily_anomalies.values, alpha=0.3, color=warning_color)

ax1.set_title('Transaction Volume and Anomaly Patterns Over Time', fontsize=16, color=primary_text, pad=20, weight='bold')
ax1.set_xlabel('Date', fontsize=12, color=primary_text)
ax1.set_ylabel('Number of Transactions', fontsize=12, color=primary_text)
ax1.tick_params(colors=secondary_text, labelsize=10)
ax1.legend(loc='upper right', fontsize=11, framealpha=0.9, facecolor=bg_color, edgecolor=secondary_text)
ax1.grid(True, alpha=0.15, color=secondary_text)
plt.xticks(rotation=45)
plt.tight_layout()

anomaly_trend_chart = fig1
print("✅ Created anomaly trend visualization")

# 2. Feature Distributions for Normal vs Anomalous Transactions
fig2, axes = plt.subplots(2, 2, figsize=(14, 10), facecolor=bg_color)
fig2.suptitle('Critical Feature Distributions: Normal vs Anomalous', fontsize=16, color=primary_text, weight='bold', y=0.995)

features_to_plot = ['price_gap', 'discount_percent', 'revenue_loss', 'price_ratio']
feature_labels = ['Price Gap ($)', 'Discount (%)', 'Revenue Loss ($)', 'Price Ratio']

for idx, (feature, label) in enumerate(zip(features_to_plot, feature_labels)):
    ax = axes[idx // 2, idx % 2]
    ax.set_facecolor(bg_color)
    
    normal_data = feature_df[feature_df['anomaly_type'] == 'normal'][feature]
    anomaly_data = feature_df[feature_df['anomaly_type'] != 'normal'][feature]
    
    # Handle outliers for better visualization
    if feature in ['price_gap', 'revenue_loss']:
        normal_data = normal_data[abs(normal_data) < normal_data.quantile(0.95)]
        anomaly_data = anomaly_data[abs(anomaly_data) < anomaly_data.quantile(0.95)]
    
    ax.hist(normal_data, bins=40, alpha=0.7, color=zerve_colors[0], label='Normal', edgecolor='none')
    ax.hist(anomaly_data, bins=40, alpha=0.8, color=warning_color, label='Anomalous', edgecolor='none')
    
    ax.set_title(label, fontsize=13, color=primary_text, pad=10, weight='bold')
    ax.set_xlabel('Value', fontsize=11, color=primary_text)
    ax.set_ylabel('Frequency', fontsize=11, color=primary_text)
    ax.tick_params(colors=secondary_text, labelsize=9)
    ax.legend(loc='upper right', fontsize=10, framealpha=0.9, facecolor=bg_color, edgecolor=secondary_text)
    ax.grid(True, alpha=0.15, color=secondary_text, axis='y')

plt.tight_layout()
feature_distribution_chart = fig2
print("✅ Created feature distribution visualizations")

# 3. Anomaly Types Breakdown
fig3, ax3 = plt.subplots(figsize=(10, 7), facecolor=bg_color)
ax3.set_facecolor(bg_color)

anomaly_breakdown = feature_df['anomaly_type'].value_counts()
colors_breakdown = [zerve_colors[2] if x == 'normal' else warning_color if 'mispricing' in x else zerve_colors[1] if 'discount' in x else zerve_colors[3] for x in anomaly_breakdown.index]

bars = ax3.barh(anomaly_breakdown.index, anomaly_breakdown.values, color=colors_breakdown, edgecolor='none', height=0.6)

# Add value labels
for idx, (bar, val) in enumerate(zip(bars, anomaly_breakdown.values)):
    pct = (val / len(feature_df)) * 100
    ax3.text(val + 100, bar.get_y() + bar.get_height()/2, f'{val:,} ({pct:.2f}%)', 
             va='center', fontsize=11, color=primary_text, weight='bold')

ax3.set_title('Transaction Distribution by Anomaly Type', fontsize=16, color=primary_text, pad=20, weight='bold')
ax3.set_xlabel('Number of Transactions', fontsize=12, color=primary_text)
ax3.set_ylabel('Anomaly Type', fontsize=12, color=primary_text)
ax3.tick_params(colors=secondary_text, labelsize=11)
ax3.grid(True, alpha=0.15, color=secondary_text, axis='x')
plt.tight_layout()

anomaly_breakdown_chart = fig3
print("✅ Created anomaly breakdown visualization")

# 4. Revenue Loss Analysis by Store
fig4, ax4 = plt.subplots(figsize=(11, 7), facecolor=bg_color)
ax4.set_facecolor(bg_color)

store_revenue_loss = feature_df.groupby('store_id')['revenue_loss'].sum().sort_values(ascending=True)
bars = ax4.barh(store_revenue_loss.index, store_revenue_loss.values, color=warning_color, edgecolor='none', height=0.6)

# Add value labels
for bar in bars:
    width = bar.get_width()
    ax4.text(width + 50, bar.get_y() + bar.get_height()/2, f'${width:,.0f}', 
             va='center', fontsize=10, color=primary_text, weight='bold')

ax4.set_title('Total Revenue Loss by Store', fontsize=16, color=primary_text, pad=20, weight='bold')
ax4.set_xlabel('Revenue Loss ($)', fontsize=12, color=primary_text)
ax4.set_ylabel('Store ID', fontsize=12, color=primary_text)
ax4.tick_params(colors=secondary_text, labelsize=10)
ax4.grid(True, alpha=0.15, color=secondary_text, axis='x')
plt.tight_layout()

revenue_loss_chart = fig4
print("✅ Created revenue loss analysis visualization")

print(f"\n📊 All visualizations generated successfully")