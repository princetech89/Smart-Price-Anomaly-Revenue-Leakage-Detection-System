import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def get_dashboard_metrics(request_data=None):
    """
    Dashboard KPI aggregation API endpoint
    
    Request JSON (optional filters):
    {
        "date_from": "2024-06-01",
        "date_to": "2024-06-30",
        "store_ids": ["S001", "S002"],
        "product_ids": ["P001", "P002"],
        "risk_level": "HIGH"
    }
    
    Response JSON:
    {
        "period": {"from": "2024-06-01", "to": "2024-06-30"},
        "kpis": {
            "total_transactions": 10500,
            "total_anomalies": 735,
            "anomaly_rate": 7.0,
            "high_risk_count": 249,
            "medium_risk_count": 312,
            "low_risk_count": 174,
            "total_revenue_impact": 55190.06,
            "avg_anomaly_score": 56.8
        },
        "by_risk_level": {...},
        "by_anomaly_type": {...},
        "by_store": [...],
        "by_product": [...],
        "temporal_trends": {...}
    }
    """
    
    # Use the combined_results from training/validation
    df_metrics = combined_results.copy()
    
    # Apply filters if provided
    if request_data:
        # Date range filter
        if 'date_from' in request_data:
            date_from = pd.to_datetime(request_data['date_from'])
            df_metrics = df_metrics[df_metrics['date'] >= date_from]
        
        if 'date_to' in request_data:
            date_to = pd.to_datetime(request_data['date_to'])
            df_metrics = df_metrics[df_metrics['date'] <= date_to]
        
        # Store filter
        if 'store_ids' in request_data and len(request_data['store_ids']) > 0:
            df_metrics = df_metrics[df_metrics['store_id'].isin(request_data['store_ids'])]
        
        # Product filter
        if 'product_ids' in request_data and len(request_data['product_ids']) > 0:
            df_metrics = df_metrics[df_metrics['product_id'].isin(request_data['product_ids'])]
        
        # Risk level filter
        if 'risk_level' in request_data:
            df_metrics = df_metrics[df_metrics['risk_level'] == request_data['risk_level']]
    
    # Calculate KPIs
    total_transactions = len(df_metrics)
    anomalies_df = df_metrics[df_metrics['isolation_anomaly']]
    total_anomalies = len(anomalies_df)
    anomaly_rate = (total_anomalies / total_transactions * 100) if total_transactions > 0 else 0
    
    high_risk_count = len(df_metrics[df_metrics['risk_level'] == 'HIGH'])
    medium_risk_count = len(df_metrics[df_metrics['risk_level'] == 'MEDIUM'])
    low_risk_count = len(df_metrics[df_metrics['risk_level'] == 'LOW'])
    
    total_revenue_impact = df_metrics['revenue_impact'].sum()
    avg_anomaly_score = anomalies_df['isolation_anomaly_score'].mean() if total_anomalies > 0 else 0
    
    # Risk level breakdown
    by_risk_level = {}
    for risk in ['HIGH', 'MEDIUM', 'LOW']:
        risk_df = df_metrics[df_metrics['risk_level'] == risk]
        by_risk_level[risk] = {
            "count": len(risk_df),
            "percentage": round(len(risk_df) / total_transactions * 100, 2) if total_transactions > 0 else 0,
            "revenue_impact": round(float(risk_df['revenue_impact'].sum()), 2),
            "avg_anomaly_score": round(float(risk_df['isolation_anomaly_score'].mean()), 2) if len(risk_df) > 0 else 0
        }
    
    # Anomaly type breakdown
    by_anomaly_type = {}
    for atype in df_metrics['anomaly_type'].unique():
        atype_df = df_metrics[df_metrics['anomaly_type'] == atype]
        by_anomaly_type[atype] = {
            "count": len(atype_df),
            "percentage": round(len(atype_df) / total_transactions * 100, 2) if total_transactions > 0 else 0
        }
    
    # By store
    by_store = []
    store_stats = df_metrics.groupby('store_id').agg({
        'transaction_id': 'count',
        'isolation_anomaly': 'sum',
        'revenue_impact': 'sum',
        'isolation_anomaly_score': 'mean'
    }).reset_index()
    store_stats.columns = ['store_id', 'total_txns', 'anomalies', 'revenue_impact', 'avg_score']
    store_stats = store_stats.sort_values('revenue_impact', ascending=False).head(10)
    
    for _, row in store_stats.iterrows():
        by_store.append({
            "store_id": str(row['store_id']),
            "total_transactions": int(row['total_txns']),
            "anomalies": int(row['anomalies']),
            "anomaly_rate": round(row['anomalies'] / row['total_txns'] * 100, 2),
            "revenue_impact": round(float(row['revenue_impact']), 2),
            "avg_anomaly_score": round(float(row['avg_score']), 2)
        })
    
    # By product
    by_product = []
    product_stats = df_metrics.groupby('product_id').agg({
        'transaction_id': 'count',
        'isolation_anomaly': 'sum',
        'revenue_impact': 'sum',
        'isolation_anomaly_score': 'mean'
    }).reset_index()
    product_stats.columns = ['product_id', 'total_txns', 'anomalies', 'revenue_impact', 'avg_score']
    product_stats = product_stats.sort_values('revenue_impact', ascending=False).head(10)
    
    for _, row in product_stats.iterrows():
        by_product.append({
            "product_id": str(row['product_id']),
            "total_transactions": int(row['total_txns']),
            "anomalies": int(row['anomalies']),
            "anomaly_rate": round(row['anomalies'] / row['total_txns'] * 100, 2),
            "revenue_impact": round(float(row['revenue_impact']), 2),
            "avg_anomaly_score": round(float(row['avg_score']), 2)
        })
    
    # Temporal trends
    temporal_daily = df_metrics.groupby(df_metrics['date'].dt.date).agg({
        'transaction_id': 'count',
        'isolation_anomaly': 'sum',
        'revenue_impact': 'sum'
    }).reset_index()
    temporal_daily.columns = ['date', 'transactions', 'anomalies', 'revenue_impact']
    
    temporal_trends = {
        "daily_avg_transactions": round(float(temporal_daily['transactions'].mean()), 2),
        "daily_avg_anomalies": round(float(temporal_daily['anomalies'].mean()), 2),
        "daily_avg_revenue_impact": round(float(temporal_daily['revenue_impact'].mean()), 2),
        "peak_anomaly_day": str(temporal_daily.loc[temporal_daily['anomalies'].idxmax(), 'date']) if len(temporal_daily) > 0 else None,
        "peak_anomaly_count": int(temporal_daily['anomalies'].max()) if len(temporal_daily) > 0 else 0
    }
    
    # Build response
    response = {
        "period": {
            "from": str(df_metrics['date'].min().date()) if len(df_metrics) > 0 else None,
            "to": str(df_metrics['date'].max().date()) if len(df_metrics) > 0 else None
        },
        "kpis": {
            "total_transactions": total_transactions,
            "total_anomalies": total_anomalies,
            "anomaly_rate": round(anomaly_rate, 2),
            "high_risk_count": high_risk_count,
            "medium_risk_count": medium_risk_count,
            "low_risk_count": low_risk_count,
            "total_revenue_impact": round(float(total_revenue_impact), 2),
            "avg_anomaly_score": round(float(avg_anomaly_score), 2)
        },
        "by_risk_level": by_risk_level,
        "by_anomaly_type": by_anomaly_type,
        "by_store": by_store,
        "by_product": by_product,
        "temporal_trends": temporal_trends,
        "status": "success"
    }
    
    return response


# Test dashboard metrics API
print("✅ /dashboard-metrics API Endpoint Created\n")
print("=" * 80)
print("🧪 TESTING DASHBOARD METRICS API")
print("=" * 80)

# Test 1: All data (no filters)
print("\n🔹 Test 1: Dashboard Metrics - All Data")
response_all = get_dashboard_metrics()

print(f"\n📊 OVERALL KPIs:")
print(f"   • Total transactions: {response_all['kpis']['total_transactions']:,}")
print(f"   • Total anomalies: {response_all['kpis']['total_anomalies']:,} ({response_all['kpis']['anomaly_rate']}%)")
print(f"   • HIGH risk: {response_all['kpis']['high_risk_count']:,}")
print(f"   • MEDIUM risk: {response_all['kpis']['medium_risk_count']:,}")
print(f"   • LOW risk: {response_all['kpis']['low_risk_count']:,}")
print(f"   • Total revenue impact: ${response_all['kpis']['total_revenue_impact']:,.2f}")
print(f"   • Avg anomaly score: {response_all['kpis']['avg_anomaly_score']:.2f}")

print(f"\n🚦 Risk Level Breakdown:")
for risk_level, stats in response_all['by_risk_level'].items():
    print(f"   • {risk_level}: {stats['count']} ({stats['percentage']}%), Impact: ${stats['revenue_impact']:,.2f}")

print(f"\n🏪 Top 5 Stores by Revenue Impact:")
for store in response_all['by_store'][:5]:
    print(f"   • {store['store_id']}: {store['anomalies']} anomalies, Impact: ${store['revenue_impact']:,.2f}")

print(f"\n📦 Top 5 Products by Revenue Impact:")
for product in response_all['by_product'][:5]:
    print(f"   • {product['product_id']}: {product['anomalies']} anomalies, Impact: ${product['revenue_impact']:,.2f}")

print(f"\n📈 Temporal Trends:")
print(f"   • Daily avg transactions: {response_all['temporal_trends']['daily_avg_transactions']:.2f}")
print(f"   • Daily avg anomalies: {response_all['temporal_trends']['daily_avg_anomalies']:.2f}")
print(f"   • Peak anomaly day: {response_all['temporal_trends']['peak_anomaly_day']} ({response_all['temporal_trends']['peak_anomaly_count']} anomalies)")

# Test 2: Filtered by HIGH risk only
print("\n\n🔹 Test 2: Dashboard Metrics - HIGH Risk Only")
response_high_risk = get_dashboard_metrics({"risk_level": "HIGH"})
print(f"\n📊 HIGH RISK KPIs:")
print(f"   • Total HIGH risk: {response_high_risk['kpis']['total_transactions']:,}")
print(f"   • Revenue impact: ${response_high_risk['kpis']['total_revenue_impact']:,.2f}")
print(f"   • Avg anomaly score: {response_high_risk['kpis']['avg_anomaly_score']:.2f}")

# Test 3: Filtered by specific stores
print("\n\n🔹 Test 3: Dashboard Metrics - Specific Stores (S001, S002)")
response_stores = get_dashboard_metrics({"store_ids": ["S001", "S002"]})
print(f"\n📊 Stores S001 & S002 KPIs:")
print(f"   • Total transactions: {response_stores['kpis']['total_transactions']:,}")
print(f"   • Total anomalies: {response_stores['kpis']['total_anomalies']:,} ({response_stores['kpis']['anomaly_rate']}%)")
print(f"   • Revenue impact: ${response_stores['kpis']['total_revenue_impact']:,.2f}")

print("\n" + "=" * 80)
print("✅ Dashboard metrics API tested successfully")
print("=" * 80)