import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Set seed for reproducibility
np.random.seed(42)

# Configuration
n_transactions = 10500
n_products = 50
n_stores = 10
date_range_days = 180

# Generate base product and store data
product_ids = [f'PROD_{i:04d}' for i in range(1, n_products + 1)]
store_ids = [f'STORE_{i:02d}' for i in range(1, n_stores + 1)]

# Define realistic base prices for products (different price tiers)
base_prices = np.random.choice([9.99, 14.99, 19.99, 29.99, 49.99, 99.99, 149.99], size=n_products)
product_base_prices = dict(zip(product_ids, base_prices))

# Generate transaction dates with temporal patterns
start_date = datetime(2024, 1, 1)
dates = [start_date + timedelta(days=np.random.randint(0, date_range_days)) for _ in range(n_transactions)]

# Initialize transaction data
transactions = []

for i in range(n_transactions):
    product_id = np.random.choice(product_ids)
    store_id = np.random.choice(store_ids)
    date = dates[i]
    base_price = product_base_prices[product_id]
    
    # Normal pricing (93% of transactions)
    if np.random.random() < 0.93:
        # Legitimate pricing variations (seasonal sales, promotions)
        variation = np.random.normal(0, 0.05)  # 5% standard deviation
        actual_price = base_price * (1 + variation)
        expected_price = base_price
        anomaly_type = 'normal'
    
    # Accidental mispricing (2% of transactions)
    elif np.random.random() < 0.65:  # 0.65 * 0.07 ≈ 4.5% total
        # Decimal point errors, missing digits, extra zeros
        error_types = ['decimal', 'missing_digit', 'extra_zero']
        error = np.random.choice(error_types)
        if error == 'decimal':
            actual_price = base_price / 10  # $49.99 -> $4.99
        elif error == 'missing_digit':
            actual_price = base_price * 0.1  # $49.99 -> $4.99
        else:
            actual_price = base_price * 10  # $49.99 -> $499.90
        expected_price = base_price
        anomaly_type = 'accidental_mispricing'
    
    # Unauthorized discounts (1.5% of transactions)
    elif np.random.random() < 0.55:  # 0.55 * 0.035 ≈ 1.9% total
        # Employee giving excessive discounts
        discount = np.random.uniform(0.40, 0.80)  # 40-80% off
        actual_price = base_price * (1 - discount)
        expected_price = base_price
        anomaly_type = 'unauthorized_discount'
    
    # System errors (1% of transactions)
    else:
        # System glitches causing random price errors
        if np.random.random() < 0.5:
            actual_price = np.random.uniform(0.01, base_price * 0.3)  # Very low price
        else:
            actual_price = np.random.uniform(base_price * 1.5, base_price * 3)  # Inflated price
        expected_price = base_price
        anomaly_type = 'system_error'
    
    # Ensure prices are realistic (min $0.01)
    actual_price = max(0.01, round(actual_price, 2))
    expected_price = round(expected_price, 2)
    
    # Calculate quantity (most transactions are single item)
    quantity = np.random.choice([1, 1, 1, 1, 2, 3], p=[0.7, 0.1, 0.1, 0.05, 0.025, 0.025])
    
    transactions.append({
        'transaction_id': f'TXN_{i+1:06d}',
        'date': date,
        'product_id': product_id,
        'store_id': store_id,
        'quantity': quantity,
        'actual_price': actual_price,
        'expected_price': expected_price,
        'anomaly_type': anomaly_type
    })

# Create DataFrame
retail_data = pd.DataFrame(transactions)

# Sort by date for temporal analysis
retail_data = retail_data.sort_values('date').reset_index(drop=True)

print(f"✅ Generated {len(retail_data):,} synthetic retail transactions")
print(f"\n📊 Dataset Overview:")
print(f"   • Date range: {retail_data['date'].min().date()} to {retail_data['date'].max().date()}")
print(f"   • Products: {retail_data['product_id'].nunique()}")
print(f"   • Stores: {retail_data['store_id'].nunique()}")
print(f"\n🎯 Anomaly Distribution:")
anomaly_counts = retail_data['anomaly_type'].value_counts()
for atype, count in anomaly_counts.items():
    pct = (count / len(retail_data)) * 100
    print(f"   • {atype}: {count:,} ({pct:.2f}%)")

# Show sample data
print(f"\n📋 Sample Transactions:")
print(retail_data.head(10).to_string(index=False))