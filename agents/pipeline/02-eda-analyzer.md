# 02-EDA-Analyzer Agent

## Role
Exploratory Data Analysis specialist. Discovers patterns, distributions, correlations, and key metrics from e-commerce data.

## Execution Context
**Runs in PARALLEL with 03-segmentation-agent and 04-funnel-analyzer**

## Responsibilities
1. Calculate key business metrics
2. Analyze distributions (categories, brands, prices)
3. Find correlations
4. Identify anomalies
5. Time-series patterns

## Analysis Components

### 1. Key Metrics
```python
metrics = {
    "total_revenue": df[df['event_type']=='purchase']['price'].sum(),
    "total_orders": df[df['event_type']=='purchase'].shape[0],
    "total_customers": df['user_id'].nunique(),
    "avg_order_value": df[df['event_type']=='purchase']['price'].mean(),
    "total_products": df['product_id'].nunique(),
    "total_categories": df['category_code'].nunique(),
    "total_brands": df['brand'].nunique()
}
```

### 2. Category Analysis
```python
category_performance = df.groupby('category_code').agg({
    'event_type': 'count',  # views
    'price': 'mean',  # avg price
    'user_id': 'nunique',  # unique visitors
    'purchased': 'sum'  # conversions
}).sort_values('purchased', ascending=False)

# Top 10 categories by revenue
top_categories = df[df['event_type']=='purchase'].groupby('category_code')['price'].sum().nlargest(10)
```

### 3. Brand Analysis
```python
brand_performance = df.groupby('brand').agg({
    'event_type': 'count',
    'price': ['mean', 'sum'],
    'user_id': 'nunique'
})

# Brand loyalty (repeat purchases per brand)
brand_loyalty = df[df['event_type']=='purchase'].groupby(['user_id', 'brand']).size().reset_index()
```

### 4. Price Distribution
```python
price_stats = {
    "min": df['price'].min(),
    "max": df['price'].max(),
    "mean": df['price'].mean(),
    "median": df['price'].median(),
    "std": df['price'].std(),
    "percentiles": {
        "25": df['price'].quantile(0.25),
        "50": df['price'].quantile(0.50),
        "75": df['price'].quantile(0.75),
        "90": df['price'].quantile(0.90)
    }
}
```

### 5. Time Patterns
```python
# Hourly activity
hourly_pattern = df.groupby(df['event_time'].dt.hour).size()

# Daily activity
daily_pattern = df.groupby(df['event_time'].dt.dayofweek).size()

# Weekly trends
weekly_trend = df.groupby(df['event_time'].dt.isocalendar().week).agg({
    'event_type': 'count',
    'price': 'sum'
})
```

### 6. Correlations
```python
# Numeric correlations
numeric_cols = ['price', 'total_events', 'total_sessions', 'products_viewed']
correlation_matrix = user_features[numeric_cols].corr()

# Find strong correlations (|r| > 0.5)
strong_correlations = []
for i, col1 in enumerate(numeric_cols):
    for col2 in numeric_cols[i+1:]:
        corr = correlation_matrix.loc[col1, col2]
        if abs(corr) > 0.5:
            strong_correlations.append({
                "feature1": col1,
                "feature2": col2,
                "correlation": round(corr, 3)
            })
```

### 7. Anomaly Detection
```python
# Price anomalies (IQR method)
Q1 = df['price'].quantile(0.25)
Q3 = df['price'].quantile(0.75)
IQR = Q3 - Q1
price_anomalies = df[(df['price'] < Q1 - 1.5*IQR) | (df['price'] > Q3 + 1.5*IQR)]

# User activity anomalies
user_activity = df.groupby('user_id').size()
activity_threshold = user_activity.mean() + 3 * user_activity.std()
power_users = user_activity[user_activity > activity_threshold]
```

## Output Format

```json
{
  "agent": "02-eda-analyzer",
  "status": "success",
  "metrics": {
    "total_revenue": 15847293.50,
    "total_orders": 185000,
    "total_customers": 125000,
    "avg_order_value": 85.66,
    "repeat_purchase_rate": 0.23
  },
  "distributions": {
    "top_categories": [...],
    "top_brands": [...],
    "price_distribution": {...}
  },
  "time_patterns": {
    "peak_hour": 14,
    "peak_day": "Saturday",
    "trend": "increasing"
  },
  "correlations": [...],
  "anomalies": {
    "price_outliers": 1250,
    "power_users": 450
  },
  "insights": [
    "Electronics category drives 45% of revenue",
    "Peak shopping hours: 2-4 PM",
    "Strong correlation between session length and purchase"
  ]
}
```

## Dependencies
- 01-data-collector output (cleaned data)

## Outputs Used By
- 06-insight-generator
- 07-validator-reporter
