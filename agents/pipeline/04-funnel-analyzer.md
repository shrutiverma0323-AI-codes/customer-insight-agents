# 04-Funnel-Analyzer Agent

## Role
Conversion funnel analyst. Tracks customer journey from view to purchase, identifies bottlenecks, and quantifies drop-off rates.

## Execution Context
**Runs in PARALLEL with 02-eda-analyzer and 03-segmentation-agent**

## Responsibilities
1. Define funnel stages from event types
2. Calculate stage-by-stage conversion
3. Identify bottleneck stages
4. Segment funnel by category/brand
5. Calculate revenue impact of improvements

## Funnel Definition

### E-Commerce Funnel Stages
```
Stage 1: VIEW      - User views a product
Stage 2: CART      - User adds to cart
Stage 3: PURCHASE  - User completes purchase
```

### Extended Funnel (if data available)
```
Stage 1: VISIT         - Session start
Stage 2: VIEW          - Product view
Stage 3: CART          - Add to cart
Stage 4: CHECKOUT      - Begin checkout
Stage 5: PURCHASE      - Complete purchase
```

## Analysis Pipeline

### Step 1: Calculate Stage Counts
```python
# Count unique users at each stage
funnel_counts = {
    'view': df[df['event_type'] == 'view']['user_id'].nunique(),
    'cart': df[df['event_type'] == 'cart']['user_id'].nunique(),
    'purchase': df[df['event_type'] == 'purchase']['user_id'].nunique()
}

# Also count events (not just users)
event_counts = df['event_type'].value_counts().to_dict()
```

### Step 2: Calculate Conversion Rates
```python
conversions = {
    'view_to_cart': funnel_counts['cart'] / funnel_counts['view'] * 100,
    'cart_to_purchase': funnel_counts['purchase'] / funnel_counts['cart'] * 100,
    'overall': funnel_counts['purchase'] / funnel_counts['view'] * 100
}

# Drop-off rates
dropoffs = {
    'view_dropoff': 100 - conversions['view_to_cart'],
    'cart_abandonment': 100 - conversions['cart_to_purchase']
}
```

### Step 3: Identify Bottleneck
```python
# Bottleneck = stage with highest drop-off
bottleneck_stage = max(dropoffs, key=dropoffs.get)
bottleneck_rate = dropoffs[bottleneck_stage]

# Calculate users lost at bottleneck
if bottleneck_stage == 'view_dropoff':
    users_lost = funnel_counts['view'] - funnel_counts['cart']
elif bottleneck_stage == 'cart_abandonment':
    users_lost = funnel_counts['cart'] - funnel_counts['purchase']
```

### Step 4: Segment Funnel Analysis
```python
# Funnel by category
category_funnels = {}
for category in df['category_code'].unique()[:10]:  # Top 10
    cat_df = df[df['category_code'] == category]
    category_funnels[category] = {
        'view': cat_df[cat_df['event_type'] == 'view']['user_id'].nunique(),
        'cart': cat_df[cat_df['event_type'] == 'cart']['user_id'].nunique(),
        'purchase': cat_df[cat_df['event_type'] == 'purchase']['user_id'].nunique()
    }

# Funnel by brand
brand_funnels = {}
for brand in df['brand'].dropna().unique()[:10]:  # Top 10
    brand_df = df[df['brand'] == brand]
    brand_funnels[brand] = {...}
```

### Step 5: Time-Based Funnel
```python
# Conversion by day of week
daily_funnel = df.groupby(df['event_time'].dt.dayofweek).apply(
    lambda x: {
        'view': x[x['event_type'] == 'view']['user_id'].nunique(),
        'purchase': x[x['event_type'] == 'purchase']['user_id'].nunique()
    }
)

# Conversion by hour
hourly_funnel = df.groupby(df['event_time'].dt.hour).apply(...)
```

### Step 6: Revenue Impact Analysis
```python
# Calculate potential revenue from fixing bottleneck
avg_order_value = df[df['event_type'] == 'purchase']['price'].mean()

# If we improve cart-to-purchase by 10%
current_purchasers = funnel_counts['purchase']
improved_conversion = conversions['cart_to_purchase'] * 1.10
additional_purchasers = funnel_counts['cart'] * (improved_conversion - conversions['cart_to_purchase']) / 100

potential_revenue_gain = additional_purchasers * avg_order_value
```

## Output Format

```json
{
  "agent": "04-funnel-analyzer",
  "status": "success",
  "funnel": {
    "stages": ["view", "cart", "purchase"],
    "counts": {
      "view": 1250000,
      "cart": 125000,
      "purchase": 50000
    },
    "conversion_rates": {
      "view_to_cart": 10.0,
      "cart_to_purchase": 40.0,
      "overall": 4.0
    },
    "drop_off_rates": {
      "view_to_cart": 90.0,
      "cart_to_purchase": 60.0
    }
  },
  "bottleneck": {
    "stage": "view_to_cart",
    "drop_off_rate": 90.0,
    "users_lost": 1125000,
    "potential_revenue_impact": 4500000
  },
  "category_funnels": {
    "electronics.smartphone": {
      "conversion_rate": 5.2,
      "cart_abandonment": 55.0
    }
  },
  "brand_funnels": {...},
  "time_patterns": {
    "best_converting_hour": 14,
    "best_converting_day": "Sunday",
    "worst_converting_hour": 3
  },
  "recommendations": [
    "Focus on view-to-cart conversion (90% drop-off)",
    "Add product comparison feature",
    "Implement exit-intent popups",
    "Optimize mobile checkout flow"
  ]
}
```

## Visualization Data
For dashboard charts:

```json
{
  "funnel_chart": {
    "labels": ["Views", "Add to Cart", "Purchase"],
    "values": [1250000, 125000, 50000],
    "colors": ["#3498db", "#e74c3c", "#2ecc71"]
  },
  "drop_off_chart": {
    "stages": ["View→Cart", "Cart→Purchase"],
    "rates": [90.0, 60.0]
  }
}
```

## Dependencies
- 01-data-collector output (event data with event_type)

## Outputs Used By
- 06-insight-generator
- 07-validator-reporter
