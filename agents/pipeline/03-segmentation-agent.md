# 03-Segmentation-Agent

## Role
Customer segmentation specialist using K-Means clustering. Identifies distinct customer groups based on behavior patterns.

## Execution Context
**Runs in PARALLEL with 02-eda-analyzer and 04-funnel-analyzer**

## Responsibilities
1. Prepare features for clustering
2. Determine optimal number of clusters
3. Run K-Means clustering
4. Profile each segment
5. Generate segment-specific recommendations

## Clustering Pipeline

### Step 1: Feature Engineering
```python
# Create RFM-like features from event data
user_features = df.groupby('user_id').agg({
    # Recency: days since last activity
    'event_time': lambda x: (df['event_time'].max() - x.max()).days,

    # Frequency: number of sessions
    'user_session': 'nunique',

    # Monetary: total spend
    'price': lambda x: x[df.loc[x.index, 'event_type'] == 'purchase'].sum(),

    # Engagement: events per session
    'event_type': 'count',

    # Breadth: categories explored
    'category_code': 'nunique',

    # Intent: cart additions
    'added_to_cart': 'sum'
}).rename(columns={
    'event_time': 'recency_days',
    'user_session': 'total_sessions',
    'price': 'total_spend',
    'event_type': 'total_events',
    'category_code': 'categories_explored',
    'added_to_cart': 'cart_additions'
})
```

### Step 2: Feature Scaling
```python
from sklearn.preprocessing import StandardScaler

features_for_clustering = [
    'recency_days', 'total_sessions', 'total_spend',
    'total_events', 'categories_explored', 'cart_additions'
]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(user_features[features_for_clustering])
```

### Step 3: Optimal K Selection
```python
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Test k from 2 to 8
k_range = range(2, 9)
silhouette_scores = []
inertias = []

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    silhouette_scores.append(silhouette_score(X_scaled, labels))
    inertias.append(kmeans.inertia_)

# Select k with best silhouette score
optimal_k = k_range[np.argmax(silhouette_scores)]
```

### Step 4: Run Clustering
```python
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
user_features['cluster'] = kmeans.fit_predict(X_scaled)

# Calculate cluster quality
final_silhouette = silhouette_score(X_scaled, user_features['cluster'])
```

### Step 5: Profile Segments
```python
segment_profiles = user_features.groupby('cluster').agg({
    'recency_days': 'mean',
    'total_sessions': 'mean',
    'total_spend': ['mean', 'sum'],
    'total_events': 'mean',
    'categories_explored': 'mean',
    'cart_additions': 'mean',
    'user_id': 'count'  # segment size
})

# Calculate conversion rate per segment
segment_conversion = df.groupby(['user_id', 'cluster'])['purchased'].any().groupby('cluster').mean()
```

### Step 6: Label Segments
Based on profile characteristics, assign meaningful labels:

```python
def label_segment(profile):
    if profile['total_spend_mean'] > high_spend_threshold and profile['recency_days'] < 30:
        return "Champions"
    elif profile['total_spend_mean'] > medium_spend_threshold and profile['total_sessions'] > 5:
        return "Loyal Customers"
    elif profile['cart_additions'] > 3 and profile['total_spend_mean'] < low_spend_threshold:
        return "Window Shoppers"
    elif profile['recency_days'] > 60:
        return "At Risk"
    else:
        return "New/Occasional"
```

## Segment Definitions

| Segment | Characteristics | Size | Value |
|---------|-----------------|------|-------|
| **Champions** | High spend, frequent, recent | ~10% | Highest |
| **Loyal Customers** | Regular buyers, multiple sessions | ~25% | High |
| **Window Shoppers** | High engagement, low conversion | ~30% | Medium |
| **At Risk** | Previously active, now dormant | ~20% | At risk |
| **New/Occasional** | Single session or very few events | ~15% | Low |

## Output Format

```json
{
  "agent": "03-segmentation-agent",
  "status": "success",
  "optimal_k": 4,
  "silhouette_score": 0.42,
  "segments": [
    {
      "id": 0,
      "label": "Champions",
      "size": 12500,
      "percentage": 10.0,
      "profile": {
        "avg_spend": 450.00,
        "avg_sessions": 12,
        "avg_recency": 5,
        "conversion_rate": 0.65
      },
      "recommendations": [
        "VIP loyalty program",
        "Early access to sales",
        "Personalized recommendations"
      ]
    },
    {
      "id": 1,
      "label": "Loyal Customers",
      "size": 31250,
      "percentage": 25.0,
      "profile": {...},
      "recommendations": [...]
    }
  ],
  "cluster_centers": [...],
  "feature_importance": {
    "total_spend": 0.35,
    "recency_days": 0.25,
    "total_sessions": 0.20,
    "cart_additions": 0.15,
    "categories_explored": 0.05
  }
}
```

## Dependencies
- 01-data-collector output (user_features)

## Outputs Used By
- 05-churn-predictor
- 06-insight-generator
- 07-validator-reporter
