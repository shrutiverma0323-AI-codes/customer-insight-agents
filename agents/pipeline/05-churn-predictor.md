# 05-Churn-Predictor Agent

## Role
Churn prediction specialist. Identifies customers at risk of churning using machine learning and provides actionable intervention recommendations.

## Execution Context
**Runs SEQUENTIALLY after Phase 2 (needs segmentation results)**

## Responsibilities
1. Define churn based on business rules
2. Engineer predictive features
3. Train Random Forest classifier
4. Score all customers for churn risk
5. Identify key churn drivers
6. Generate retention recommendations

## Churn Definition

### E-Commerce Churn Rules
```python
# Customer is "churned" if:
# - No purchase in last 60 days AND
# - No view in last 30 days AND
# - Previously had at least 1 purchase

def define_churn(user_features, reference_date):
    user_features['days_since_purchase'] = (reference_date - user_features['last_purchase_date']).dt.days
    user_features['days_since_activity'] = (reference_date - user_features['last_activity_date']).dt.days

    user_features['is_churned'] = (
        (user_features['days_since_purchase'] > 60) &
        (user_features['days_since_activity'] > 30) &
        (user_features['total_purchases'] > 0)
    ).astype(int)

    return user_features
```

## Prediction Pipeline

### Step 1: Feature Engineering
```python
churn_features = user_features[[
    # Recency
    'days_since_purchase',
    'days_since_activity',

    # Frequency
    'total_sessions',
    'total_events',
    'avg_session_duration',

    # Monetary
    'total_spend',
    'avg_order_value',

    # Engagement
    'categories_explored',
    'products_viewed',
    'cart_additions',

    # Conversion
    'purchase_rate',
    'cart_abandonment_rate',

    # Segment (from 03-segmentation-agent)
    'segment_id'
]]
```

### Step 2: Handle Class Imbalance
```python
from sklearn.utils import class_weight

# Calculate class weights
weights = class_weight.compute_class_weight(
    'balanced',
    classes=np.unique(y_train),
    y=y_train
)
class_weights = dict(zip(np.unique(y_train), weights))

# Or use SMOTE for oversampling
from imblearn.over_sampling import SMOTE
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
```

### Step 3: Train Model
```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score

X = churn_features.drop('is_churned', axis=1)
y = churn_features['is_churned']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    class_weight='balanced',
    random_state=42
)

model.fit(X_train, y_train)

# Cross-validation
cv_scores = cross_val_score(model, X, y, cv=5, scoring='f1')
```

### Step 4: Evaluate Model
```python
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# Metrics
accuracy = model.score(X_test, y_test)
auc_roc = roc_auc_score(y_test, y_prob)
report = classification_report(y_test, y_pred, output_dict=True)
conf_matrix = confusion_matrix(y_test, y_pred)
```

### Step 5: Feature Importance
```python
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

# Top churn drivers
top_drivers = feature_importance.head(5).to_dict('records')
```

### Step 6: Risk Scoring
```python
# Score all customers
all_churn_proba = model.predict_proba(X)[:, 1]
user_features['churn_risk_score'] = all_churn_proba

# Risk levels
user_features['risk_level'] = pd.cut(
    user_features['churn_risk_score'],
    bins=[0, 0.3, 0.6, 1.0],
    labels=['Low', 'Medium', 'High']
)

# High-risk summary
high_risk = user_features[user_features['risk_level'] == 'High']
high_risk_count = len(high_risk)
high_risk_revenue_at_stake = high_risk['total_spend'].sum() * 0.5  # Assume 50% annual revenue at risk
```

### Step 7: Segment-Based Churn Analysis
```python
# Using segments from 03-segmentation-agent
segment_churn = user_features.groupby('segment_label').agg({
    'is_churned': 'mean',
    'churn_risk_score': 'mean',
    'user_id': 'count'
}).rename(columns={
    'is_churned': 'churn_rate',
    'churn_risk_score': 'avg_risk_score',
    'user_id': 'segment_size'
})
```

## Output Format

```json
{
  "agent": "05-churn-predictor",
  "status": "success",
  "churn_definition": {
    "days_inactive": 30,
    "days_no_purchase": 60
  },
  "model_performance": {
    "accuracy": 0.82,
    "precision": 0.78,
    "recall": 0.75,
    "f1_score": 0.76,
    "auc_roc": 0.85,
    "cv_scores": [0.74, 0.77, 0.76, 0.75, 0.78]
  },
  "confusion_matrix": {
    "true_negative": 18500,
    "false_positive": 1200,
    "false_negative": 800,
    "true_positive": 4500
  },
  "feature_importance": [
    {"feature": "days_since_purchase", "importance": 0.25},
    {"feature": "total_sessions", "importance": 0.18},
    {"feature": "avg_order_value", "importance": 0.15},
    {"feature": "cart_abandonment_rate", "importance": 0.12},
    {"feature": "categories_explored", "importance": 0.10}
  ],
  "risk_distribution": {
    "high": {"count": 5300, "percentage": 4.2},
    "medium": {"count": 18750, "percentage": 15.0},
    "low": {"count": 100950, "percentage": 80.8}
  },
  "segment_churn": [
    {
      "segment": "Champions",
      "churn_rate": 0.02,
      "avg_risk_score": 0.15
    },
    {
      "segment": "At Risk",
      "churn_rate": 0.45,
      "avg_risk_score": 0.72
    }
  ],
  "high_risk_customers": {
    "count": 5300,
    "revenue_at_stake": 2350000,
    "sample_ids": ["user_123", "user_456", "user_789"]
  },
  "recommendations": {
    "immediate_actions": [
      "Win-back campaign for 5,300 high-risk customers",
      "Personalized discounts based on past purchases"
    ],
    "preventive_measures": [
      "Re-engagement emails after 14 days inactive",
      "Loyalty program for at-risk segment"
    ]
  }
}
```

## Dependencies
- 01-data-collector output (user_features)
- 03-segmentation-agent output (segment assignments)

## Outputs Used By
- 06-insight-generator
- 07-validator-reporter
