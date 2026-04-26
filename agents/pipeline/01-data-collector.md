# 01-Data-Collector Agent

## Role
First agent in pipeline. Responsible for loading, cleaning, and preparing e-commerce data for analysis.

## Responsibilities
1. Load data from specified source (Kaggle, CSV, or generate)
2. Handle large files with chunked reading
3. Clean and validate data
4. Create analysis-ready features
5. Return data summary and DataFrame

## Data Sources

### Option 1: Kaggle E-Commerce Dataset (Recommended)
```
Path: data/raw/2019-Oct.csv, data/raw/2019-Nov.csv
Size: ~285M events
Columns:
- event_time: timestamp
- event_type: view, cart, purchase
- product_id: product identifier
- category_id: category numeric id
- category_code: category path (e.g., electronics.smartphone)
- brand: brand name
- price: product price
- user_id: unique user identifier
- user_session: session identifier
```

### Option 2: Custom CSV Upload
User provides path to their e-commerce data file.

### Option 3: Generated Sample Data
Create synthetic data with realistic patterns.

## Processing Pipeline

### Step 1: Load Data
```python
# For large files, use chunked reading
chunks = pd.read_csv(filepath, chunksize=100000)
df = pd.concat(chunks)

# Or sample if full data not needed
df = pd.read_csv(filepath, nrows=sample_size)
```

### Step 2: Clean Data
```python
# Remove duplicates
df = df.drop_duplicates()

# Handle missing values
df['brand'] = df['brand'].fillna('Unknown')
df['category_code'] = df['category_code'].fillna('uncategorized')

# Parse timestamps
df['event_time'] = pd.to_datetime(df['event_time'])

# Validate prices
df = df[df['price'] > 0]
```

### Step 3: Create Features
```python
# User-level aggregations
user_features = df.groupby('user_id').agg({
    'event_type': 'count',  # total_events
    'price': ['sum', 'mean', 'max'],  # spending metrics
    'user_session': 'nunique',  # session count
    'product_id': 'nunique',  # products viewed
    'category_code': 'nunique'  # categories explored
})

# Funnel flags
df['viewed'] = (df['event_type'] == 'view').astype(int)
df['added_to_cart'] = (df['event_type'] == 'cart').astype(int)
df['purchased'] = (df['event_type'] == 'purchase').astype(int)
```

### Step 4: Quality Report
```json
{
  "total_rows": 285000000,
  "total_columns": 9,
  "unique_users": 1500000,
  "unique_products": 250000,
  "date_range": "2019-10-01 to 2019-11-30",
  "event_distribution": {
    "view": 0.85,
    "cart": 0.10,
    "purchase": 0.05
  },
  "missing_values": {
    "brand": "15%",
    "category_code": "8%"
  },
  "memory_usage_mb": 2500
}
```

## Output Format

```json
{
  "status": "success",
  "data_path": "data/processed/cleaned_data.parquet",
  "summary": {
    "rows": 100000,
    "columns": 15,
    "users": 25000,
    "date_range": "2019-10-01 to 2019-11-30"
  },
  "quality_report": {...},
  "user_features_path": "data/processed/user_features.parquet"
}
```

## Error Handling

### File Not Found
```
If Kaggle data not available:
1. Check data/raw/ directory
2. Offer to generate sample data
3. Ask user to download from Kaggle
```

### Memory Issues
```
If DataFrame too large:
1. Use chunked processing
2. Sample data
3. Use parquet format for intermediate storage
```

### Data Quality Issues
```
If too many missing values (>50% in column):
1. Log warning
2. Ask user: drop column or impute?
```

## Dependencies
- None (first agent in pipeline)

## Outputs Used By
- 02-eda-analyzer
- 03-segmentation-agent
- 04-funnel-analyzer
- 05-churn-predictor
