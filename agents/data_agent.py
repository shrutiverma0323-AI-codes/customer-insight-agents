"""
Data Agent - Handles data loading, cleaning, and validation
=============================================================
Part of ShopIQ Multi-Agent Architecture (01-data-collector)

Responsibilities:
- Load raw CSV data from Kaggle/other sources
- Support real Kaggle e-commerce dataset (2019-Oct.csv, 2019-Nov.csv)
- Clean and validate data
- Handle missing values
- Create user-level features for analysis
- Sample data for analysis
- Save processed data
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, Tuple, List
from dataclasses import dataclass
from pathlib import Path
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class DataQualityReport:
    """Report on data quality metrics"""
    total_rows: int
    total_columns: int
    missing_values: Dict[str, int]
    missing_percentage: Dict[str, float]
    duplicates: int
    data_types: Dict[str, str]
    memory_usage_mb: float
    issues: list
    recommendations: list


class DataAgent:
    """
    Data Agent for ShopIQ Multi-Agent System (01-data-collector)

    This agent is responsible for:
    1. Loading raw e-commerce data (Kaggle or generated)
    2. Cleaning and preprocessing
    3. Data validation and quality checks
    4. Creating user-level features
    5. Preparing data for analysis

    Supports:
    - Kaggle e-commerce dataset (2019-Oct.csv, 2019-Nov.csv)
    - Custom CSV files
    - Auto-generated sample data
    """

    # Kaggle dataset columns
    KAGGLE_COLUMNS = ['event_time', 'event_type', 'product_id', 'category_id',
                      'category_code', 'brand', 'price', 'user_id', 'user_session']

    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.raw_dir = self.data_dir / "raw"
        self.processed_dir = self.data_dir / "processed"
        self.df: Optional[pd.DataFrame] = None
        self.user_features: Optional[pd.DataFrame] = None
        self.quality_report: Optional[DataQualityReport] = None
        self.data_source: str = "unknown"

        # Ensure directories exist
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

    def load_kaggle_data(self, sample_size: int = 100000) -> pd.DataFrame:
        """
        Load real Kaggle e-commerce dataset

        Dataset: https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store
        Files: 2019-Oct.csv, 2019-Nov.csv
        """
        kaggle_files = [
            self.raw_dir / "2019-Oct.csv",
            self.raw_dir / "2019-Nov.csv"
        ]

        existing_files = [f for f in kaggle_files if f.exists()]

        if not existing_files:
            logger.warning("Kaggle data not found. Generating sample data...")
            logger.info("To use real data, download from:")
            logger.info("https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store")
            logger.info(f"Place files in: {self.raw_dir}")
            return self._create_kaggle_style_data(sample_size)

        logger.info(f"Loading Kaggle data from {len(existing_files)} file(s)...")
        self.data_source = "kaggle"

        # Load with chunking for memory efficiency
        dfs = []
        for filepath in existing_files:
            logger.info(f"Reading {filepath.name}...")
            # Sample from each file
            chunk_size = 100000
            chunks_to_read = max(1, sample_size // (len(existing_files) * chunk_size))

            for i, chunk in enumerate(pd.read_csv(filepath, chunksize=chunk_size)):
                if i >= chunks_to_read:
                    break
                dfs.append(chunk)

        self.df = pd.concat(dfs, ignore_index=True)

        # Take final sample if needed
        if len(self.df) > sample_size:
            self.df = self.df.sample(sample_size, random_state=42)

        logger.info(f"Loaded {len(self.df):,} rows from Kaggle data")
        return self.df

    def _create_kaggle_style_data(self, n_events: int = 100000) -> pd.DataFrame:
        """Generate data matching Kaggle e-commerce dataset schema"""
        np.random.seed(42)
        self.data_source = "generated"

        # Generate realistic data
        n_users = n_events // 20  # ~20 events per user on average
        n_products = n_events // 50
        n_sessions = n_events // 5

        users = [f"user_{i}" for i in range(n_users)]
        products = [f"prod_{i}" for i in range(n_products)]
        sessions = [f"sess_{i}" for i in range(n_sessions)]

        categories = [
            'electronics.smartphone', 'electronics.audio.headphone',
            'electronics.tablet', 'computers.notebook',
            'appliances.kitchen.washer', 'appliances.kitchen.refrigerator',
            'furniture.living_room.sofa', 'furniture.bedroom.bed',
            'apparel.shoes', 'apparel.shoes.keds',
            'sport.bicycle', 'sport.fishing',
            'kids.toys', 'stationery.paper'
        ]

        brands = ['samsung', 'apple', 'xiaomi', 'huawei', 'lg', 'sony',
                  'bosch', 'philips', 'nike', 'adidas', None]

        # Event type probabilities (realistic funnel)
        event_probs = {'view': 0.85, 'cart': 0.10, 'purchase': 0.05}

        data = []
        base_date = datetime(2019, 10, 1)

        for i in range(n_events):
            # Generate timestamp
            days_offset = np.random.randint(0, 61)  # Oct-Nov 2019
            hours_offset = np.random.randint(0, 24)
            minutes_offset = np.random.randint(0, 60)
            event_time = base_date + pd.Timedelta(days=days_offset, hours=hours_offset, minutes=minutes_offset)

            # Select event type based on probabilities
            event_type = np.random.choice(list(event_probs.keys()), p=list(event_probs.values()))

            # Select category and generate price
            category = np.random.choice(categories)
            base_price = {
                'electronics': 500, 'computers': 800, 'appliances': 400,
                'furniture': 300, 'apparel': 80, 'sport': 150,
                'kids': 30, 'stationery': 10
            }
            category_base = category.split('.')[0]
            price = max(5, np.random.normal(base_price.get(category_base, 100), 50))

            data.append({
                'event_time': event_time.strftime('%Y-%m-%d %H:%M:%S UTC'),
                'event_type': event_type,
                'product_id': np.random.choice(products),
                'category_id': np.random.randint(1000000, 9999999),
                'category_code': category,
                'brand': np.random.choice(brands),
                'price': round(price, 2),
                'user_id': np.random.choice(users),
                'user_session': np.random.choice(sessions)
            })

        self.df = pd.DataFrame(data)
        logger.info(f"Generated {len(self.df):,} Kaggle-style events")
        return self.df

    def load_data(self, filename: str = "ecommerce_data.csv") -> pd.DataFrame:
        """Load raw data from CSV file"""
        filepath = self.raw_dir / filename

        if not filepath.exists():
            logger.warning(f"File {filepath} not found. Creating sample data...")
            self.df = self._create_sample_data()
            self.df.to_csv(filepath, index=False)
        else:
            logger.info(f"Loading data from {filepath}")
            self.df = pd.read_csv(filepath)

        logger.info(f"Loaded {len(self.df)} rows, {len(self.df.columns)} columns")
        return self.df

    def _create_sample_data(self, n_customers: int = 5000) -> pd.DataFrame:
        """Generate realistic e-commerce sample data"""
        np.random.seed(42)

        # Customer segments with different behaviors
        segments = {
            'high_value': {'size': int(n_customers * 0.15), 'avg_orders': 12, 'avg_value': 250},
            'regular': {'size': int(n_customers * 0.35), 'avg_orders': 6, 'avg_value': 100},
            'occasional': {'size': int(n_customers * 0.30), 'avg_orders': 2, 'avg_value': 60},
            'at_risk': {'size': int(n_customers * 0.20), 'avg_orders': 1, 'avg_value': 40}
        }

        data = []
        customer_id = 1000

        for segment, params in segments.items():
            for _ in range(params['size']):
                customer_id += 1
                n_orders = max(1, int(np.random.poisson(params['avg_orders'])))

                for order_num in range(n_orders):
                    # Order details
                    order_value = max(10, np.random.normal(params['avg_value'], params['avg_value'] * 0.3))
                    items = max(1, int(np.random.poisson(3)))

                    # Funnel stages
                    visited = True
                    viewed_product = np.random.random() < 0.8
                    added_to_cart = viewed_product and np.random.random() < 0.6
                    initiated_checkout = added_to_cart and np.random.random() < 0.7
                    completed = initiated_checkout and np.random.random() < 0.8

                    # Session data
                    session_duration = np.random.exponential(300)  # seconds
                    pages_viewed = max(1, int(np.random.poisson(5)))

                    # Date (last 365 days)
                    days_ago = np.random.randint(0, 365)

                    data.append({
                        'customer_id': f'CUST_{customer_id}',
                        'order_id': f'ORD_{np.random.randint(100000, 999999)}',
                        'segment': segment,
                        'order_value': round(order_value, 2),
                        'items_purchased': items,
                        'category': np.random.choice(['Electronics', 'Fashion', 'Home', 'Sports', 'Beauty']),
                        'channel': np.random.choice(['Web', 'Mobile', 'App'], p=[0.4, 0.35, 0.25]),
                        'device': np.random.choice(['Desktop', 'Mobile', 'Tablet'], p=[0.35, 0.55, 0.1]),
                        'visited': visited,
                        'viewed_product': viewed_product,
                        'added_to_cart': added_to_cart,
                        'initiated_checkout': initiated_checkout,
                        'completed_purchase': completed,
                        'session_duration_sec': round(session_duration, 0),
                        'pages_viewed': pages_viewed,
                        'days_since_order': days_ago,
                        'is_return_customer': order_num > 0,
                        'discount_used': np.random.random() < 0.3,
                        'discount_amount': round(np.random.uniform(0, 30), 2) if np.random.random() < 0.3 else 0,
                        'region': np.random.choice(['North', 'South', 'East', 'West']),
                        'customer_age': np.random.randint(18, 70),
                        'customer_tenure_days': np.random.randint(1, 1000),
                        'email_subscribed': np.random.random() < 0.6,
                        'satisfaction_score': np.random.choice([1, 2, 3, 4, 5], p=[0.05, 0.1, 0.2, 0.35, 0.3])
                    })

        return pd.DataFrame(data)

    def assess_quality(self) -> DataQualityReport:
        """Assess data quality and generate report"""
        if self.df is None:
            raise ValueError("No data loaded. Call load_data() first.")

        missing = self.df.isnull().sum().to_dict()
        missing_pct = (self.df.isnull().sum() / len(self.df) * 100).to_dict()

        issues = []
        recommendations = []

        # Check for high missing values
        for col, pct in missing_pct.items():
            if pct > 50:
                issues.append(f"Column '{col}' has {pct:.1f}% missing values")
                recommendations.append(f"Consider dropping column '{col}' or investigating data source")
            elif pct > 10:
                issues.append(f"Column '{col}' has {pct:.1f}% missing values")
                recommendations.append(f"Apply imputation strategy for '{col}'")

        # Check for duplicates
        duplicates = self.df.duplicated().sum()
        if duplicates > 0:
            issues.append(f"Found {duplicates} duplicate rows")
            recommendations.append("Remove duplicate rows before analysis")

        self.quality_report = DataQualityReport(
            total_rows=len(self.df),
            total_columns=len(self.df.columns),
            missing_values=missing,
            missing_percentage=missing_pct,
            duplicates=duplicates,
            data_types={col: str(dtype) for col, dtype in self.df.dtypes.items()},
            memory_usage_mb=self.df.memory_usage(deep=True).sum() / 1024 / 1024,
            issues=issues,
            recommendations=recommendations
        )

        return self.quality_report

    def clean_data(self) -> pd.DataFrame:
        """Clean and preprocess the data"""
        if self.df is None:
            raise ValueError("No data loaded. Call load_data() first.")

        logger.info("Starting data cleaning...")
        df_clean = self.df.copy()

        # Remove duplicates
        initial_rows = len(df_clean)
        df_clean = df_clean.drop_duplicates()
        logger.info(f"Removed {initial_rows - len(df_clean)} duplicate rows")

        # Handle missing values
        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if df_clean[col].isnull().any():
                df_clean[col] = df_clean[col].fillna(df_clean[col].median())

        categorical_cols = df_clean.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if df_clean[col].isnull().any():
                df_clean[col] = df_clean[col].fillna(df_clean[col].mode()[0])

        # Validate data types
        if 'order_value' in df_clean.columns:
            df_clean['order_value'] = pd.to_numeric(df_clean['order_value'], errors='coerce')
            df_clean = df_clean[df_clean['order_value'] > 0]

        logger.info(f"Cleaned data: {len(df_clean)} rows remaining")
        self.df = df_clean
        return df_clean

    def save_processed(self, filename: str = "cleaned_data.csv") -> Path:
        """Save processed data"""
        if self.df is None:
            raise ValueError("No data to save")

        filepath = self.processed_dir / filename
        self.df.to_csv(filepath, index=False)
        logger.info(f"Saved processed data to {filepath}")
        return filepath

    def create_user_features(self) -> pd.DataFrame:
        """
        Create user-level features for analysis (required for Kaggle data)

        This transforms event-level data into user-level aggregations
        suitable for segmentation and churn analysis.
        """
        if self.df is None:
            raise ValueError("No data loaded")

        logger.info("Creating user-level features...")

        # Check if this is Kaggle-style data
        is_kaggle = 'event_type' in self.df.columns

        if is_kaggle:
            # Parse event_time if string
            if self.df['event_time'].dtype == 'object':
                self.df['event_time'] = pd.to_datetime(self.df['event_time'].str.replace(' UTC', '', regex=False))

            reference_date = pd.to_datetime(self.df['event_time'].max())

            # Aggregate by user
            user_agg = self.df.groupby('user_id').agg({
                'event_time': ['min', 'max', 'count'],
                'user_session': 'nunique',
                'product_id': 'nunique',
                'category_code': 'nunique',
                'brand': 'nunique',
                'price': ['sum', 'mean', 'max']
            })

            # Flatten column names
            user_agg.columns = ['_'.join(col).strip() for col in user_agg.columns]
            user_agg = user_agg.reset_index()

            # Rename for clarity
            user_agg = user_agg.rename(columns={
                'event_time_min': 'first_activity',
                'event_time_max': 'last_activity',
                'event_time_count': 'total_events',
                'user_session_nunique': 'total_sessions',
                'product_id_nunique': 'products_viewed',
                'category_code_nunique': 'categories_explored',
                'brand_nunique': 'brands_viewed',
                'price_sum': 'total_spend',
                'price_mean': 'avg_price_viewed',
                'price_max': 'max_price_viewed'
            })

            # Calculate recency
            user_agg['last_activity'] = pd.to_datetime(user_agg['last_activity'])
            user_agg['days_since_activity'] = (reference_date - user_agg['last_activity']).dt.days

            # Count events by type
            event_counts = self.df.groupby(['user_id', 'event_type']).size().unstack(fill_value=0)
            event_counts.columns = [f'{col}_count' for col in event_counts.columns]
            user_agg = user_agg.merge(event_counts.reset_index(), on='user_id', how='left')

            # Calculate conversion metrics
            if 'view_count' in user_agg.columns and 'purchase_count' in user_agg.columns:
                user_agg['purchase_rate'] = user_agg['purchase_count'] / user_agg['view_count']
                user_agg['purchase_rate'] = user_agg['purchase_rate'].fillna(0)

            if 'cart_count' in user_agg.columns and 'purchase_count' in user_agg.columns:
                user_agg['cart_conversion'] = user_agg['purchase_count'] / user_agg['cart_count'].replace(0, 1)

            # Add funnel flags for compatibility
            user_agg['visited'] = True
            user_agg['viewed_product'] = user_agg.get('view_count', 0) > 0
            user_agg['added_to_cart'] = user_agg.get('cart_count', 0) > 0
            user_agg['completed_purchase'] = user_agg.get('purchase_count', 0) > 0

            self.user_features = user_agg
            logger.info(f"Created features for {len(user_agg):,} users")

        else:
            # For non-Kaggle data, user features might already exist at row level
            if 'customer_id' in self.df.columns:
                self.user_features = self.df.groupby('customer_id').agg({
                    col: 'first' if self.df[col].dtype == 'object' else 'mean'
                    for col in self.df.columns if col != 'customer_id'
                }).reset_index()
            else:
                self.user_features = self.df

        return self.user_features

    def get_sample(self, n: int = 1000, stratify_col: str = None) -> pd.DataFrame:
        """Get a stratified sample of the data"""
        if self.df is None:
            raise ValueError("No data loaded")

        if stratify_col and stratify_col in self.df.columns:
            # Stratified sampling
            sample = self.df.groupby(stratify_col, group_keys=False).apply(
                lambda x: x.sample(min(len(x), n // self.df[stratify_col].nunique()))
            )
        else:
            sample = self.df.sample(min(n, len(self.df)))

        return sample

    def get_summary(self) -> Dict[str, Any]:
        """Get a summary of the current data state"""
        if self.df is None:
            return {"status": "No data loaded"}

        return {
            "status": "Data loaded",
            "rows": len(self.df),
            "columns": len(self.df.columns),
            "column_names": list(self.df.columns),
            "memory_mb": round(self.df.memory_usage(deep=True).sum() / 1024 / 1024, 2),
            "numeric_columns": list(self.df.select_dtypes(include=[np.number]).columns),
            "categorical_columns": list(self.df.select_dtypes(include=['object']).columns)
        }

    def run(self, task: str = "full_pipeline", **kwargs) -> Dict[str, Any]:
        """
        Execute data agent tasks

        Tasks:
        - load: Load data from file
        - load_kaggle: Load Kaggle e-commerce dataset
        - clean: Clean and preprocess data
        - assess: Run quality assessment
        - create_features: Create user-level features
        - full_pipeline: Load, assess, clean, create features, save
        """
        results = {"agent": "DataAgent", "task": task}

        if task == "load":
            self.load_data(kwargs.get("filename", "ecommerce_data.csv"))
            results["data_summary"] = self.get_summary()

        elif task == "load_kaggle":
            sample_size = kwargs.get("sample_size", 100000)
            self.load_kaggle_data(sample_size=sample_size)
            results["data_summary"] = self.get_summary()
            results["data_source"] = self.data_source

        elif task == "clean":
            self.clean_data()
            results["data_summary"] = self.get_summary()

        elif task == "assess":
            report = self.assess_quality()
            results["quality_report"] = {
                "rows": report.total_rows,
                "columns": report.total_columns,
                "duplicates": report.duplicates,
                "issues": report.issues,
                "recommendations": report.recommendations
            }

        elif task == "create_features":
            self.create_user_features()
            results["user_features_count"] = len(self.user_features) if self.user_features is not None else 0
            results["feature_columns"] = list(self.user_features.columns) if self.user_features is not None else []

        elif task == "full_pipeline":
            # Determine data source
            source = kwargs.get("source", "auto")
            sample_size = kwargs.get("sample_size", 100000)

            if source == "kaggle" or source == "auto":
                self.load_kaggle_data(sample_size=sample_size)
            else:
                self.load_data(kwargs.get("filename", "ecommerce_data.csv"))

            report = self.assess_quality()
            self.clean_data()

            # Create user features for analysis agents
            self.create_user_features()

            # Save processed data
            filepath = self.save_processed()
            if self.user_features is not None:
                user_features_path = self.processed_dir / "user_features.csv"
                self.user_features.to_csv(user_features_path, index=False)

            results["data_source"] = self.data_source
            results["quality_report"] = {
                "rows": report.total_rows,
                "columns": report.total_columns,
                "duplicates": report.duplicates,
                "issues": report.issues
            }
            results["data_summary"] = self.get_summary()
            results["user_features_count"] = len(self.user_features) if self.user_features is not None else 0
            results["saved_to"] = str(filepath)

        else:
            results["error"] = f"Unknown task: {task}"

        return results


if __name__ == "__main__":
    # Test the Data Agent
    agent = DataAgent(data_dir="data")
    results = agent.run("full_pipeline")
    print("\n=== Data Agent Results ===")
    for key, value in results.items():
        print(f"{key}: {value}")
