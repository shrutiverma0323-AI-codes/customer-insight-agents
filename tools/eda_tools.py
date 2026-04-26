"""
EDA Tools - Exploratory Data Analysis utilities
================================================
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Tuple
from dataclasses import dataclass


@dataclass
class FeatureProfile:
    """Profile of a single feature"""
    name: str
    dtype: str
    unique_values: int
    missing_count: int
    missing_pct: float
    stats: Dict[str, float]


class EDATools:
    """
    Exploratory Data Analysis Tools for E-Commerce Data

    Provides:
    - Feature profiling
    - Distribution analysis
    - Correlation analysis
    - Anomaly detection
    """

    def __init__(self, df: pd.DataFrame):
        self.df = df

    def profile_features(self) -> List[FeatureProfile]:
        """Generate profile for each feature"""
        profiles = []

        for col in self.df.columns:
            dtype = str(self.df[col].dtype)
            unique = self.df[col].nunique()
            missing = self.df[col].isnull().sum()
            missing_pct = missing / len(self.df) * 100

            stats = {}
            if self.df[col].dtype in ['int64', 'float64']:
                stats = {
                    'mean': round(self.df[col].mean(), 2),
                    'median': round(self.df[col].median(), 2),
                    'std': round(self.df[col].std(), 2),
                    'min': round(self.df[col].min(), 2),
                    'max': round(self.df[col].max(), 2),
                    'skewness': round(self.df[col].skew(), 2)
                }
            else:
                top_value = self.df[col].mode()[0] if len(self.df[col].mode()) > 0 else None
                stats = {
                    'top_value': top_value,
                    'top_frequency': self.df[col].value_counts().iloc[0] if len(self.df[col].value_counts()) > 0 else 0
                }

            profiles.append(FeatureProfile(
                name=col,
                dtype=dtype,
                unique_values=unique,
                missing_count=missing,
                missing_pct=round(missing_pct, 2),
                stats=stats
            ))

        return profiles

    def get_distributions(self, columns: List[str] = None) -> Dict[str, Dict]:
        """Get distribution info for specified columns"""
        if columns is None:
            columns = self.df.select_dtypes(include=['object']).columns[:5]

        distributions = {}
        for col in columns:
            if col in self.df.columns:
                value_counts = self.df[col].value_counts()
                distributions[col] = {
                    'counts': value_counts.head(10).to_dict(),
                    'percentages': (value_counts / len(self.df) * 100).head(10).round(2).to_dict()
                }

        return distributions

    def get_correlations(self, target: str = None) -> Dict[str, float]:
        """Get correlations, optionally with a specific target"""
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns

        if target and target in numeric_cols:
            correlations = {}
            for col in numeric_cols:
                if col != target:
                    corr = self.df[target].corr(self.df[col])
                    if not np.isnan(corr):
                        correlations[col] = round(corr, 3)
            return dict(sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True))

        else:
            corr_matrix = self.df[numeric_cols].corr()
            # Get top correlations (excluding self-correlations)
            correlations = {}
            for i, col1 in enumerate(numeric_cols):
                for j, col2 in enumerate(numeric_cols):
                    if i < j:
                        corr = corr_matrix.loc[col1, col2]
                        if not np.isnan(corr) and abs(corr) > 0.3:
                            correlations[f"{col1} ↔ {col2}"] = round(corr, 3)
            return dict(sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True))

    def detect_anomalies(self, column: str, method: str = 'iqr') -> Dict[str, Any]:
        """Detect anomalies in a numeric column"""
        if column not in self.df.columns:
            return {"error": f"Column {column} not found"}

        data = self.df[column].dropna()

        if method == 'iqr':
            Q1 = data.quantile(0.25)
            Q3 = data.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR

            anomalies = data[(data < lower_bound) | (data > upper_bound)]

            return {
                'method': 'IQR',
                'lower_bound': round(lower_bound, 2),
                'upper_bound': round(upper_bound, 2),
                'anomaly_count': len(anomalies),
                'anomaly_pct': round(len(anomalies) / len(data) * 100, 2),
                'sample_anomalies': anomalies.head(5).tolist()
            }

        elif method == 'zscore':
            mean = data.mean()
            std = data.std()
            z_scores = np.abs((data - mean) / std)
            anomalies = data[z_scores > 3]

            return {
                'method': 'Z-Score',
                'threshold': 3,
                'anomaly_count': len(anomalies),
                'anomaly_pct': round(len(anomalies) / len(data) * 100, 2),
                'sample_anomalies': anomalies.head(5).tolist()
            }

        return {"error": f"Unknown method: {method}"}

    def get_key_metrics(self) -> Dict[str, Any]:
        """Calculate key e-commerce metrics"""
        metrics = {}

        # Revenue metrics
        if 'order_value' in self.df.columns:
            metrics['total_revenue'] = round(self.df['order_value'].sum(), 2)
            metrics['avg_order_value'] = round(self.df['order_value'].mean(), 2)
            metrics['median_order_value'] = round(self.df['order_value'].median(), 2)

        # Customer metrics
        if 'customer_id' in self.df.columns:
            metrics['total_customers'] = self.df['customer_id'].nunique()
            orders_per_customer = self.df.groupby('customer_id').size()
            metrics['avg_orders_per_customer'] = round(orders_per_customer.mean(), 2)
            metrics['repeat_customer_rate'] = round((orders_per_customer > 1).sum() / len(orders_per_customer) * 100, 2)

        # Product metrics
        if 'category' in self.df.columns:
            metrics['total_categories'] = self.df['category'].nunique()
            metrics['top_category'] = self.df['category'].mode()[0]

        # Engagement metrics
        if 'session_duration_sec' in self.df.columns:
            metrics['avg_session_duration'] = round(self.df['session_duration_sec'].mean(), 0)

        if 'pages_viewed' in self.df.columns:
            metrics['avg_pages_viewed'] = round(self.df['pages_viewed'].mean(), 2)

        return metrics

    def segment_analysis(self, segment_col: str = 'segment') -> Dict[str, Dict]:
        """Analyze metrics by segment"""
        if segment_col not in self.df.columns:
            return {"error": f"Segment column {segment_col} not found"}

        segment_analysis = {}

        for segment in self.df[segment_col].unique():
            seg_data = self.df[self.df[segment_col] == segment]

            analysis = {
                'count': len(seg_data),
                'pct_of_total': round(len(seg_data) / len(self.df) * 100, 2)
            }

            if 'order_value' in seg_data.columns:
                analysis['total_revenue'] = round(seg_data['order_value'].sum(), 2)
                analysis['avg_order_value'] = round(seg_data['order_value'].mean(), 2)
                analysis['revenue_share'] = round(seg_data['order_value'].sum() / self.df['order_value'].sum() * 100, 2)

            if 'customer_id' in seg_data.columns:
                analysis['unique_customers'] = seg_data['customer_id'].nunique()

            segment_analysis[segment] = analysis

        return segment_analysis
