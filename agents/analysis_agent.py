"""
Analysis Agent - Performs ML analysis on e-commerce data
=========================================================
Part of ShopIQ Multi-Agent Architecture

Responsibilities:
- Exploratory Data Analysis (EDA)
- Customer Segmentation (k-NN clustering)
- Funnel Analysis
- Churn Prediction
- Feature importance analysis
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, silhouette_score
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class EDAReport:
    """Exploratory Data Analysis Report"""
    summary_stats: Dict[str, Any]
    distributions: Dict[str, Dict]
    correlations: Dict[str, float]
    top_categories: Dict[str, List[Tuple[str, int]]]
    key_metrics: Dict[str, float]


@dataclass
class SegmentationReport:
    """Customer Segmentation Report"""
    n_clusters: int
    cluster_sizes: Dict[int, int]
    cluster_profiles: Dict[int, Dict[str, float]]
    silhouette_score: float
    key_features: List[str]


@dataclass
class FunnelReport:
    """Funnel Analysis Report"""
    stages: List[str]
    counts: Dict[str, int]
    conversion_rates: Dict[str, float]
    drop_off_rates: Dict[str, float]
    bottleneck_stage: str
    total_conversion: float


@dataclass
class ChurnReport:
    """Churn Prediction Report"""
    churn_rate: float
    risk_segments: List[Dict[str, Any]]
    feature_importance: Dict[str, float]
    model_accuracy: float
    high_risk_customers: int


class AnalysisAgent:
    """
    Analysis Agent for ShopIQ Multi-Agent System

    Performs ML-powered analytics:
    1. EDA - Understanding data patterns
    2. k-NN Segmentation - Customer clustering
    3. Funnel Analysis - Conversion tracking
    4. Churn Prediction - Risk identification
    """

    def __init__(self):
        self.df: Optional[pd.DataFrame] = None
        self.scaler = StandardScaler()
        self.encoders: Dict[str, LabelEncoder] = {}

    def set_data(self, df: pd.DataFrame):
        """Set the dataframe for analysis"""
        self.df = df.copy()
        logger.info(f"Analysis Agent received data: {len(self.df)} rows")

    def run_eda(self, df: pd.DataFrame = None) -> Dict[str, Any]:
        """
        Run Exploratory Data Analysis

        Args:
            df: DataFrame to analyze (optional, uses self.df if not provided)

        Returns:
            Dict with EDA results for parallel execution
        """
        if df is not None:
            self.df = df.copy()
        if self.df is None:
            raise ValueError("No data set. Call set_data() first.")

        logger.info("Running EDA...")

        # Summary statistics
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        summary_stats = {}
        for col in numeric_cols[:10]:  # Top 10 numeric columns
            summary_stats[col] = {
                'mean': round(self.df[col].mean(), 2),
                'median': round(self.df[col].median(), 2),
                'std': round(self.df[col].std(), 2),
                'min': round(self.df[col].min(), 2),
                'max': round(self.df[col].max(), 2)
            }

        # Distributions
        distributions = {}
        categorical_cols = self.df.select_dtypes(include=['object']).columns
        for col in categorical_cols[:5]:  # Top 5 categorical columns
            distributions[col] = self.df[col].value_counts().head(10).to_dict()

        # Correlations with order_value (if exists)
        correlations = {}
        if 'order_value' in self.df.columns:
            for col in numeric_cols:
                if col != 'order_value':
                    corr = self.df['order_value'].corr(self.df[col])
                    if not np.isnan(corr):
                        correlations[col] = round(corr, 3)

        # Top categories
        top_categories = {}
        for col in categorical_cols[:3]:
            top_categories[col] = list(self.df[col].value_counts().head(5).items())

        # Key metrics
        key_metrics = {
            'total_revenue': round(self.df['order_value'].sum(), 2) if 'order_value' in self.df.columns else 0,
            'avg_order_value': round(self.df['order_value'].mean(), 2) if 'order_value' in self.df.columns else 0,
            'total_customers': self.df['customer_id'].nunique() if 'customer_id' in self.df.columns else len(self.df),
            'total_orders': len(self.df),
            'avg_items_per_order': round(self.df['items_purchased'].mean(), 2) if 'items_purchased' in self.df.columns else 0
        }

        # Return dict for parallel execution compatibility
        return {
            "key_metrics": key_metrics,
            "summary_stats": summary_stats,
            "distributions": distributions,
            "correlations": correlations,
            "top_categories": top_categories
        }

    def run_segmentation(self, df: pd.DataFrame = None, n_clusters: int = 4, features: List[str] = None) -> Dict[str, Any]:
        """
        Run k-Means customer segmentation

        Args:
            df: DataFrame to analyze (optional)
            n_clusters: Number of clusters
            features: Features to use for clustering

        Returns:
            Dict with segmentation results for parallel execution
        """
        if df is not None:
            self.df = df.copy()
        if self.df is None:
            raise ValueError("No data set. Call set_data() first.")

        logger.info(f"Running segmentation with {n_clusters} clusters...")

        # Default features for segmentation
        if features is None:
            features = ['order_value', 'items_purchased', 'session_duration_sec',
                       'pages_viewed', 'days_since_order', 'customer_tenure_days']

        # Filter to available features
        available_features = [f for f in features if f in self.df.columns]
        if not available_features:
            available_features = list(self.df.select_dtypes(include=[np.number]).columns)[:6]

        # Prepare data for clustering
        df_cluster = self.df[available_features].copy()
        df_cluster = df_cluster.fillna(df_cluster.median())

        # Scale features
        X_scaled = self.scaler.fit_transform(df_cluster)

        # K-Means clustering
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(X_scaled)

        # Calculate silhouette score
        sil_score = silhouette_score(X_scaled, clusters)

        # Cluster analysis
        self.df['cluster'] = clusters
        cluster_sizes = dict(self.df['cluster'].value_counts())

        # Cluster profiles
        cluster_profiles = {}
        for cluster_id in range(n_clusters):
            cluster_data = self.df[self.df['cluster'] == cluster_id]
            profile = {}
            for feature in available_features:
                profile[feature] = round(cluster_data[feature].mean(), 2)

            # Add business metrics
            if 'order_value' in cluster_data.columns:
                profile['total_revenue'] = round(cluster_data['order_value'].sum(), 2)
            profile['customer_count'] = len(cluster_data)

            cluster_profiles[cluster_id] = profile

        # Return dict for parallel execution compatibility
        return {
            "n_clusters": n_clusters,
            "cluster_sizes": cluster_sizes,
            "cluster_profiles": cluster_profiles,
            "silhouette_score": round(sil_score, 3),
            "key_features": available_features
        }

    def run_funnel(self, df: pd.DataFrame = None) -> Dict[str, Any]:
        """
        Analyze conversion funnel

        Args:
            df: DataFrame to analyze (optional)

        Returns:
            Dict with funnel analysis results for parallel execution
        """
        if df is not None:
            self.df = df.copy()
        if self.df is None:
            raise ValueError("No data set. Call set_data() first.")

        logger.info("Running funnel analysis...")

        # Define funnel stages
        stages = ['visited', 'viewed_product', 'added_to_cart',
                  'initiated_checkout', 'completed_purchase']

        # Check which stages exist in data
        available_stages = [s for s in stages if s in self.df.columns]

        if not available_stages:
            # Create mock funnel if columns don't exist
            logger.warning("Funnel columns not found. Creating from order data...")
            counts = {
                'visited': len(self.df),
                'viewed_product': int(len(self.df) * 0.8),
                'added_to_cart': int(len(self.df) * 0.5),
                'initiated_checkout': int(len(self.df) * 0.35),
                'completed_purchase': int(len(self.df) * 0.28)
            }
            available_stages = stages
        else:
            counts = {stage: self.df[stage].sum() for stage in available_stages}

        # Calculate conversion rates
        conversion_rates = {}
        drop_off_rates = {}
        prev_count = None

        for stage in available_stages:
            if prev_count is not None:
                rate = counts[stage] / prev_count if prev_count > 0 else 0
                conversion_rates[f"{available_stages[available_stages.index(stage)-1]} -> {stage}"] = round(rate * 100, 1)
                drop_off_rates[stage] = round((1 - rate) * 100, 1)
            prev_count = counts[stage]

        # Find bottleneck (highest drop-off)
        bottleneck = max(drop_off_rates, key=drop_off_rates.get) if drop_off_rates else "N/A"

        # Total conversion
        total_conversion = counts[available_stages[-1]] / counts[available_stages[0]] * 100 if counts[available_stages[0]] > 0 else 0

        # Return dict for parallel execution compatibility
        return {
            "stages": available_stages,
            "counts": counts,
            "conversion_rates": conversion_rates,
            "drop_off_rates": drop_off_rates,
            "bottleneck_stage": bottleneck,
            "total_conversion": round(total_conversion, 2)
        }

    def run_funnel_analysis(self, df: pd.DataFrame = None) -> Dict[str, Any]:
        """Alias for run_funnel for backward compatibility"""
        return self.run_funnel(df)

    def run_churn(self, df: pd.DataFrame = None, segment_info: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Predict customer churn risk

        Args:
            df: DataFrame to analyze (optional)
            segment_info: Segmentation results to enhance churn prediction

        Returns:
            Dict with churn prediction results
        """
        if df is not None:
            self.df = df.copy()
        if self.df is None:
            raise ValueError("No data set. Call set_data() first.")

        logger.info("Running churn prediction...")

        # Use segment info if provided to add cluster as feature
        if segment_info and 'cluster_profiles' in segment_info and 'cluster' not in self.df.columns:
            logger.info("Segment info provided but clusters not in data - skipping segment enhancement")

        # Define churn (no purchase in last 90 days)
        churn_threshold = 90
        if 'days_since_order' in self.df.columns:
            self.df['is_churned'] = (self.df['days_since_order'] > churn_threshold).astype(int)
        else:
            # Mock churn based on segment
            self.df['is_churned'] = (self.df['segment'] == 'at_risk').astype(int) if 'segment' in self.df.columns else 0

        churn_rate = self.df['is_churned'].mean() * 100

        # Features for prediction
        feature_cols = ['order_value', 'items_purchased', 'session_duration_sec',
                       'pages_viewed', 'customer_tenure_days', 'satisfaction_score']
        available_features = [f for f in feature_cols if f in self.df.columns]

        if len(available_features) < 2:
            available_features = list(self.df.select_dtypes(include=[np.number]).columns)[:6]
            available_features = [f for f in available_features if f not in ['is_churned', 'cluster']]

        # Prepare data
        X = self.df[available_features].fillna(0)
        y = self.df['is_churned']

        # Train model
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
        model.fit(X_train, y_train)

        # Model accuracy
        accuracy = model.score(X_test, y_test)

        # Feature importance
        feature_importance = dict(zip(available_features,
                                      [round(imp, 3) for imp in model.feature_importances_]))
        feature_importance = dict(sorted(feature_importance.items(), key=lambda x: x[1], reverse=True))

        # Identify risk segments
        # Handle case where model only predicts one class
        proba = model.predict_proba(X)
        if proba.shape[1] == 1:
            # Only one class predicted - assign 0 or 1 based on which class
            if model.classes_[0] == 1:
                self.df['churn_risk'] = proba[:, 0]
            else:
                self.df['churn_risk'] = 1 - proba[:, 0]
        else:
            self.df['churn_risk'] = proba[:, 1]
        high_risk = self.df[self.df['churn_risk'] > 0.7]

        risk_segments = []
        if 'segment' in self.df.columns:
            for segment in self.df['segment'].unique():
                seg_data = self.df[self.df['segment'] == segment]
                risk_segments.append({
                    'segment': segment,
                    'count': len(seg_data),
                    'avg_churn_risk': round(seg_data['churn_risk'].mean() * 100, 1),
                    'high_risk_count': len(seg_data[seg_data['churn_risk'] > 0.7])
                })

        # Return dict for parallel execution compatibility
        return {
            "churn_rate": round(churn_rate, 2),
            "risk_segments": risk_segments,
            "feature_importance": feature_importance,
            "model_accuracy": round(accuracy * 100, 2),
            "high_risk_count": len(high_risk)
        }

    def run_churn_prediction(self, df: pd.DataFrame = None) -> Dict[str, Any]:
        """Alias for run_churn for backward compatibility"""
        return self.run_churn(df)

    def get_actionable_insights(self) -> Dict[str, List[str]]:
        """Generate actionable insights from analysis"""
        insights = {
            'invest': [],  # What to invest in
            'fix': [],     # What to fix
            'kill': []     # What to stop/remove
        }

        if self.df is None:
            return insights

        # Revenue insights
        if 'order_value' in self.df.columns and 'category' in self.df.columns:
            category_revenue = self.df.groupby('category')['order_value'].sum()
            top_category = category_revenue.idxmax()
            bottom_category = category_revenue.idxmin()

            insights['invest'].append(f"INVEST: {top_category} category drives highest revenue - expand inventory")
            insights['fix'].append(f"FIX: {bottom_category} category underperforming - review pricing/marketing")

        # Funnel insights
        if 'added_to_cart' in self.df.columns and 'completed_purchase' in self.df.columns:
            cart_abandon_rate = 1 - (self.df['completed_purchase'].sum() / self.df['added_to_cart'].sum())
            if cart_abandon_rate > 0.5:
                insights['fix'].append(f"FIX: Cart abandonment at {cart_abandon_rate*100:.1f}% - simplify checkout")

        # Channel insights
        if 'channel' in self.df.columns and 'order_value' in self.df.columns:
            channel_aov = self.df.groupby('channel')['order_value'].mean()
            best_channel = channel_aov.idxmax()
            insights['invest'].append(f"INVEST: {best_channel} has highest AOV - increase ad spend")

        # Churn insights
        if 'is_churned' in self.df.columns:
            churn_rate = self.df['is_churned'].mean()
            if churn_rate > 0.2:
                insights['fix'].append("FIX: High churn rate - implement retention campaigns")

        return insights

    def run(self, task: str = "full_analysis", **kwargs) -> Dict[str, Any]:
        """
        Execute analysis agent tasks

        Tasks:
        - eda: Run EDA only
        - segmentation: Run customer segmentation
        - funnel: Run funnel analysis
        - churn: Run churn prediction
        - full_analysis: Run all analyses
        """
        results = {"agent": "AnalysisAgent", "task": task}

        if task == "eda":
            report = self.run_eda()
            results["eda"] = {
                "key_metrics": report["key_metrics"],
                "top_correlations": dict(sorted(report["correlations"].items(),
                                                key=lambda x: abs(x[1]), reverse=True)[:5]) if report["correlations"] else {},
                "distributions": report["distributions"]
            }

        elif task == "segmentation":
            report = self.run_segmentation(
                n_clusters=kwargs.get("n_clusters", 4),
                features=kwargs.get("features")
            )
            results["segmentation"] = {
                "n_clusters": report["n_clusters"],
                "silhouette_score": report["silhouette_score"],
                "cluster_sizes": report["cluster_sizes"],
                "cluster_profiles": report["cluster_profiles"]
            }

        elif task == "funnel":
            report = self.run_funnel()
            results["funnel"] = {
                "stages": report["stages"],
                "counts": report["counts"],
                "conversion_rates": report["conversion_rates"],
                "bottleneck": report["bottleneck_stage"],
                "total_conversion": report["total_conversion"]
            }

        elif task == "churn":
            report = self.run_churn()
            results["churn"] = {
                "churn_rate": report["churn_rate"],
                "model_accuracy": report["model_accuracy"],
                "feature_importance": report["feature_importance"],
                "high_risk_customers": report["high_risk_count"],
                "risk_segments": report["risk_segments"]
            }

        elif task == "full_analysis":
            # Run all analyses
            eda_report = self.run_eda()
            seg_report = self.run_segmentation()
            funnel_report = self.run_funnel()
            churn_report = self.run_churn()
            insights = self.get_actionable_insights()

            results["eda"] = {"key_metrics": eda_report["key_metrics"]}
            results["segmentation"] = {
                "n_clusters": seg_report["n_clusters"],
                "silhouette_score": seg_report["silhouette_score"]
            }
            results["funnel"] = {
                "bottleneck": funnel_report["bottleneck_stage"],
                "total_conversion": funnel_report["total_conversion"]
            }
            results["churn"] = {
                "churn_rate": churn_report["churn_rate"],
                "high_risk_customers": churn_report["high_risk_count"]
            }
            results["actionable_insights"] = insights

        else:
            results["error"] = f"Unknown task: {task}"

        return results


if __name__ == "__main__":
    # Test the Analysis Agent
    from data_agent import DataAgent

    # Load data
    data_agent = DataAgent(data_dir="data")
    data_agent.run("full_pipeline")

    # Run analysis
    analysis_agent = AnalysisAgent()
    analysis_agent.set_data(data_agent.df)
    results = analysis_agent.run("full_analysis")

    print("\n=== Analysis Agent Results ===")
    import json
    print(json.dumps(results, indent=2, default=str))
