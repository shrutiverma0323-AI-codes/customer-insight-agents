"""
Clustering Tools - Customer Segmentation using k-NN and K-Means
===============================================================
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Tuple, Optional
from dataclasses import dataclass
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score


@dataclass
class ClusterProfile:
    """Profile of a customer cluster"""
    cluster_id: int
    size: int
    percentage: float
    characteristics: Dict[str, float]
    label: str
    recommendations: List[str]


class ClusteringTools:
    """
    Customer Segmentation Tools

    Provides:
    - K-Means clustering
    - k-NN for finding similar customers
    - Cluster profiling and labeling
    - Optimal cluster selection
    """

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.scaler = StandardScaler()
        self.kmeans_model = None
        self.knn_model = None
        self.feature_cols = []

    def prepare_features(self, features: List[str] = None) -> np.ndarray:
        """Prepare features for clustering"""
        # Default RFM-like features for e-commerce
        if features is None:
            potential_features = [
                'order_value', 'items_purchased', 'session_duration_sec',
                'pages_viewed', 'days_since_order', 'customer_tenure_days',
                'satisfaction_score'
            ]
            features = [f for f in potential_features if f in self.df.columns]

        self.feature_cols = features
        df_features = self.df[features].copy()

        # Fill missing values
        df_features = df_features.fillna(df_features.median())

        # Scale features
        X_scaled = self.scaler.fit_transform(df_features)

        return X_scaled

    def find_optimal_clusters(self, X: np.ndarray, max_k: int = 10) -> Dict[str, Any]:
        """Find optimal number of clusters using multiple methods"""
        results = {
            'k_values': list(range(2, max_k + 1)),
            'inertia': [],
            'silhouette': [],
            'calinski_harabasz': []
        }

        for k in range(2, max_k + 1):
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = kmeans.fit_predict(X)

            results['inertia'].append(kmeans.inertia_)
            results['silhouette'].append(silhouette_score(X, labels))
            results['calinski_harabasz'].append(calinski_harabasz_score(X, labels))

        # Find optimal k
        # Silhouette method: highest score
        optimal_silhouette = results['k_values'][np.argmax(results['silhouette'])]

        # Elbow method: look for the "elbow"
        inertia = np.array(results['inertia'])
        diffs = np.diff(inertia)
        elbow_idx = np.argmin(np.abs(diffs[1:] - diffs[:-1])) + 2
        optimal_elbow = results['k_values'][elbow_idx] if elbow_idx < len(results['k_values']) else 4

        results['optimal_k_silhouette'] = optimal_silhouette
        results['optimal_k_elbow'] = optimal_elbow
        results['recommended_k'] = optimal_silhouette  # Silhouette is generally more reliable

        return results

    def run_kmeans(self, n_clusters: int = 4, features: List[str] = None) -> Dict[str, Any]:
        """Run K-Means clustering"""
        X = self.prepare_features(features)

        self.kmeans_model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        self.df['cluster'] = self.kmeans_model.fit_predict(X)

        # Calculate metrics
        silhouette = silhouette_score(X, self.df['cluster'])
        calinski = calinski_harabasz_score(X, self.df['cluster'])

        return {
            'n_clusters': n_clusters,
            'features_used': self.feature_cols,
            'silhouette_score': round(silhouette, 3),
            'calinski_harabasz_score': round(calinski, 2),
            'cluster_sizes': self.df['cluster'].value_counts().to_dict(),
            'cluster_centers': self.kmeans_model.cluster_centers_.tolist()
        }

    def profile_clusters(self) -> List[ClusterProfile]:
        """Generate detailed profiles for each cluster"""
        if 'cluster' not in self.df.columns:
            raise ValueError("Run clustering first!")

        profiles = []
        total = len(self.df)

        for cluster_id in sorted(self.df['cluster'].unique()):
            cluster_data = self.df[self.df['cluster'] == cluster_id]
            size = len(cluster_data)

            # Calculate characteristics
            characteristics = {}
            for col in self.feature_cols:
                characteristics[col] = round(cluster_data[col].mean(), 2)

            # Add additional metrics
            if 'order_value' in cluster_data.columns:
                characteristics['total_revenue'] = round(cluster_data['order_value'].sum(), 2)
                characteristics['revenue_share'] = round(
                    cluster_data['order_value'].sum() / self.df['order_value'].sum() * 100, 1
                )

            # Auto-label based on characteristics
            label = self._auto_label_cluster(characteristics)

            # Generate recommendations
            recommendations = self._generate_cluster_recommendations(label, characteristics)

            profiles.append(ClusterProfile(
                cluster_id=cluster_id,
                size=size,
                percentage=round(size / total * 100, 1),
                characteristics=characteristics,
                label=label,
                recommendations=recommendations
            ))

        return profiles

    def _auto_label_cluster(self, characteristics: Dict[str, float]) -> str:
        """Automatically label cluster based on characteristics"""
        order_value = characteristics.get('order_value', 0)
        days_since = characteristics.get('days_since_order', 0)
        revenue_share = characteristics.get('revenue_share', 0)

        if revenue_share > 30 and order_value > 150:
            return "VIP/Champions"
        elif revenue_share > 15 and days_since < 30:
            return "Loyal Customers"
        elif days_since > 90:
            return "At Risk/Churning"
        elif order_value < 50:
            return "Price Sensitive"
        else:
            return "Regular Customers"

    def _generate_cluster_recommendations(self, label: str, chars: Dict) -> List[str]:
        """Generate actionable recommendations for cluster"""
        recommendations = {
            "VIP/Champions": [
                "Implement exclusive VIP loyalty program",
                "Offer early access to new products",
                "Assign dedicated account manager"
            ],
            "Loyal Customers": [
                "Cross-sell complementary products",
                "Encourage referral program participation",
                "Send personalized recommendations"
            ],
            "At Risk/Churning": [
                "Send win-back email campaign",
                "Offer exclusive comeback discount",
                "Survey to understand disengagement"
            ],
            "Price Sensitive": [
                "Target with flash sales and deals",
                "Highlight value bundles",
                "Consider tiered pricing"
            ],
            "Regular Customers": [
                "Nurture toward loyalty program",
                "A/B test promotional strategies",
                "Gather feedback for improvement"
            ]
        }
        return recommendations.get(label, ["Analyze segment further"])

    def find_similar_customers(self, customer_features: np.ndarray, n_neighbors: int = 5) -> List[int]:
        """Find similar customers using k-NN"""
        if self.knn_model is None:
            X = self.prepare_features()
            self.knn_model = NearestNeighbors(n_neighbors=n_neighbors, metric='euclidean')
            self.knn_model.fit(X)

        # Scale the query features
        query = self.scaler.transform(customer_features.reshape(1, -1))

        distances, indices = self.knn_model.kneighbors(query)

        return indices[0].tolist()

    def get_cluster_comparison(self) -> pd.DataFrame:
        """Get a comparison table of all clusters"""
        if 'cluster' not in self.df.columns:
            raise ValueError("Run clustering first!")

        comparison = []
        for cluster_id in sorted(self.df['cluster'].unique()):
            cluster_data = self.df[self.df['cluster'] == cluster_id]

            row = {'cluster': cluster_id, 'size': len(cluster_data)}

            for col in self.feature_cols:
                row[f'{col}_mean'] = round(cluster_data[col].mean(), 2)

            if 'order_value' in self.df.columns:
                row['total_revenue'] = round(cluster_data['order_value'].sum(), 2)

            comparison.append(row)

        return pd.DataFrame(comparison)
