"""
Prediction Tools - Churn Prediction and Risk Scoring
=====================================================
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Tuple, Optional
from dataclasses import dataclass
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    precision_recall_curve, f1_score
)


@dataclass
class ChurnPrediction:
    """Churn prediction for a customer"""
    customer_id: str
    churn_probability: float
    risk_level: str  # HIGH, MEDIUM, LOW
    top_risk_factors: List[Tuple[str, float]]
    recommended_actions: List[str]


@dataclass
class ModelMetrics:
    """Model performance metrics"""
    accuracy: float
    precision: float
    recall: float
    f1: float
    auc_roc: float
    confusion_matrix: List[List[int]]


class ChurnPredictor:
    """
    Churn Prediction System

    Provides:
    - Churn definition and labeling
    - Model training (Random Forest, Gradient Boosting, Logistic Regression)
    - Risk scoring
    - Feature importance analysis
    - Actionable recommendations
    """

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.model = None
        self.scaler = StandardScaler()
        self.feature_cols = []
        self.label_encoders = {}

    def define_churn(self, days_threshold: int = 90, churn_col: str = None) -> pd.DataFrame:
        """Define churn based on recency or existing column"""
        if churn_col and churn_col in self.df.columns:
            self.df['is_churned'] = self.df[churn_col].astype(int)
        elif 'days_since_order' in self.df.columns:
            self.df['is_churned'] = (self.df['days_since_order'] > days_threshold).astype(int)
        elif 'segment' in self.df.columns:
            self.df['is_churned'] = (self.df['segment'] == 'at_risk').astype(int)
        else:
            # Random assignment for demo
            np.random.seed(42)
            self.df['is_churned'] = np.random.choice([0, 1], size=len(self.df), p=[0.8, 0.2])

        churn_rate = self.df['is_churned'].mean() * 100
        return self.df, f"Churn defined. Rate: {churn_rate:.1f}%"

    def prepare_features(self, feature_cols: List[str] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare features for model training"""
        if feature_cols is None:
            # Default features for churn prediction
            potential_features = [
                'order_value', 'items_purchased', 'session_duration_sec',
                'pages_viewed', 'days_since_order', 'customer_tenure_days',
                'satisfaction_score', 'discount_amount'
            ]
            feature_cols = [f for f in potential_features if f in self.df.columns]

        self.feature_cols = feature_cols

        # Handle categorical variables
        df_features = self.df[feature_cols].copy()

        for col in df_features.select_dtypes(include=['object']).columns:
            le = LabelEncoder()
            df_features[col] = le.fit_transform(df_features[col].astype(str))
            self.label_encoders[col] = le

        # Fill missing values
        df_features = df_features.fillna(df_features.median())

        X = df_features.values
        y = self.df['is_churned'].values

        # Scale features
        X_scaled = self.scaler.fit_transform(X)

        return X_scaled, y

    def train_model(self, model_type: str = 'random_forest', **kwargs) -> ModelMetrics:
        """Train churn prediction model"""
        X, y = self.prepare_features(kwargs.get('features'))

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # Select model
        if model_type == 'random_forest':
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                class_weight='balanced'
            )
        elif model_type == 'gradient_boosting':
            self.model = GradientBoostingClassifier(
                n_estimators=100,
                max_depth=5,
                random_state=42
            )
        elif model_type == 'logistic_regression':
            self.model = LogisticRegression(
                random_state=42,
                class_weight='balanced',
                max_iter=1000
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")

        # Train
        self.model.fit(X_train, y_train)

        # Evaluate
        y_pred = self.model.predict(X_test)
        y_prob = self.model.predict_proba(X_test)[:, 1]

        metrics = ModelMetrics(
            accuracy=round(self.model.score(X_test, y_test) * 100, 2),
            precision=round(classification_report(y_test, y_pred, output_dict=True)['1']['precision'] * 100, 2),
            recall=round(classification_report(y_test, y_pred, output_dict=True)['1']['recall'] * 100, 2),
            f1=round(f1_score(y_test, y_pred) * 100, 2),
            auc_roc=round(roc_auc_score(y_test, y_prob) * 100, 2),
            confusion_matrix=confusion_matrix(y_test, y_pred).tolist()
        )

        return metrics

    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance from trained model"""
        if self.model is None:
            raise ValueError("Train model first!")

        if hasattr(self.model, 'feature_importances_'):
            importance = self.model.feature_importances_
        elif hasattr(self.model, 'coef_'):
            importance = np.abs(self.model.coef_[0])
        else:
            return {}

        feature_importance = dict(zip(self.feature_cols, importance))
        return dict(sorted(feature_importance.items(), key=lambda x: x[1], reverse=True))

    def predict_churn(self, customer_data: pd.DataFrame = None) -> List[ChurnPrediction]:
        """Predict churn for customers"""
        if self.model is None:
            raise ValueError("Train model first!")

        if customer_data is None:
            customer_data = self.df

        # Prepare features
        df_features = customer_data[self.feature_cols].copy()
        for col, le in self.label_encoders.items():
            if col in df_features.columns:
                df_features[col] = le.transform(df_features[col].astype(str))
        df_features = df_features.fillna(df_features.median())

        X = self.scaler.transform(df_features.values)

        # Predict
        probabilities = self.model.predict_proba(X)[:, 1]

        # Get feature importance for explanations
        feature_importance = self.get_feature_importance()
        top_features = list(feature_importance.keys())[:5]

        predictions = []
        for i, (idx, row) in enumerate(customer_data.iterrows()):
            prob = probabilities[i]

            # Determine risk level
            if prob >= 0.7:
                risk_level = "HIGH"
            elif prob >= 0.4:
                risk_level = "MEDIUM"
            else:
                risk_level = "LOW"

            # Get top risk factors for this customer
            risk_factors = []
            for feature in top_features:
                if feature in row.index:
                    risk_factors.append((feature, round(float(row[feature]), 2)))

            # Get recommendations based on risk level
            recommendations = self._get_recommendations(risk_level, risk_factors)

            customer_id = row.get('customer_id', f'customer_{i}')

            predictions.append(ChurnPrediction(
                customer_id=str(customer_id),
                churn_probability=round(prob, 3),
                risk_level=risk_level,
                top_risk_factors=risk_factors,
                recommended_actions=recommendations
            ))

        return predictions

    def _get_recommendations(self, risk_level: str, risk_factors: List[Tuple[str, float]]) -> List[str]:
        """Generate recommendations based on risk level and factors"""
        base_recommendations = {
            "HIGH": [
                "Send personalized win-back email with exclusive offer",
                "Trigger immediate customer success outreach",
                "Offer loyalty bonus or points multiplier"
            ],
            "MEDIUM": [
                "Include in re-engagement campaign",
                "Send personalized product recommendations",
                "Offer satisfaction survey with incentive"
            ],
            "LOW": [
                "Continue standard nurturing campaigns",
                "Include in loyalty program communications",
                "Monitor for engagement changes"
            ]
        }

        recommendations = base_recommendations.get(risk_level, [])

        # Add factor-specific recommendations
        for factor, value in risk_factors[:2]:
            if factor == 'days_since_order' and value > 60:
                recommendations.append("Time-sensitive: Consider flash sale offer")
            elif factor == 'satisfaction_score' and value < 3:
                recommendations.append("Address satisfaction issues with direct outreach")
            elif factor == 'session_duration_sec' and value < 60:
                recommendations.append("Improve engagement with personalized content")

        return recommendations[:5]

    def get_risk_segments(self) -> Dict[str, Dict]:
        """Segment customers by churn risk"""
        if self.model is None:
            self.train_model()

        predictions = self.predict_churn()

        segments = {
            "HIGH": {"count": 0, "customers": [], "avg_probability": []},
            "MEDIUM": {"count": 0, "customers": [], "avg_probability": []},
            "LOW": {"count": 0, "customers": [], "avg_probability": []}
        }

        for pred in predictions:
            segments[pred.risk_level]["count"] += 1
            segments[pred.risk_level]["customers"].append(pred.customer_id)
            segments[pred.risk_level]["avg_probability"].append(pred.churn_probability)

        # Calculate averages
        for level in segments:
            probs = segments[level]["avg_probability"]
            segments[level]["avg_probability"] = round(np.mean(probs) if probs else 0, 3)
            segments[level]["customers"] = segments[level]["customers"][:10]  # Limit sample

        return segments

    def get_summary_stats(self) -> Dict[str, Any]:
        """Get summary statistics for churn analysis"""
        if 'is_churned' not in self.df.columns:
            self.define_churn()

        churned = self.df[self.df['is_churned'] == 1]
        active = self.df[self.df['is_churned'] == 0]

        summary = {
            'total_customers': len(self.df),
            'churned_customers': len(churned),
            'active_customers': len(active),
            'churn_rate': round(len(churned) / len(self.df) * 100, 2)
        }

        if 'order_value' in self.df.columns:
            summary['churned_revenue_at_risk'] = round(churned['order_value'].sum(), 2)
            summary['avg_churned_order_value'] = round(churned['order_value'].mean(), 2)
            summary['avg_active_order_value'] = round(active['order_value'].mean(), 2)

        return summary
