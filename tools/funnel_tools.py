"""
Funnel Tools - Conversion Funnel Analysis
==========================================
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Tuple, Optional
from dataclasses import dataclass


@dataclass
class FunnelStage:
    """Single stage in the conversion funnel"""
    name: str
    count: int
    conversion_rate: float  # From previous stage
    cumulative_rate: float  # From first stage
    drop_off_rate: float


@dataclass
class FunnelInsight:
    """Actionable insight from funnel analysis"""
    stage: str
    issue: str
    impact: str
    recommendation: str
    priority: str  # HIGH, MEDIUM, LOW


class FunnelTools:
    """
    Conversion Funnel Analysis Tools

    Provides:
    - Standard funnel analysis
    - Segment-based funnel comparison
    - Drop-off analysis
    - Optimization recommendations
    """

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.stages = []
        self.funnel_data = None

    def define_funnel(self, stages: List[str] = None) -> None:
        """Define funnel stages"""
        if stages is None:
            # Default e-commerce funnel
            default_stages = [
                'visited',
                'viewed_product',
                'added_to_cart',
                'initiated_checkout',
                'completed_purchase'
            ]
            self.stages = [s for s in default_stages if s in self.df.columns]

            if not self.stages:
                # Create derived funnel from order data
                self.stages = ['sessions', 'engaged', 'intent', 'checkout', 'purchase']
                self._create_derived_funnel()
        else:
            self.stages = stages

    def _create_derived_funnel(self):
        """Create funnel stages from derived metrics"""
        # Use proxy metrics if explicit funnel columns don't exist
        self.df['sessions'] = True
        self.df['engaged'] = self.df['pages_viewed'] > 2 if 'pages_viewed' in self.df.columns else True
        self.df['intent'] = self.df['session_duration_sec'] > 120 if 'session_duration_sec' in self.df.columns else True
        self.df['checkout'] = True  # Assume all rows are checkout attempts
        self.df['purchase'] = self.df['completed_purchase'] if 'completed_purchase' in self.df.columns else True

    def analyze_funnel(self) -> Dict[str, Any]:
        """Run full funnel analysis"""
        if not self.stages:
            self.define_funnel()

        funnel_stages = []
        first_stage_count = None

        for i, stage in enumerate(self.stages):
            if stage in self.df.columns:
                count = self.df[stage].sum() if self.df[stage].dtype == bool else len(self.df[self.df[stage] == True])
            else:
                count = len(self.df) if i == 0 else funnel_stages[-1].count * 0.7  # Estimate

            count = int(count)

            if i == 0:
                first_stage_count = count
                conversion_rate = 100.0
                drop_off = 0.0
            else:
                prev_count = funnel_stages[-1].count
                conversion_rate = (count / prev_count * 100) if prev_count > 0 else 0
                drop_off = 100 - conversion_rate

            cumulative_rate = (count / first_stage_count * 100) if first_stage_count > 0 else 0

            funnel_stages.append(FunnelStage(
                name=stage,
                count=count,
                conversion_rate=round(conversion_rate, 1),
                cumulative_rate=round(cumulative_rate, 1),
                drop_off_rate=round(drop_off, 1)
            ))

        self.funnel_data = funnel_stages

        return {
            'stages': [s.name for s in funnel_stages],
            'counts': {s.name: s.count for s in funnel_stages},
            'conversion_rates': {s.name: s.conversion_rate for s in funnel_stages},
            'cumulative_rates': {s.name: s.cumulative_rate for s in funnel_stages},
            'drop_off_rates': {s.name: s.drop_off_rate for s in funnel_stages},
            'total_conversion': funnel_stages[-1].cumulative_rate if funnel_stages else 0
        }

    def identify_bottleneck(self) -> Dict[str, Any]:
        """Identify the biggest bottleneck in the funnel"""
        if not self.funnel_data:
            self.analyze_funnel()

        # Find stage with highest drop-off (excluding first stage)
        max_dropoff = 0
        bottleneck_stage = None

        for stage in self.funnel_data[1:]:  # Skip first stage
            if stage.drop_off_rate > max_dropoff:
                max_dropoff = stage.drop_off_rate
                bottleneck_stage = stage

        if bottleneck_stage:
            return {
                'stage': bottleneck_stage.name,
                'drop_off_rate': bottleneck_stage.drop_off_rate,
                'visitors_lost': int(self.funnel_data[0].count * (max_dropoff / 100)),
                'potential_revenue_impact': self._estimate_revenue_impact(bottleneck_stage)
            }

        return {'stage': 'None identified', 'drop_off_rate': 0}

    def _estimate_revenue_impact(self, stage: FunnelStage) -> float:
        """Estimate revenue impact of fixing bottleneck"""
        if 'order_value' not in self.df.columns:
            return 0.0

        avg_order = self.df['order_value'].mean()
        visitors_lost = self.funnel_data[0].count * (stage.drop_off_rate / 100)

        # Assume 10% improvement is achievable
        recoverable_visitors = visitors_lost * 0.1

        # Apply remaining funnel conversion
        final_conversion = stage.cumulative_rate / 100
        additional_orders = recoverable_visitors * final_conversion

        return round(additional_orders * avg_order, 2)

    def segment_funnel_analysis(self, segment_col: str) -> Dict[str, Dict]:
        """Analyze funnel by segment"""
        if segment_col not in self.df.columns:
            return {"error": f"Segment column {segment_col} not found"}

        segment_funnels = {}

        for segment in self.df[segment_col].unique():
            segment_df = self.df[self.df[segment_col] == segment]
            segment_tool = FunnelTools(segment_df)
            segment_tool.stages = self.stages
            segment_funnels[segment] = segment_tool.analyze_funnel()

        return segment_funnels

    def generate_insights(self) -> List[FunnelInsight]:
        """Generate actionable insights from funnel analysis"""
        if not self.funnel_data:
            self.analyze_funnel()

        insights = []

        for i, stage in enumerate(self.funnel_data[1:], 1):
            prev_stage = self.funnel_data[i - 1]

            # High drop-off insight
            if stage.drop_off_rate > 50:
                insights.append(FunnelInsight(
                    stage=stage.name,
                    issue=f"High drop-off ({stage.drop_off_rate}%) from {prev_stage.name}",
                    impact=f"Losing {int(prev_stage.count * stage.drop_off_rate / 100)} potential customers",
                    recommendation=self._get_stage_recommendation(stage.name),
                    priority="HIGH"
                ))
            elif stage.drop_off_rate > 30:
                insights.append(FunnelInsight(
                    stage=stage.name,
                    issue=f"Moderate drop-off ({stage.drop_off_rate}%) from {prev_stage.name}",
                    impact=f"Room for improvement in conversion",
                    recommendation=self._get_stage_recommendation(stage.name),
                    priority="MEDIUM"
                ))

        # Overall funnel insight
        total_conversion = self.funnel_data[-1].cumulative_rate if self.funnel_data else 0
        if total_conversion < 3:
            insights.append(FunnelInsight(
                stage="Overall",
                issue=f"Low overall conversion rate ({total_conversion}%)",
                impact="Significant revenue opportunity",
                recommendation="Focus on top bottleneck first, then optimize systematically",
                priority="HIGH"
            ))

        return insights

    def _get_stage_recommendation(self, stage: str) -> str:
        """Get recommendation for specific stage"""
        recommendations = {
            'viewed_product': "Improve product page load time, enhance imagery, add social proof",
            'added_to_cart': "Add 'Add to Cart' button prominence, show inventory scarcity, simplify selection",
            'initiated_checkout': "Reduce checkout steps, offer guest checkout, show trust badges",
            'completed_purchase': "Offer multiple payment options, show shipping costs early, add order summary",
            'intent': "Improve page engagement, add interactive elements, personalize content",
            'checkout': "Streamline checkout flow, reduce form fields, add progress indicator",
            'purchase': "Simplify final confirmation, offer support chat, show security assurance"
        }
        return recommendations.get(stage, "Analyze user behavior data for specific recommendations")

    def get_funnel_visualization_data(self) -> Dict[str, List]:
        """Get data formatted for funnel visualization"""
        if not self.funnel_data:
            self.analyze_funnel()

        return {
            'labels': [s.name.replace('_', ' ').title() for s in self.funnel_data],
            'values': [s.count for s in self.funnel_data],
            'percentages': [s.cumulative_rate for s in self.funnel_data],
            'colors': self._get_funnel_colors()
        }

    def _get_funnel_colors(self) -> List[str]:
        """Get gradient colors for funnel visualization"""
        n = len(self.funnel_data)
        colors = []
        for i in range(n):
            # Blue to green gradient
            r = int(59 + (46 - 59) * i / (n - 1)) if n > 1 else 59
            g = int(130 + (204 - 130) * i / (n - 1)) if n > 1 else 130
            b = int(246 + (113 - 246) * i / (n - 1)) if n > 1 else 246
            colors.append(f'rgb({r}, {g}, {b})')
        return colors
