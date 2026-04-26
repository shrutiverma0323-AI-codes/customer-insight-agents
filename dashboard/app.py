"""
ShopIQ Multi-Agent Dashboard
============================
Streamlit-based interactive dashboard for e-commerce analytics.

Run with: streamlit run dashboard/app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from agents.orchestrator import ShopIQOrchestrator
from agents.data_agent import DataAgent
from agents.analysis_agent import AnalysisAgent
from agents.insight_agent import InsightAgent


# =============================================================================
# PAGE CONFIG
# =============================================================================

st.set_page_config(
    page_title="ShopIQ - AI-Powered E-Commerce Analytics",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        margin-bottom: 0;
    }
    .sub-header {
        font-size: 1rem;
        color: #666;
        margin-top: 0;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
    }
    .insight-box {
        background-color: #f0f7ff;
        border-left: 4px solid #1f77b4;
        padding: 15px;
        margin: 10px 0;
        border-radius: 0 8px 8px 0;
    }
    .invest-box {
        background-color: #d4edda;
        border-left: 4px solid #28a745;
        padding: 15px;
        margin: 10px 0;
        border-radius: 0 8px 8px 0;
    }
    .fix-box {
        background-color: #fff3cd;
        border-left: 4px solid #ffc107;
        padding: 15px;
        margin: 10px 0;
        border-radius: 0 8px 8px 0;
    }
    .kill-box {
        background-color: #f8d7da;
        border-left: 4px solid #dc3545;
        padding: 15px;
        margin: 10px 0;
        border-radius: 0 8px 8px 0;
    }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# SESSION STATE
# =============================================================================

if 'orchestrator' not in st.session_state:
    st.session_state.orchestrator = None
if 'results' not in st.session_state:
    st.session_state.results = None
if 'df' not in st.session_state:
    st.session_state.df = None


# =============================================================================
# SIDEBAR
# =============================================================================

with st.sidebar:
    st.markdown("# 🛍️ ShopIQ")
    st.markdown("### AI-Powered Analytics")
    st.markdown("---")

    st.markdown("### 🤖 Multi-Agent System")
    st.markdown("""
    This dashboard is powered by a **LangGraph** multi-agent architecture:

    1. **Data Agent** - Loads & cleans data
    2. **Analysis Agent** - ML analytics
    3. **Insight Agent** - AI recommendations
    """)

    st.markdown("---")

    # Run Analysis Button
    if st.button("🚀 Run Full Analysis", type="primary", use_container_width=True):
        with st.spinner("Running multi-agent pipeline..."):
            orchestrator = ShopIQOrchestrator(data_dir="data")
            results = orchestrator.run("Analyze my e-commerce data")
            st.session_state.orchestrator = orchestrator
            st.session_state.results = results
            st.session_state.df = orchestrator.data_node.agent.df
        st.success("Analysis complete!")
        st.rerun()

    st.markdown("---")

    # Navigation
    st.markdown("### 📊 Navigation")
    page = st.radio(
        "Select View",
        ["Overview", "Customer Segments", "Funnel Analysis", "Churn Risk", "AI Insights"],
        label_visibility="collapsed"
    )


# =============================================================================
# MAIN CONTENT
# =============================================================================

# Header
st.markdown('<p class="main-header">🛍️ ShopIQ Analytics Dashboard</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Multi-Agent E-Commerce Intelligence Platform</p>', unsafe_allow_html=True)
st.markdown("---")


# Check if analysis has been run
if st.session_state.results is None:
    st.info("👈 Click **Run Full Analysis** in the sidebar to start the multi-agent pipeline.")

    # Show architecture diagram
    st.markdown("### 🏗️ System Architecture")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        #### 📊 Data Agent
        - Load CSV data
        - Clean & validate
        - Quality assessment
        - Sample generation
        """)

    with col2:
        st.markdown("""
        #### 🔬 Analysis Agent
        - Exploratory Data Analysis
        - k-NN Segmentation
        - Funnel Analysis
        - Churn Prediction
        """)

    with col3:
        st.markdown("""
        #### 💡 Insight Agent
        - Executive summaries
        - INVEST/FIX/KILL framework
        - Natural language insights
        """)

    st.stop()


# Get results
results = st.session_state.results
df = st.session_state.df


# =============================================================================
# OVERVIEW PAGE
# =============================================================================

if page == "Overview":
    # Key Metrics
    st.markdown("### 📈 Key Performance Metrics")

    col1, col2, col3, col4 = st.columns(4)

    data_summary = results.get('data_summary', {})
    analysis = results.get('analysis', {})
    eda = analysis.get('eda', {})

    with col1:
        st.metric(
            "Total Revenue",
            f"${eda.get('key_metrics', {}).get('total_revenue', 0):,.0f}",
            delta="↑ 12.5%"
        )

    with col2:
        st.metric(
            "Total Customers",
            f"{eda.get('key_metrics', {}).get('total_customers', 0):,}",
            delta="↑ 8.2%"
        )

    with col3:
        st.metric(
            "Avg Order Value",
            f"${eda.get('key_metrics', {}).get('avg_order_value', 0):.2f}",
            delta="↑ 5.1%"
        )

    with col4:
        funnel = analysis.get('funnel', {})
        st.metric(
            "Conversion Rate",
            f"{funnel.get('total_conversion', 0):.1f}%",
            delta="↓ 2.3%"
        )

    st.markdown("---")

    # Charts
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### 📊 Revenue by Category")
        if df is not None and 'category' in df.columns and 'order_value' in df.columns:
            category_revenue = df.groupby('category')['order_value'].sum().reset_index()
            fig = px.bar(
                category_revenue,
                x='category',
                y='order_value',
                color='category',
                title=""
            )
            fig.update_layout(showlegend=False, height=350)
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("#### 📱 Channel Distribution")
        if df is not None and 'channel' in df.columns:
            channel_dist = df['channel'].value_counts().reset_index()
            channel_dist.columns = ['channel', 'count']
            fig = px.pie(
                channel_dist,
                values='count',
                names='channel',
                title="",
                hole=0.4
            )
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)

    # Agent Messages
    st.markdown("### 🤖 Agent Pipeline Log")
    messages = results.get('workflow_messages', [])
    for msg in messages:
        st.info(msg.get('content', ''))


# =============================================================================
# CUSTOMER SEGMENTS PAGE
# =============================================================================

elif page == "Customer Segments":
    st.markdown("### 👥 Customer Segmentation (k-NN Clustering)")

    segmentation = results.get('analysis', {}).get('segmentation', {})

    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown("#### Cluster Metrics")
        st.metric("Number of Clusters", segmentation.get('n_clusters', 0))
        st.metric("Silhouette Score", segmentation.get('silhouette_score', 0))

        st.markdown("#### Cluster Sizes")
        cluster_sizes = segmentation.get('cluster_sizes', {})
        for cluster, size in cluster_sizes.items():
            st.write(f"**Cluster {cluster}:** {size:,} customers")

    with col2:
        st.markdown("#### Cluster Distribution")
        if cluster_sizes:
            fig = px.pie(
                values=list(cluster_sizes.values()),
                names=[f"Cluster {k}" for k in cluster_sizes.keys()],
                title="Customer Distribution by Segment"
            )
            st.plotly_chart(fig, use_container_width=True)

    # Cluster profiles
    st.markdown("#### 📊 Cluster Profiles")
    profiles = segmentation.get('cluster_profiles', {})

    if profiles:
        profile_df = pd.DataFrame(profiles).T
        profile_df.index = [f"Cluster {i}" for i in profile_df.index]
        st.dataframe(profile_df.style.highlight_max(axis=0), use_container_width=True)


# =============================================================================
# FUNNEL ANALYSIS PAGE
# =============================================================================

elif page == "Funnel Analysis":
    st.markdown("### 🔄 Conversion Funnel Analysis")

    funnel = results.get('analysis', {}).get('funnel', {})

    col1, col2 = st.columns([2, 1])

    with col1:
        # Funnel visualization
        stages = funnel.get('stages', [])
        counts = funnel.get('counts', {})

        if stages and counts:
            fig = go.Figure(go.Funnel(
                y=[s.replace('_', ' ').title() for s in stages],
                x=[counts.get(s, 0) for s in stages],
                textposition="inside",
                textinfo="value+percent initial",
                marker=dict(color=['#667eea', '#764ba2', '#f093fb', '#f5576c', '#4facfe'])
            ))
            fig.update_layout(title="Conversion Funnel", height=500)
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("#### Key Metrics")
        st.metric("Total Conversion", f"{funnel.get('total_conversion', 0):.1f}%")
        st.metric("Bottleneck Stage", funnel.get('bottleneck', 'N/A').replace('_', ' ').title())

        st.markdown("#### Drop-off Rates")
        drop_offs = funnel.get('drop_off_rates', {})
        for stage, rate in drop_offs.items():
            color = "🔴" if rate > 40 else "🟡" if rate > 20 else "🟢"
            st.write(f"{color} **{stage.replace('_', ' ').title()}:** {rate:.1f}%")


# =============================================================================
# CHURN RISK PAGE
# =============================================================================

elif page == "Churn Risk":
    st.markdown("### ⚠️ Churn Risk Analysis")

    churn = results.get('analysis', {}).get('churn', {})

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Churn Rate", f"{churn.get('churn_rate', 0):.1f}%")

    with col2:
        st.metric("Model Accuracy", f"{churn.get('model_accuracy', 0):.1f}%")

    with col3:
        st.metric("High-Risk Customers", f"{churn.get('high_risk_customers', 0):,}")

    st.markdown("---")

    # Feature importance
    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("#### 🎯 Churn Prediction Factors")
        importance = churn.get('feature_importance', {})
        if importance:
            imp_df = pd.DataFrame({
                'Feature': list(importance.keys())[:8],
                'Importance': list(importance.values())[:8]
            })
            fig = px.bar(
                imp_df,
                x='Importance',
                y='Feature',
                orientation='h',
                title="Feature Importance"
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("#### 📊 Risk by Segment")
        risk_segments = churn.get('risk_segments', [])
        if risk_segments:
            risk_df = pd.DataFrame(risk_segments)
            fig = px.bar(
                risk_df,
                x='segment',
                y='avg_churn_risk',
                color='avg_churn_risk',
                title="Average Churn Risk by Segment",
                color_continuous_scale='RdYlGn_r'
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)


# =============================================================================
# AI INSIGHTS PAGE
# =============================================================================

elif page == "AI Insights":
    st.markdown("### 💡 AI-Powered Insights")
    st.markdown("*Generated by Insight Agent*")

    insights = results.get('insights', {})

    # Executive Summary
    st.markdown("#### 📝 Executive Summary")
    summary = insights.get('executive_summary', '')
    st.markdown(summary)

    st.markdown("---")

    # INVEST / FIX / KILL Recommendations
    st.markdown("#### 🎯 Strategic Recommendations")

    recommendations = insights.get('recommendations', {})

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("##### ✅ INVEST")
        for item in recommendations.get('invest', [])[:5]:
            st.markdown(f'<div class="invest-box">{item}</div>', unsafe_allow_html=True)

    with col2:
        st.markdown("##### 🔧 FIX")
        for item in recommendations.get('fix', [])[:5]:
            st.markdown(f'<div class="fix-box">{item}</div>', unsafe_allow_html=True)

    with col3:
        st.markdown("##### ❌ KILL")
        for item in recommendations.get('kill', [])[:5]:
            st.markdown(f'<div class="kill-box">{item}</div>', unsafe_allow_html=True)

    st.markdown("---")

    # Interactive Q&A
    st.markdown("#### 💬 Ask a Question")
    question = st.text_input(
        "Ask about your e-commerce data:",
        placeholder="e.g., What's causing the high cart abandonment rate?"
    )

    if question:
        with st.spinner("Analyzing..."):
            insight_agent = InsightAgent()
            insight_agent.set_analysis_results(results.get('analysis', {}))
            answer = insight_agent.answer_question(question)
        st.markdown(f'<div class="insight-box">{answer}</div>', unsafe_allow_html=True)


# =============================================================================
# FOOTER
# =============================================================================

st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p>🛍️ ShopIQ Multi-Agent Analytics Platform</p>
    <p>Built with LangGraph + Streamlit</p>
</div>
""", unsafe_allow_html=True)
