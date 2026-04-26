# Customer Insight Agents

## Overview

Customer Insight Agents is an AI-powered multi-agent system for e-commerce analytics. It uses a **parallel-sequential hybrid architecture** to analyze customer behavior, identify segments, track conversion funnels, and predict churn.

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    CUSTOMER INSIGHT MULTI-AGENT PIPELINE                    │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│   ┌────────────────────────────────────────────────────────────────────┐    │
│   │                    00-COORDINATOR                                   │    │
│   │         Main orchestrator, user interaction, pipeline control       │    │
│   └────────────────────────────────────────────────────────────────────┘    │
│                                    │                                         │
│                                    ▼                                         │
│   ┌────────────────────────────────────────────────────────────────────┐    │
│   │                    01-DATA-COLLECTOR                                │    │
│   │         Load dataset, clean, validate, sample                       │    │
│   └────────────────────────────────────────────────────────────────────┘    │
│                                    │                                         │
│          ┌─────────────────────────┼─────────────────────────┐              │
│          │                         │                         │              │
│          ▼                         ▼                         ▼              │
│   ┌─────────────┐          ┌─────────────┐          ┌─────────────┐        │
│   │ 02-EDA      │          │ 03-SEGMENT  │          │ 04-FUNNEL   │        │
│   │             │          │             │          │             │        │
│   │ Exploratory │          │ K-Means     │          │ Conversion  │        │
│   │ Analysis    │  ──────► │ Clustering  │  ──────► │ Analysis    │        │
│   │ Correlations│          │ Profiling   │          │ Drop-offs   │        │
│   └─────────────┘          └─────────────┘          └─────────────┘        │
│          │                         │                         │              │
│          └─────────────────────────┼─────────────────────────┘              │
│                                    │                                         │
│                                    ▼                                         │
│   ┌────────────────────────────────────────────────────────────────────┐    │
│   │                    05-CHURN-PREDICTOR                               │    │
│   │         Random Forest model, risk scoring, feature importance       │    │
│   └────────────────────────────────────────────────────────────────────┘    │
│                                    │                                         │
│                                    ▼                                         │
│   ┌────────────────────────────────────────────────────────────────────┐    │
│   │                    06-INSIGHT-GENERATOR                             │    │
│   │         LLM-powered insights, INVEST/FIX/KILL recommendations       │    │
│   └────────────────────────────────────────────────────────────────────┘    │
│                                    │                                         │
│                                    ▼                                         │
│   ┌────────────────────────────────────────────────────────────────────┐    │
│   │                    07-VALIDATOR-REPORTER                            │    │
│   │         Validate results, generate reports, export                  │    │
│   └────────────────────────────────────────────────────────────────────┘    │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Execution Strategy

### Phase 1: Data Collection (Sequential)
- **01-data-collector**: Load and clean data (MUST complete first)

### Phase 2: Analysis (PARALLEL)
Run these 3 agents **simultaneously** in a single message:
- **02-eda-analyzer**: Exploratory data analysis
- **03-segmentation-agent**: K-Means customer clustering
- **04-funnel-analyzer**: Conversion funnel analysis

### Phase 3: Prediction (Sequential)
- **05-churn-predictor**: Needs segmentation results

### Phase 4: Insights (Sequential)
- **06-insight-generator**: Needs all analysis results

### Phase 5: Reporting (Sequential)
- **07-validator-reporter**: Final validation and report

## Data Sources

### Primary Dataset: Kaggle E-Commerce Events
- Source: `data/raw/2019-Oct.csv` and `data/raw/2019-Nov.csv`
- Size: ~285M events
- Columns: `event_time`, `event_type`, `product_id`, `category_id`, `category_code`, `brand`, `price`, `user_id`, `user_session`
- Event Types: `view`, `cart`, `purchase`

### Fallback: Generated Sample Data
If Kaggle data not available, generates realistic synthetic data.

## Agent Communication Pattern

**Pass-by-Result** (not shared state):

```python
# Phase 1
data_result = Task(DataCollector, {"source": "kaggle"})

# Phase 2 - PARALLEL (single message with multiple Task calls)
eda_result, segment_result, funnel_result = Task([
    EdaAnalyzer(data_result),
    SegmentationAgent(data_result),
    FunnelAnalyzer(data_result)
])

# Phase 3
churn_result = Task(ChurnPredictor, {
    "data": data_result,
    "segments": segment_result
})

# Phase 4
insights_result = Task(InsightGenerator, {
    "eda": eda_result,
    "segments": segment_result,
    "funnel": funnel_result,
    "churn": churn_result
})

# Phase 5
report = Task(ValidatorReporter, all_results)
```

## How to Use

### Interactive Mode
```
"Analyze my e-commerce data"
"Run Customer Insight analysis"
"Generate e-commerce insights"
```

### Direct Command Mode
```
"Analyze e-commerce data from data/raw/2019-Oct.csv"
"Run churn prediction on my customer data"
```

### Dashboard Mode
```bash
streamlit run dashboard/app.py
```

## Key Outputs

### 1. EDA Report
- Key metrics (revenue, customers, AOV)
- Category performance
- Channel distribution
- Correlation analysis

### 2. Segmentation Report
- 4 customer segments with profiles
- Cluster characteristics
- Segment recommendations

### 3. Funnel Report
- Stage conversion rates
- Bottleneck identification
- Drop-off analysis

### 4. Churn Report
- Churn rate and risk scores
- Feature importance
- High-risk customer list

### 5. Strategic Recommendations
- **INVEST**: Areas to grow
- **FIX**: Issues to address
- **KILL**: Things to stop

## Configuration

### Environment Variables (.env)
```bash
# LLM Mode: mock | ollama | anthropic
LLM_MODE=mock

# Optional API Keys
ANTHROPIC_API_KEY=your-key
OLLAMA_MODEL=llama3.2
```

### Data Configuration
```python
DATA_CONFIG = {
    "source": "kaggle",  # or "generated"
    "sample_size": 100000,
    "date_range": "2019-10-01 to 2019-11-30"
}
```

## Important Rules

1. **Always run data collection first** - Other agents depend on clean data
2. **Run analysis agents in parallel** - Use single message with multiple Task calls
3. **Pass results explicitly** - Don't rely on shared state
4. **Validate before reporting** - Check data quality at each stage
5. **Use chunked reading** - Large datasets need memory-efficient loading
