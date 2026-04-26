# Customer Insight Agents

> AI-Powered Customer Insight Platform
> Built with LangGraph Parallel-Sequential Hybrid Architecture

---

**📢 This is an updated version of [user-behavior-analytics](https://github.com/shrutiverma0323-AI-codes/user-behavior-analytics)**

---

## Screenshots

| Dashboard Overview | Customer Segmentation |
|:------------------:|:---------------------:|
| ![Dashboard](docs/screenshots/01-dashboard-overview.png) | ![Segmentation](docs/screenshots/02-segmentation.png) |

| Funnel Analysis | Strategic Recommendations |
|:---------------:|:-------------------------:|
| ![Funnel](docs/screenshots/03-funnel-analysis.png) | ![Recommendations](docs/screenshots/04-recommendations.png) |

## What This Project Demonstrates

This project showcases modern AI engineering with a 7-agent pipeline:

| Skill | Implementation |
|-------|---------------|
| **Multi-Agent Architecture** | LangGraph orchestrator with 7 specialized agents |
| **Parallel Execution** | ThreadPoolExecutor for concurrent analysis |
| **ML/Analytics** | K-Means clustering, Random Forest, funnel analysis |
| **Real Data Support** | Kaggle e-commerce dataset (285M events) |
| **Offline Operation** | MockLLM for API-free development |

## Architecture

```
                  CUSTOMER INSIGHT MULTI-AGENT PIPELINE
                   Parallel-Sequential Hybrid

  Phase 1 (Sequential)
  ┌─────────────────────────────────────────────────────────────┐
  │  01-DATA-COLLECTOR                                          │
  │  Load Kaggle/Generated data, clean, create user features    │
  └─────────────────────────────┬───────────────────────────────┘
                                │
  Phase 2 (PARALLEL)            │
          ┌─────────────────────┼─────────────────────┐
          │                     │                     │
          ▼                     ▼                     ▼
     ┌────────┐          ┌───────────┐         ┌────────┐
     │02-EDA  │          │03-SEGMENT │         │04-FUNNEL│
     │        │          │           │         │        │
     │Metrics │          │K-Means    │         │Convert │
     │Distrib │          │Profiling  │         │Dropoff │
     └────────┘          └───────────┘         └────────┘
          │                     │                     │
          └─────────────────────┼─────────────────────┘
                                │
  Phase 3 (Sequential)          ▼
  ┌─────────────────────────────────────────────────────────────┐
  │  05-CHURN-PREDICTOR                                         │
  │  Random Forest model, risk scoring (uses segment results)   │
  └─────────────────────────────┬───────────────────────────────┘
                                │
  Phase 4 (Sequential)          ▼
  ┌─────────────────────────────────────────────────────────────┐
  │  06-INSIGHT-GENERATOR                                       │
  │  LLM-powered insights, INVEST/FIX/KILL recommendations      │
  └─────────────────────────────┬───────────────────────────────┘
                                │
  Phase 5 (Sequential)          ▼
  ┌─────────────────────────────────────────────────────────────┐
  │  07-VALIDATOR-REPORTER                                      │
  │  Validate all results, generate final report                │
  └─────────────────────────────────────────────────────────────┘
```

## Quick Start

### 1. Setup

```bash
cd customer-insight-agents

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Get Data (Optional)

For real Kaggle e-commerce data:

1. Download from: https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store
2. Place `2019-Oct.csv` and `2019-Nov.csv` in `data/raw/`

If no data is found, the system auto-generates realistic sample data.

### 3. Run Analysis

```bash
# CLI Analysis
python main.py

# Interactive Dashboard
python main.py --dashboard
# OR
streamlit run dashboard/app.py
```

## Project Structure

```
customer-insight-agents/
├── CLAUDE.md                   # Agent pipeline configuration
├── main.py                     # Entry point
├── requirements.txt            # Dependencies
│
├── agents/                     # Multi-Agent System
│   ├── orchestrator.py         # LangGraph parallel-sequential workflow
│   ├── data_agent.py           # Data loading, Kaggle support
│   ├── analysis_agent.py       # ML analytics (EDA, clustering, funnel)
│   ├── insight_agent.py        # AI-powered insights
│   └── pipeline/               # Agent specifications
│       ├── 00-coordinator.md
│       ├── 01-data-collector.md
│       ├── 02-eda-analyzer.md
│       ├── 03-segmentation-agent.md
│       ├── 04-funnel-analyzer.md
│       ├── 05-churn-predictor.md
│       ├── 06-insight-generator.md
│       └── 07-validator-reporter.md
│
├── tools/                      # Reusable Analytics Tools
│   ├── eda_tools.py
│   ├── clustering_tools.py
│   ├── funnel_tools.py
│   └── prediction_tools.py
│
├── dashboard/                  # Streamlit UI
│   └── app.py
│
└── data/
    ├── raw/                    # Kaggle CSV files go here
    └── processed/              # Cleaned output
```

## Agent Pipeline Details

### Phase 1: Data Collection (Sequential)

**01-data-collector** - Runs first, all other agents depend on it

- Load Kaggle e-commerce events (view, cart, purchase)
- Clean and validate data
- Create user-level features for analysis
- Handle large files with chunked reading

### Phase 2: Analysis (PARALLEL)

**CRITICAL**: These three run simultaneously using ThreadPoolExecutor

- **02-eda-analyzer**: Summary stats, distributions, correlations
- **03-segmentation-agent**: K-Means clustering with 4 customer segments
- **04-funnel-analyzer**: Conversion rates, bottleneck identification

### Phase 3: Churn Prediction (Sequential)

**05-churn-predictor** - Depends on segmentation results

- Random Forest classifier
- Feature importance ranking
- High-risk customer identification
- Churn rate calculation

### Phase 4: Insights (Sequential)

**06-insight-generator** - Synthesizes all analysis results

- Executive summary generation
- INVEST/FIX/KILL recommendations
- MockLLM for offline operation

### Phase 5: Validation (Sequential)

**07-validator-reporter** - Final quality checks

- Validate all phases completed
- Generate final report
- Export results

## Data Sources

### Kaggle E-Commerce Dataset (Primary)

- **Source**: https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store
- **Files**: 2019-Oct.csv, 2019-Nov.csv
- **Size**: ~285M events total
- **Columns**: event_time, event_type, product_id, category_id, category_code, brand, price, user_id, user_session
- **Event Types**: view, cart, purchase

### Generated Sample Data (Fallback)

If Kaggle files not found, generates realistic synthetic data:
- Matching schema to Kaggle format
- Realistic funnel conversion rates
- Multiple customer segments

## Configuration

### LLM Options

```bash
# .env file

# Default: MockLLM (works offline)
LLM_MODE=mock

# Option 1: Anthropic Claude
ANTHROPIC_API_KEY=your-key
LLM_MODE=anthropic

# Option 2: Local Ollama
USE_OLLAMA=true
OLLAMA_MODEL=llama3.2
```

### Data Configuration

```python
orchestrator.run(
    user_request="Analyze my e-commerce data",
    data_source="kaggle",  # or "generated"
    sample_size=100000     # rows to sample
)
```

## Sample Output

```
======================================================================
  Customer Insight Multi-Agent Pipeline
  Parallel-Sequential Hybrid Architecture
======================================================================

PHASE 1: Data Collection
  Loaded 100,000 rows from kaggle
  Created 5,000 user features

PHASE 2: Parallel Analysis
  Running EDA + Segmentation + Funnel SIMULTANEOUSLY
  EDA complete
  Segmentation complete: 4 clusters
  Funnel analysis complete

PHASE 3: Churn Prediction
  Churn rate: 18.2%
  High-risk customers: 450

PHASE 4: Insight Generation
  Generated 12 INVEST/FIX/KILL recommendations

PHASE 5: Validation
  All validation checks passed

======================================================================
RESULTS
======================================================================

Data Summary:
  Source: kaggle
  Rows: 100,000
  Users: 5,000

Analysis Highlights:
  Customer Segments: 4
  Conversion Rate: 5.2%
  Churn Rate: 18.2%

Recommendations:
  INVEST:
    - High-value segment (15%) drives 45% of revenue
    - Mobile channel has highest conversion

  FIX:
    - Cart abandonment at 65%
    - At-risk segment needs retention campaign

  KILL:
    - Underperforming categories (<2% conversion)
```

## Key Technical Concepts

### Parallel Execution Pattern

```python
# From orchestrator.py - Phase 2 parallel execution
with ThreadPoolExecutor(max_workers=3) as executor:
    futures = {
        executor.submit(self._run_eda, df): "eda",
        executor.submit(self._run_segmentation, df): "segmentation",
        executor.submit(self._run_funnel, df): "funnel"
    }

    results = {}
    for future in as_completed(futures):
        analysis_type = futures[future]
        results[analysis_type] = future.result()
```

### Pass-by-Result State Management

Each phase passes its results to the next phase explicitly:

```python
# Phase 2 results passed to Phase 3
churn_results = churn_agent.run(
    data=data_result,
    segments=segment_result  # From parallel phase
)
```

### LangGraph Workflow

```python
# State graph definition
workflow = StateGraph(AgentState)
workflow.add_node("data_collection", self._run_data_collection)
workflow.add_node("parallel_analysis", self._run_parallel_analysis)
workflow.add_node("churn_prediction", self._run_churn_prediction)
workflow.add_edge("data_collection", "parallel_analysis")
workflow.add_edge("parallel_analysis", "churn_prediction")
```

## Technologies

- **LangGraph** - Multi-agent orchestration with state management
- **scikit-learn** - K-Means clustering, Random Forest
- **pandas** - Data manipulation and feature engineering
- **ThreadPoolExecutor** - Parallel execution
- **Streamlit** - Interactive dashboard
- **Plotly** - Visualizations

## License

MIT License
