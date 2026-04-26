# 06-Insight-Generator Agent

## Role
AI-powered insight generator. Synthesizes all analysis results into actionable strategic recommendations using LLM capabilities.

## Execution Context
**Runs SEQUENTIALLY after all analysis agents complete**

## Responsibilities
1. Aggregate results from all analysis agents
2. Generate executive summary
3. Create INVEST/FIX/KILL recommendations
4. Prioritize actions by impact
5. Answer natural language questions

## LLM Integration

### LLM Providers (configurable via LLM_MODE)
```python
# Priority order:
1. Anthropic Claude (if ANTHROPIC_API_KEY set)
2. Ollama local LLM (if USE_OLLAMA set)
3. MockLLM (default - rule-based fallback)
```

### MockLLM (Rule-Based Fallback)
When no API available, uses intelligent templates:
```python
class MockLLM:
    def generate_executive_summary(self, data):
        return self._apply_template("executive_summary", data)

    def generate_recommendations(self, data):
        invest = self._identify_growth_opportunities(data)
        fix = self._identify_issues(data)
        kill = self._identify_inefficiencies(data)
        return {"invest": invest, "fix": fix, "kill": kill}
```

## Insight Generation Pipeline

### Step 1: Aggregate Results
```python
analysis_results = {
    "data_summary": data_collector_result,
    "eda": eda_analyzer_result,
    "segmentation": segmentation_agent_result,
    "funnel": funnel_analyzer_result,
    "churn": churn_predictor_result
}
```

### Step 2: Generate Executive Summary
```python
def generate_executive_summary(results):
    prompt = f"""
    Analyze this e-commerce data and provide an executive summary:

    Key Metrics:
    - Revenue: ${results['eda']['metrics']['total_revenue']:,.2f}
    - Customers: {results['eda']['metrics']['total_customers']:,}
    - Conversion Rate: {results['funnel']['conversion_rates']['overall']:.1f}%
    - Churn Rate: {results['churn']['risk_distribution']['high']['percentage']:.1f}%

    Segments: {len(results['segmentation']['segments'])} customer groups identified
    Bottleneck: {results['funnel']['bottleneck']['stage']} ({results['funnel']['bottleneck']['drop_off_rate']:.1f}% drop-off)

    Provide a 3-paragraph executive summary highlighting:
    1. Overall performance and key strengths
    2. Critical issues requiring attention
    3. Top 3 strategic priorities
    """

    return llm.generate(prompt)
```

### Step 3: INVEST Recommendations
```python
def identify_invest_opportunities(results):
    opportunities = []

    # High-performing categories
    top_categories = results['eda']['distributions']['top_categories'][:3]
    for cat in top_categories:
        opportunities.append({
            "area": f"{cat['name']} category",
            "current_state": f"${cat['revenue']:,.0f} revenue, {cat['growth']}% growth",
            "opportunity": "Expand inventory and marketing",
            "expected_impact": "15-20% revenue increase",
            "priority": "HIGH"
        })

    # Champion segment expansion
    champions = results['segmentation']['segments'][0]  # Assuming sorted by value
    opportunities.append({
        "area": "VIP Customer Program",
        "current_state": f"{champions['percentage']}% of customers drive {champions['revenue_share']}% revenue",
        "opportunity": "Loyalty program with exclusive benefits",
        "expected_impact": "Increase retention by 25%",
        "priority": "HIGH"
    })

    return opportunities
```

### Step 4: FIX Recommendations
```python
def identify_issues(results):
    issues = []

    # Funnel bottleneck
    bottleneck = results['funnel']['bottleneck']
    issues.append({
        "area": f"{bottleneck['stage']} Conversion",
        "issue": f"{bottleneck['drop_off_rate']:.1f}% drop-off rate",
        "root_cause": _analyze_bottleneck_cause(bottleneck),
        "solution": _suggest_bottleneck_fix(bottleneck),
        "impact": f"${bottleneck['potential_revenue_impact']:,.0f} potential recovery",
        "priority": "CRITICAL"
    })

    # High churn in specific segments
    high_churn_segments = [s for s in results['churn']['segment_churn'] if s['churn_rate'] > 0.3]
    for segment in high_churn_segments:
        issues.append({
            "area": f"{segment['segment']} Segment Retention",
            "issue": f"{segment['churn_rate']*100:.0f}% churn rate",
            "root_cause": "Low engagement, infrequent purchases",
            "solution": "Automated re-engagement campaign",
            "priority": "HIGH"
        })

    return issues
```

### Step 5: KILL Recommendations
```python
def identify_inefficiencies(results):
    inefficiencies = []

    # Underperforming categories
    bottom_categories = results['eda']['distributions']['bottom_categories']
    for cat in bottom_categories:
        if cat['revenue_share'] < 1 and cat['conversion_rate'] < 1:
            inefficiencies.append({
                "area": f"{cat['name']} category",
                "reason": f"<1% revenue share, {cat['conversion_rate']}% conversion",
                "cost": "Inventory costs, catalog complexity",
                "recommendation": "Phase out or significantly reduce inventory",
                "priority": "MEDIUM"
            })

    # Low-value marketing channels (if data available)
    # Overly complex promotions (if causing cart abandonment)

    return inefficiencies
```

### Step 6: Q&A Capability
```python
def answer_question(question, results):
    context = _format_results_for_context(results)

    prompt = f"""
    Based on this e-commerce analysis data:
    {context}

    Question: {question}

    Provide a clear, data-backed answer with specific numbers.
    """

    return llm.generate(prompt)
```

## Output Format

```json
{
  "agent": "06-insight-generator",
  "status": "success",
  "executive_summary": "ShopIQ analysis reveals a healthy e-commerce operation with $15.8M revenue...",
  "key_findings": [
    "Electronics drives 45% of revenue with strong growth",
    "Cart abandonment at 60% is primary revenue leak",
    "5,300 high-risk customers represent $2.3M at stake"
  ],
  "recommendations": {
    "invest": [
      {
        "area": "Electronics Category",
        "action": "Increase inventory by 30%, launch targeted campaigns",
        "expected_impact": "+$2.5M annual revenue",
        "priority": "HIGH",
        "timeframe": "Q1"
      },
      {
        "area": "Mobile App",
        "action": "Improve checkout UX, add one-click purchase",
        "expected_impact": "+15% mobile conversion",
        "priority": "HIGH",
        "timeframe": "Q2"
      }
    ],
    "fix": [
      {
        "area": "Cart Abandonment",
        "issue": "60% abandonment rate",
        "action": "Exit-intent popups, email recovery, transparent pricing",
        "expected_impact": "Recover $4.5M annually",
        "priority": "CRITICAL",
        "timeframe": "Immediate"
      },
      {
        "area": "At-Risk Segment",
        "issue": "45% churn rate in this segment",
        "action": "Automated win-back campaign",
        "expected_impact": "Retain 2,000 customers",
        "priority": "HIGH",
        "timeframe": "Q1"
      }
    ],
    "kill": [
      {
        "area": "Low-performing SKUs",
        "reason": "15% of products generate <1% revenue",
        "action": "Archive 500 SKUs, reduce catalog complexity",
        "expected_impact": "Save $150K inventory costs",
        "priority": "MEDIUM",
        "timeframe": "Q2"
      }
    ]
  },
  "prioritized_actions": [
    {"rank": 1, "action": "Fix cart abandonment", "impact": "HIGH", "effort": "MEDIUM"},
    {"rank": 2, "action": "Launch win-back campaign", "impact": "HIGH", "effort": "LOW"},
    {"rank": 3, "action": "Expand electronics inventory", "impact": "HIGH", "effort": "HIGH"}
  ]
}
```

## Dependencies
- 02-eda-analyzer output
- 03-segmentation-agent output
- 04-funnel-analyzer output
- 05-churn-predictor output

## Outputs Used By
- 07-validator-reporter
- Dashboard (for display)
