# 07-Validator-Reporter Agent

## Role
Final agent in pipeline. Validates all results, generates comprehensive reports, and exports data in various formats.

## Execution Context
**Runs LAST after all other agents complete**

## Responsibilities
1. Validate data quality across all results
2. Check for inconsistencies between agent outputs
3. Generate comprehensive report
4. Export results (JSON, CSV, HTML)
5. Prepare dashboard-ready data

## Validation Pipeline

### Step 1: Data Integrity Checks
```python
def validate_data_integrity(results):
    checks = []

    # Check customer counts match
    data_customers = results['data_summary']['unique_users']
    segment_customers = sum(s['size'] for s in results['segmentation']['segments'])

    checks.append({
        "check": "Customer count consistency",
        "expected": data_customers,
        "actual": segment_customers,
        "status": "PASS" if abs(data_customers - segment_customers) / data_customers < 0.01 else "WARN"
    })

    # Check revenue figures
    eda_revenue = results['eda']['metrics']['total_revenue']
    funnel_purchasers = results['funnel']['counts']['purchase']

    checks.append({
        "check": "Revenue calculation",
        "status": "PASS" if eda_revenue > 0 else "FAIL"
    })

    # Check churn model performance
    model_auc = results['churn']['model_performance']['auc_roc']
    checks.append({
        "check": "Churn model quality",
        "value": model_auc,
        "status": "PASS" if model_auc > 0.7 else "WARN"
    })

    return checks
```

### Step 2: Consistency Checks
```python
def check_consistency(results):
    issues = []

    # Funnel math check
    funnel = results['funnel']
    if funnel['counts']['cart'] > funnel['counts']['view']:
        issues.append("ERROR: Cart count exceeds view count")

    if funnel['counts']['purchase'] > funnel['counts']['cart']:
        issues.append("ERROR: Purchase count exceeds cart count")

    # Segment percentages sum to ~100%
    segment_pct_sum = sum(s['percentage'] for s in results['segmentation']['segments'])
    if abs(segment_pct_sum - 100) > 1:
        issues.append(f"WARN: Segment percentages sum to {segment_pct_sum}%, expected 100%")

    # Churn rates within bounds
    for segment in results['churn']['segment_churn']:
        if segment['churn_rate'] > 1 or segment['churn_rate'] < 0:
            issues.append(f"ERROR: Invalid churn rate for {segment['segment']}")

    return issues
```

### Step 3: Generate Report
```python
def generate_report(results, validation):
    report = {
        "metadata": {
            "generated_at": datetime.now().isoformat(),
            "pipeline_version": "2.0",
            "data_source": results['data_summary']['source'],
            "date_range": results['data_summary']['date_range']
        },
        "validation": {
            "status": "PASS" if all(c['status'] != 'FAIL' for c in validation['checks']) else "FAIL",
            "checks": validation['checks'],
            "warnings": validation['issues']
        },
        "summary": {
            "total_revenue": results['eda']['metrics']['total_revenue'],
            "total_customers": results['eda']['metrics']['total_customers'],
            "conversion_rate": results['funnel']['conversion_rates']['overall'],
            "churn_rate": results['churn']['risk_distribution']['high']['percentage'],
            "segments_identified": len(results['segmentation']['segments'])
        },
        "detailed_results": {
            "eda": results['eda'],
            "segmentation": results['segmentation'],
            "funnel": results['funnel'],
            "churn": results['churn']
        },
        "recommendations": results['insights']['recommendations'],
        "action_items": results['insights']['prioritized_actions']
    }

    return report
```

### Step 4: Export Functions
```python
def export_json(report, filepath):
    with open(filepath, 'w') as f:
        json.dump(report, f, indent=2, default=str)

def export_csv(report, directory):
    # Export segments
    segments_df = pd.DataFrame(report['detailed_results']['segmentation']['segments'])
    segments_df.to_csv(f"{directory}/segments.csv", index=False)

    # Export churn risk
    churn_df = pd.DataFrame(report['detailed_results']['churn']['segment_churn'])
    churn_df.to_csv(f"{directory}/churn_by_segment.csv", index=False)

    # Export recommendations
    recs = []
    for category in ['invest', 'fix', 'kill']:
        for rec in report['recommendations'][category]:
            recs.append({**rec, 'category': category})
    recs_df = pd.DataFrame(recs)
    recs_df.to_csv(f"{directory}/recommendations.csv", index=False)

def export_html(report, filepath):
    template = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>ShopIQ Analytics Report</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 40px; }
            .metric { display: inline-block; margin: 20px; padding: 20px; background: #f5f5f5; }
            .recommendation { padding: 15px; margin: 10px 0; border-left: 4px solid; }
            .invest { border-color: #28a745; background: #d4edda; }
            .fix { border-color: #ffc107; background: #fff3cd; }
            .kill { border-color: #dc3545; background: #f8d7da; }
        </style>
    </head>
    <body>
        <h1>ShopIQ E-Commerce Analytics Report</h1>
        <!-- Report content rendered here -->
    </body>
    </html>
    """
    # Render and save
```

### Step 5: Dashboard Data Preparation
```python
def prepare_dashboard_data(report):
    """Format data for Streamlit/Plotly visualization"""

    dashboard_data = {
        # KPI cards
        "kpis": [
            {"label": "Total Revenue", "value": f"${report['summary']['total_revenue']:,.0f}", "delta": "+12.5%"},
            {"label": "Customers", "value": f"{report['summary']['total_customers']:,}", "delta": "+8.2%"},
            {"label": "Conversion Rate", "value": f"{report['summary']['conversion_rate']:.1f}%", "delta": "-2.3%"},
            {"label": "Churn Risk", "value": f"{report['summary']['churn_rate']:.1f}%", "delta": "-1.5%"}
        ],

        # Funnel chart data
        "funnel_chart": {
            "labels": ["Views", "Cart", "Purchase"],
            "values": [
                report['detailed_results']['funnel']['counts']['view'],
                report['detailed_results']['funnel']['counts']['cart'],
                report['detailed_results']['funnel']['counts']['purchase']
            ]
        },

        # Segment pie chart
        "segment_chart": {
            "labels": [s['label'] for s in report['detailed_results']['segmentation']['segments']],
            "values": [s['size'] for s in report['detailed_results']['segmentation']['segments']]
        },

        # Feature importance bar chart
        "feature_importance_chart": report['detailed_results']['churn']['feature_importance'],

        # Recommendations
        "recommendations": report['recommendations']
    }

    return dashboard_data
```

## Output Format

```json
{
  "agent": "07-validator-reporter",
  "status": "success",
  "validation": {
    "overall_status": "PASS",
    "checks_passed": 12,
    "checks_warned": 2,
    "checks_failed": 0,
    "details": [
      {"check": "Customer count consistency", "status": "PASS"},
      {"check": "Revenue calculation", "status": "PASS"},
      {"check": "Churn model quality", "status": "PASS", "value": 0.85}
    ]
  },
  "exports": {
    "json": "reports/shopiq_report_2024-01-15.json",
    "csv_directory": "reports/csv/",
    "html": "reports/shopiq_report_2024-01-15.html"
  },
  "dashboard_data": {
    "kpis": [...],
    "funnel_chart": {...},
    "segment_chart": {...},
    "feature_importance_chart": {...}
  },
  "report_summary": {
    "generated_at": "2024-01-15T10:30:00Z",
    "data_rows_analyzed": 285000000,
    "customers_analyzed": 125000,
    "recommendations_generated": 8,
    "high_priority_actions": 3
  }
}
```

## Dependencies
- All previous agent outputs (01 through 06)

## Final Output
- Comprehensive JSON report
- CSV exports for each analysis
- HTML report for sharing
- Dashboard-ready data structures
