#!/usr/bin/env python3
"""
ShopIQ Multi-Agent E-Commerce Analytics
=======================================

Main entry point for running the multi-agent system.

Usage:
    # Run CLI analysis
    python main.py

    # Run Streamlit dashboard
    python main.py --dashboard
    # OR
    streamlit run dashboard/app.py
"""

import argparse
import json
from pathlib import Path


def run_cli():
    """Run the multi-agent analysis via CLI"""
    print("\n" + "="*70)
    print("🛍️  ShopIQ Multi-Agent E-Commerce Analytics")
    print("   Powered by LangGraph")
    print("="*70 + "\n")

    from agents.orchestrator import ShopIQOrchestrator

    # Initialize and run
    print("📊 Initializing multi-agent orchestrator...")
    orchestrator = ShopIQOrchestrator(data_dir="data")

    print("🚀 Running analysis pipeline...\n")
    results = orchestrator.run("Analyze my e-commerce data and provide strategic recommendations")

    # Display Results
    print("\n" + "="*70)
    print("📊 ANALYSIS RESULTS")
    print("="*70)

    if results["success"]:
        print("\n✅ Analysis completed successfully!\n")

        # Data Summary
        print("📁 DATA SUMMARY")
        print("-" * 40)
        summary = results["data_summary"]
        print(f"   Total Rows: {summary.get('rows', 'N/A'):,}")
        print(f"   Total Columns: {summary.get('columns', 'N/A')}")
        print(f"   Memory: {summary.get('memory_mb', 'N/A')} MB")

        # Analysis Highlights
        print("\n🔬 ANALYSIS HIGHLIGHTS")
        print("-" * 40)
        analysis = results["analysis"]

        if analysis.get("eda"):
            eda = analysis["eda"]
            metrics = eda.get("key_metrics", {})
            print(f"   Total Revenue: ${metrics.get('total_revenue', 0):,.2f}")
            print(f"   Total Customers: {metrics.get('total_customers', 0):,}")
            print(f"   Avg Order Value: ${metrics.get('avg_order_value', 0):.2f}")

        if analysis.get("segmentation"):
            seg = analysis["segmentation"]
            print(f"\n   Customer Segments: {seg.get('n_clusters', 'N/A')}")
            print(f"   Silhouette Score: {seg.get('silhouette_score', 'N/A')}")

        if analysis.get("funnel"):
            funnel = analysis["funnel"]
            print(f"\n   Conversion Rate: {funnel.get('total_conversion', 'N/A')}%")
            print(f"   Bottleneck: {funnel.get('bottleneck', 'N/A')}")

        if analysis.get("churn"):
            churn = analysis["churn"]
            print(f"\n   Churn Rate: {churn.get('churn_rate', 'N/A')}%")
            print(f"   High Risk Customers: {churn.get('high_risk_customers', 0):,}")

        # Recommendations
        print("\n💡 STRATEGIC RECOMMENDATIONS")
        print("-" * 40)
        insights = results.get("insights", {})
        recs = insights.get("recommendations", {})

        for category in ["invest", "fix", "kill"]:
            items = recs.get(category, [])
            if items:
                emoji = {"invest": "✅", "fix": "🔧", "kill": "❌"}[category]
                print(f"\n   {emoji} {category.upper()}:")
                for item in items[:3]:
                    print(f"      • {item[:70]}...")

        # Executive Summary
        print("\n📝 EXECUTIVE SUMMARY")
        print("-" * 40)
        summary_text = insights.get("executive_summary", "")
        if summary_text:
            # Print first 800 characters
            preview = summary_text[:800].replace('\n\n', '\n')
            print(preview)
            if len(summary_text) > 800:
                print("   ... (truncated)")

    else:
        print(f"\n❌ Error: {results.get('error', 'Unknown error')}")

    print("\n" + "="*70)
    print("🏁 Analysis complete!")
    print("   Run 'streamlit run dashboard/app.py' for interactive dashboard")
    print("="*70 + "\n")

    return results


def run_dashboard():
    """Launch the Streamlit dashboard"""
    import subprocess
    import sys

    print("\n🚀 Launching ShopIQ Dashboard...")
    print("   Opening at http://localhost:8501\n")

    dashboard_path = Path(__file__).parent / "dashboard" / "app.py"
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(dashboard_path)])


def main():
    parser = argparse.ArgumentParser(
        description="ShopIQ Multi-Agent E-Commerce Analytics",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py              Run CLI analysis
  python main.py --dashboard  Launch Streamlit dashboard
  python main.py --export     Export results to JSON
        """
    )

    parser.add_argument(
        "--dashboard", "-d",
        action="store_true",
        help="Launch interactive Streamlit dashboard"
    )

    parser.add_argument(
        "--export", "-e",
        type=str,
        metavar="FILE",
        help="Export results to JSON file"
    )

    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Data directory path (default: data)"
    )

    args = parser.parse_args()

    if args.dashboard:
        run_dashboard()
    else:
        results = run_cli()

        if args.export:
            export_path = Path(args.export)
            with open(export_path, 'w') as f:
                json.dump(results, f, indent=2, default=str)
            print(f"\n📄 Results exported to: {export_path}")


if __name__ == "__main__":
    main()
