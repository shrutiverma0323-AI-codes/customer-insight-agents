"""
ShopIQ Multi-Agent Orchestrator - LangGraph Workflow
=====================================================
Parallel-Sequential Hybrid Architecture

Pipeline Phases:
1. Data Collection (Sequential) - 01-data-collector
2. Analysis (PARALLEL) - 02-eda, 03-segment, 04-funnel
3. Prediction (Sequential) - 05-churn
4. Insights (Sequential) - 06-insight
5. Reporting (Sequential) - 07-validator

Reference: fiori-ui5-mcp-agent architecture pattern
"""

import os
from typing import Dict, Any, List, TypedDict, Optional
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor, as_completed
import logging

# LangGraph imports
from langgraph.graph import StateGraph, END

# Agent imports
from agents.data_agent import DataAgent
from agents.analysis_agent import AnalysisAgent
from agents.insight_agent import InsightAgent

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# =============================================================================
# STATE DEFINITION (Pass-by-Result Pattern)
# =============================================================================

class AgentState(TypedDict):
    """
    State shared across all agents in the workflow

    Uses Pass-by-Result pattern:
    - Each phase passes its result to the next
    - No shared state mutation during parallel execution
    """
    # User request
    user_request: str
    request_type: str

    # Data configuration
    data_source: str  # 'kaggle' | 'generated' | 'custom'
    sample_size: int

    # Phase 1: Data Collection Results
    data_loaded: bool
    data_summary: Dict[str, Any]
    data_path: str
    user_features_ready: bool

    # Phase 2: Parallel Analysis Results
    # These are populated by parallel execution
    eda_results: Dict[str, Any]
    segmentation_results: Dict[str, Any]
    funnel_results: Dict[str, Any]

    # Phase 3: Prediction Results
    churn_results: Dict[str, Any]

    # Phase 4: Insight Results
    insights_generated: bool
    executive_summary: str
    recommendations: Dict[str, List[str]]

    # Phase 5: Validation Results
    validation_passed: bool
    report_path: str

    # Workflow state
    current_phase: str
    current_agent: str
    error: str
    messages: List[Dict[str, str]]


# =============================================================================
# PHASE 1: DATA COLLECTION NODE
# =============================================================================

class DataCollectorNode:
    """
    Phase 1: Data Collection (01-data-collector)

    Responsibilities:
    - Load Kaggle or generated data
    - Clean and validate
    - Create user-level features
    """

    def __init__(self, data_dir: str = "data"):
        self.agent = DataAgent(data_dir=data_dir)

    def __call__(self, state: AgentState) -> AgentState:
        """Execute data loading and feature creation"""
        logger.info("="*60)
        logger.info("📊 PHASE 1: Data Collection")
        logger.info("="*60)

        try:
            source = state.get("data_source", "kaggle")
            sample_size = state.get("sample_size", 100000)

            # Run full data pipeline with source preference
            results = self.agent.run(
                "full_pipeline",
                source=source,
                sample_size=sample_size
            )

            state["data_loaded"] = True
            state["data_summary"] = results.get("data_summary", {})
            state["data_path"] = results.get("saved_to", "")
            state["user_features_ready"] = results.get("user_features_count", 0) > 0
            state["current_phase"] = "data_collection"
            state["current_agent"] = "data_collector"
            state["messages"].append({
                "role": "agent",
                "agent": "01-data-collector",
                "content": f"Loaded {state['data_summary'].get('rows', 0):,} rows from {results.get('data_source', 'unknown')}. Created {results.get('user_features_count', 0):,} user features."
            })

            logger.info(f"✅ Data collection complete: {state['data_summary'].get('rows', 0):,} rows")

        except Exception as e:
            state["error"] = f"Data Collection Error: {str(e)}"
            logger.error(state["error"])

        return state

    def get_dataframe(self):
        """Get the loaded dataframe for other agents"""
        return self.agent.df

    def get_user_features(self):
        """Get user-level features for analysis agents"""
        return self.agent.user_features


# =============================================================================
# PHASE 2: PARALLEL ANALYSIS NODES
# =============================================================================

class ParallelAnalysisNode:
    """
    Phase 2: Parallel Analysis Execution

    CRITICAL: Run EDA, Segmentation, and Funnel analysis simultaneously

    This follows the fiori-ui5-mcp-agent pattern:
    "Launch ALL THREE in a SINGLE message for true parallelism"
    """

    def __init__(self):
        self.agent = AnalysisAgent()

    def _run_eda(self, df) -> Dict[str, Any]:
        """Run EDA analysis"""
        logger.info("  🔬 Starting EDA analysis...")
        try:
            result = self.agent.run_eda(df)
            logger.info("  ✅ EDA complete")
            return result
        except Exception as e:
            logger.error(f"  ❌ EDA error: {e}")
            return {"error": str(e)}

    def _run_segmentation(self, df) -> Dict[str, Any]:
        """Run customer segmentation"""
        logger.info("  🎯 Starting segmentation...")
        try:
            result = self.agent.run_segmentation(df)
            logger.info("  ✅ Segmentation complete")
            return result
        except Exception as e:
            logger.error(f"  ❌ Segmentation error: {e}")
            return {"error": str(e)}

    def _run_funnel(self, df) -> Dict[str, Any]:
        """Run funnel analysis"""
        logger.info("  📊 Starting funnel analysis...")
        try:
            result = self.agent.run_funnel(df)
            logger.info("  ✅ Funnel analysis complete")
            return result
        except Exception as e:
            logger.error(f"  ❌ Funnel error: {e}")
            return {"error": str(e)}

    def __call__(self, state: AgentState, df=None) -> AgentState:
        """
        Execute parallel analysis

        Uses ThreadPoolExecutor for true parallel execution
        """
        logger.info("="*60)
        logger.info("🔬 PHASE 2: Parallel Analysis")
        logger.info("   Running EDA + Segmentation + Funnel SIMULTANEOUSLY")
        logger.info("="*60)

        try:
            if df is not None:
                self.agent.set_data(df)

            # Execute all three analyses in parallel
            with ThreadPoolExecutor(max_workers=3) as executor:
                futures = {
                    executor.submit(self._run_eda, df): "eda",
                    executor.submit(self._run_segmentation, df): "segmentation",
                    executor.submit(self._run_funnel, df): "funnel"
                }

                results = {}
                for future in as_completed(futures):
                    analysis_type = futures[future]
                    try:
                        results[analysis_type] = future.result()
                    except Exception as e:
                        results[analysis_type] = {"error": str(e)}
                        logger.error(f"  ❌ {analysis_type} failed: {e}")

            # Update state with parallel results
            state["eda_results"] = results.get("eda", {})
            state["segmentation_results"] = results.get("segmentation", {})
            state["funnel_results"] = results.get("funnel", {})
            state["current_phase"] = "parallel_analysis"
            state["current_agent"] = "parallel_executor"

            # Summary message
            n_clusters = state["segmentation_results"].get("n_clusters", 0)
            conversion = state["funnel_results"].get("total_conversion", 0)

            state["messages"].append({
                "role": "agent",
                "agent": "parallel_executor",
                "content": f"Parallel analysis complete: EDA ✓, {n_clusters} customer segments, {conversion:.1f}% conversion rate"
            })

            logger.info("✅ Parallel analysis phase complete")

        except Exception as e:
            state["error"] = f"Parallel Analysis Error: {str(e)}"
            logger.error(state["error"])

        return state


# =============================================================================
# PHASE 3: CHURN PREDICTION NODE
# =============================================================================

class ChurnPredictorNode:
    """
    Phase 3: Churn Prediction (05-churn-predictor)

    Depends on: segmentation results from Phase 2
    """

    def __init__(self):
        self.agent = AnalysisAgent()

    def __call__(self, state: AgentState, df=None) -> AgentState:
        """Execute churn prediction"""
        logger.info("="*60)
        logger.info("🎯 PHASE 3: Churn Prediction")
        logger.info("="*60)

        try:
            if df is not None:
                self.agent.set_data(df)

            # Pass segmentation results for enhanced churn prediction
            segment_data = state.get("segmentation_results", {})

            churn_results = self.agent.run_churn(df, segment_info=segment_data)

            state["churn_results"] = churn_results
            state["current_phase"] = "churn_prediction"
            state["current_agent"] = "churn_predictor"

            churn_rate = churn_results.get("churn_rate", 0)
            high_risk = churn_results.get("high_risk_count", 0)

            state["messages"].append({
                "role": "agent",
                "agent": "05-churn-predictor",
                "content": f"Churn prediction complete: {churn_rate:.1f}% churn rate, {high_risk} high-risk customers identified"
            })

            logger.info(f"✅ Churn prediction complete: {churn_rate:.1f}% churn rate")

        except Exception as e:
            state["error"] = f"Churn Prediction Error: {str(e)}"
            logger.error(state["error"])

        return state


# =============================================================================
# PHASE 4: INSIGHT GENERATION NODE
# =============================================================================

class InsightGeneratorNode:
    """
    Phase 4: Insight Generation (06-insight-generator)

    Depends on: ALL analysis results from Phases 2 & 3
    """

    def __init__(self):
        self.agent = InsightAgent()

    def __call__(self, state: AgentState) -> AgentState:
        """Generate AI-powered insights"""
        logger.info("="*60)
        logger.info("💡 PHASE 4: Insight Generation")
        logger.info("="*60)

        try:
            # Compile ALL analysis results
            analysis_results = {
                "eda": state.get("eda_results", {}),
                "segmentation": state.get("segmentation_results", {}),
                "funnel": state.get("funnel_results", {}),
                "churn": state.get("churn_results", {})
            }

            self.agent.set_analysis_results(analysis_results)

            # Generate insights
            results = self.agent.run("full_report")

            state["insights_generated"] = True
            state["executive_summary"] = results.get("executive_summary", "")
            state["recommendations"] = results.get("recommendations", {})
            state["current_phase"] = "insight_generation"
            state["current_agent"] = "insight_generator"

            rec_count = sum(len(v) for v in state["recommendations"].values())

            state["messages"].append({
                "role": "agent",
                "agent": "06-insight-generator",
                "content": f"Generated executive summary and {rec_count} INVEST/FIX/KILL recommendations"
            })

            logger.info(f"✅ Insight generation complete: {rec_count} recommendations")

        except Exception as e:
            state["error"] = f"Insight Generation Error: {str(e)}"
            logger.error(state["error"])

        return state


# =============================================================================
# PHASE 5: VALIDATION & REPORTING NODE
# =============================================================================

class ValidatorReporterNode:
    """
    Phase 5: Validation & Reporting (07-validator-reporter)

    Final validation of all results and report generation
    """

    def __call__(self, state: AgentState) -> AgentState:
        """Validate results and generate final report"""
        logger.info("="*60)
        logger.info("✅ PHASE 5: Validation & Reporting")
        logger.info("="*60)

        try:
            validation_issues = []

            # Validate data phase
            if not state.get("data_loaded"):
                validation_issues.append("Data not loaded")

            # Validate analysis phase
            if not state.get("eda_results"):
                validation_issues.append("EDA results missing")
            if not state.get("segmentation_results"):
                validation_issues.append("Segmentation results missing")
            if not state.get("funnel_results"):
                validation_issues.append("Funnel results missing")

            # Validate prediction phase
            if not state.get("churn_results"):
                validation_issues.append("Churn results missing")

            # Validate insight phase
            if not state.get("insights_generated"):
                validation_issues.append("Insights not generated")

            state["validation_passed"] = len(validation_issues) == 0
            state["current_phase"] = "validation"
            state["current_agent"] = "validator_reporter"

            if validation_issues:
                state["messages"].append({
                    "role": "agent",
                    "agent": "07-validator-reporter",
                    "content": f"Validation issues: {', '.join(validation_issues)}"
                })
                logger.warning(f"⚠️ Validation issues: {validation_issues}")
            else:
                state["messages"].append({
                    "role": "agent",
                    "agent": "07-validator-reporter",
                    "content": "All validation checks passed. Pipeline complete!"
                })
                logger.info("✅ All validation checks passed")

        except Exception as e:
            state["error"] = f"Validation Error: {str(e)}"
            logger.error(state["error"])

        return state


# =============================================================================
# ERROR HANDLER
# =============================================================================

def error_handler(state: AgentState) -> AgentState:
    """Handle errors in the workflow"""
    logger.error(f"Pipeline Error: {state.get('error')}")
    state["messages"].append({
        "role": "system",
        "content": f"Error: {state.get('error')}. Please check logs and try again."
    })
    return state


# =============================================================================
# MAIN ORCHESTRATOR
# =============================================================================

class ShopIQOrchestrator:
    """
    LangGraph Multi-Agent Orchestrator

    Implements Parallel-Sequential Hybrid Architecture:

    Phase 1 (Sequential): Data Collection
    Phase 2 (PARALLEL): EDA + Segmentation + Funnel
    Phase 3 (Sequential): Churn Prediction
    Phase 4 (Sequential): Insight Generation
    Phase 5 (Sequential): Validation & Reporting
    """

    def __init__(self, data_dir: str = "data"):
        self.data_dir = data_dir

        # Initialize nodes
        self.data_node = DataCollectorNode(data_dir=data_dir)
        self.parallel_analysis_node = ParallelAnalysisNode()
        self.churn_node = ChurnPredictorNode()
        self.insight_node = InsightGeneratorNode()
        self.validator_node = ValidatorReporterNode()

        # Build workflow graph
        self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow with parallel execution support"""
        logger.info("Building multi-agent workflow graph...")

        workflow = StateGraph(AgentState)

        # Add nodes for each phase
        workflow.add_node("data_collection", self._run_data_collection)
        workflow.add_node("parallel_analysis", self._run_parallel_analysis)
        workflow.add_node("churn_prediction", self._run_churn_prediction)
        workflow.add_node("insight_generation", self._run_insight_generation)
        workflow.add_node("validation", self._run_validation)
        workflow.add_node("error_handler", error_handler)

        # Define the sequential flow between phases
        # Phase 1 → Phase 2 → Phase 3 → Phase 4 → Phase 5 → END
        workflow.set_entry_point("data_collection")
        workflow.add_edge("data_collection", "parallel_analysis")
        workflow.add_edge("parallel_analysis", "churn_prediction")
        workflow.add_edge("churn_prediction", "insight_generation")
        workflow.add_edge("insight_generation", "validation")
        workflow.add_edge("validation", END)
        workflow.add_edge("error_handler", END)

        return workflow.compile()

    def _run_data_collection(self, state: AgentState) -> AgentState:
        """Phase 1: Data Collection"""
        return self.data_node(state)

    def _run_parallel_analysis(self, state: AgentState) -> AgentState:
        """Phase 2: Parallel Analysis (EDA + Segmentation + Funnel)"""
        # Use user_features if available, otherwise use raw data
        df = self.data_node.get_user_features()
        if df is None:
            df = self.data_node.get_dataframe()
        return self.parallel_analysis_node(state, df=df)

    def _run_churn_prediction(self, state: AgentState) -> AgentState:
        """Phase 3: Churn Prediction"""
        df = self.data_node.get_user_features()
        if df is None:
            df = self.data_node.get_dataframe()
        return self.churn_node(state, df=df)

    def _run_insight_generation(self, state: AgentState) -> AgentState:
        """Phase 4: Insight Generation"""
        return self.insight_node(state)

    def _run_validation(self, state: AgentState) -> AgentState:
        """Phase 5: Validation & Reporting"""
        return self.validator_node(state)

    def _create_initial_state(
        self,
        user_request: str,
        request_type: str = "analyze",
        data_source: str = "kaggle",
        sample_size: int = 100000
    ) -> AgentState:
        """Create initial state for workflow"""
        return AgentState(
            user_request=user_request,
            request_type=request_type,
            data_source=data_source,
            sample_size=sample_size,
            data_loaded=False,
            data_summary={},
            data_path="",
            user_features_ready=False,
            eda_results={},
            segmentation_results={},
            funnel_results={},
            churn_results={},
            insights_generated=False,
            executive_summary="",
            recommendations={},
            validation_passed=False,
            report_path="",
            current_phase="",
            current_agent="",
            error="",
            messages=[]
        )

    def run(
        self,
        user_request: str = "Analyze my e-commerce data",
        data_source: str = "kaggle",
        sample_size: int = 100000
    ) -> Dict[str, Any]:
        """
        Execute the full multi-agent pipeline

        Args:
            user_request: Natural language request
            data_source: 'kaggle' | 'generated' | 'custom'
            sample_size: Number of rows to sample (for large datasets)

        Returns:
            Complete analysis results with insights
        """
        logger.info("\n" + "="*70)
        logger.info("🛍️  ShopIQ Multi-Agent Pipeline")
        logger.info("   Parallel-Sequential Hybrid Architecture")
        logger.info("="*70)
        logger.info(f"Request: {user_request}")
        logger.info(f"Data Source: {data_source}")
        logger.info(f"Sample Size: {sample_size:,}")
        logger.info("="*70 + "\n")

        # Determine request type
        request_lower = user_request.lower()
        if "question" in request_lower or "why" in request_lower:
            request_type = "question"
        else:
            request_type = "analyze"

        # Create initial state
        initial_state = self._create_initial_state(
            user_request=user_request,
            request_type=request_type,
            data_source=data_source,
            sample_size=sample_size
        )

        # Execute the pipeline
        final_state = self.graph.invoke(initial_state)

        # Compile results
        results = {
            "success": final_state.get("validation_passed", False) and not final_state.get("error"),
            "user_request": user_request,
            "data_source": data_source,
            "data_summary": final_state.get("data_summary", {}),
            "analysis": {
                "eda": final_state.get("eda_results", {}),
                "segmentation": final_state.get("segmentation_results", {}),
                "funnel": final_state.get("funnel_results", {}),
                "churn": final_state.get("churn_results", {})
            },
            "insights": {
                "executive_summary": final_state.get("executive_summary", ""),
                "recommendations": final_state.get("recommendations", {})
            },
            "validation_passed": final_state.get("validation_passed", False),
            "workflow_messages": final_state.get("messages", []),
            "error": final_state.get("error", "")
        }

        logger.info("\n" + "="*70)
        logger.info("✅ ShopIQ Pipeline Complete!")
        logger.info(f"   Success: {results['success']}")
        logger.info(f"   Data Rows: {results['data_summary'].get('rows', 0):,}")
        logger.info(f"   Segments: {results['analysis']['segmentation'].get('n_clusters', 0)}")
        logger.info(f"   Churn Rate: {results['analysis']['churn'].get('churn_rate', 0):.1f}%")
        logger.info("="*70 + "\n")

        return results

    def get_pipeline_summary(self) -> str:
        """Get a text summary of the pipeline architecture"""
        return """
╔══════════════════════════════════════════════════════════════════════╗
║                    ShopIQ Multi-Agent Pipeline                       ║
╠══════════════════════════════════════════════════════════════════════╣
║                                                                      ║
║  Phase 1 (Sequential)    ─────────────────────────────────────────►  ║
║  ┌─────────────────────────────────────────────────────────────┐    ║
║  │  01-DATA-COLLECTOR                                          │    ║
║  │  Load Kaggle/Generated data, clean, create user features    │    ║
║  └─────────────────────────────────────────────────────────────┘    ║
║                                │                                     ║
║  Phase 2 (PARALLEL)    ───────┼───────────────────────────────────► ║
║          ┌───────────────┬────┴───┬──────────────────┐              ║
║          │               │        │                  │              ║
║          ▼               ▼        ▼                  ▼              ║
║     ┌────────┐    ┌───────────┐  ┌────────┐                        ║
║     │02-EDA  │    │03-SEGMENT │  │04-FUNNEL│  ← Run simultaneously  ║
║     └────────┘    └───────────┘  └────────┘                        ║
║          │               │        │                                 ║
║          └───────────────┴────────┴─────────────┐                   ║
║                                                 │                   ║
║  Phase 3 (Sequential)    ───────────────────────┼─────────────────► ║
║  ┌─────────────────────────────────────────────────────────────┐    ║
║  │  05-CHURN-PREDICTOR                                         │    ║
║  │  Random Forest model, risk scoring (uses segment results)   │    ║
║  └─────────────────────────────────────────────────────────────┘    ║
║                                │                                     ║
║  Phase 4 (Sequential)    ──────┼──────────────────────────────────► ║
║  ┌─────────────────────────────────────────────────────────────┐    ║
║  │  06-INSIGHT-GENERATOR                                       │    ║
║  │  LLM-powered insights, INVEST/FIX/KILL recommendations      │    ║
║  └─────────────────────────────────────────────────────────────┘    ║
║                                │                                     ║
║  Phase 5 (Sequential)    ──────┼──────────────────────────────────► ║
║  ┌─────────────────────────────────────────────────────────────┐    ║
║  │  07-VALIDATOR-REPORTER                                      │    ║
║  │  Validate all results, generate final report                │    ║
║  └─────────────────────────────────────────────────────────────┘    ║
║                                                                      ║
╚══════════════════════════════════════════════════════════════════════╝
"""


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("🛍️  ShopIQ Multi-Agent System")
    print("   E-Commerce Analytics with Parallel Execution")
    print("="*70 + "\n")

    # Initialize orchestrator
    orchestrator = ShopIQOrchestrator(data_dir="data")

    # Print pipeline architecture
    print(orchestrator.get_pipeline_summary())

    # Run analysis
    results = orchestrator.run(
        user_request="Analyze my e-commerce data and provide recommendations",
        data_source="kaggle",  # Will use generated if Kaggle files not found
        sample_size=50000  # Smaller sample for quick testing
    )

    # Display results
    print("\n" + "="*70)
    print("📊 RESULTS")
    print("="*70)

    if results["success"]:
        print("\n✅ Analysis completed successfully!\n")

        # Data Summary
        print("📁 Data Summary:")
        summary = results["data_summary"]
        print(f"   Source: {results.get('data_source', 'N/A')}")
        print(f"   Rows: {summary.get('rows', 'N/A'):,}")
        print(f"   Columns: {summary.get('columns', 'N/A')}")

        # Analysis Highlights
        print("\n🔬 Analysis Highlights:")
        analysis = results["analysis"]
        if analysis.get("segmentation"):
            print(f"   Customer Segments: {analysis['segmentation'].get('n_clusters', 'N/A')}")
        if analysis.get("funnel"):
            print(f"   Conversion Rate: {analysis['funnel'].get('total_conversion', 'N/A'):.1f}%")
        if analysis.get("churn"):
            print(f"   Churn Rate: {analysis['churn'].get('churn_rate', 'N/A'):.1f}%")

        # Workflow Messages
        print("\n📝 Pipeline Messages:")
        for msg in results["workflow_messages"]:
            agent = msg.get("agent", "system")
            content = msg.get("content", "")
            print(f"   [{agent}] {content}")

        # Recommendations
        print("\n💡 Top Recommendations:")
        recs = results["insights"].get("recommendations", {})
        for category, items in recs.items():
            if items:
                print(f"\n   {category.upper()}:")
                for item in items[:2]:
                    print(f"   • {item[:80]}...")

    else:
        print(f"\n❌ Error: {results.get('error', 'Unknown error')}")

    print("\n" + "="*70)
    print("🏁 Done!")
    print("="*70 + "\n")
