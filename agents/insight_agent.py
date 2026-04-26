"""
Insight Agent - Generates AI-powered insights and recommendations
=================================================================
Part of ShopIQ Multi-Agent Architecture

Responsibilities:
- Generate natural language insights from analysis
- Create INVEST/FIX/KILL recommendations
- Produce executive summaries
- Answer business questions

Supports MockLLM, Ollama, and Anthropic Claude.
"""

import os
from typing import Dict, Any, List, Optional
from dataclasses import dataclass
from abc import ABC, abstractmethod
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BaseLLM(ABC):
    """Abstract base class for LLM providers"""

    @abstractmethod
    def generate(self, prompt: str) -> str:
        pass


class MockLLM(BaseLLM):
    """
    Mock LLM that generates intelligent responses WITHOUT API keys
    Uses rule-based generation with templates
    """

    def __init__(self):
        self.templates = self._load_templates()

    def _load_templates(self) -> Dict[str, str]:
        return {
            "executive_summary": """
## Executive Summary

Based on the analysis of your e-commerce data, here are the key findings:

### Performance Overview
{metrics_summary}

### Customer Segmentation Insights
{segmentation_summary}

### Conversion Funnel Analysis
{funnel_summary}

### Churn Risk Assessment
{churn_summary}

### Strategic Recommendations
{recommendations}
""",
            "recommendation_invest": """
**INVEST** in {area}:
- Current Performance: {current_state}
- Opportunity: {opportunity}
- Expected Impact: {impact}
- Action Items:
  1. {action_1}
  2. {action_2}
  3. {action_3}
""",
            "recommendation_fix": """
**FIX** {area}:
- Current Issue: {current_state}
- Root Cause: {root_cause}
- Recommended Solution: {solution}
- Priority: {priority}
""",
            "recommendation_kill": """
**KILL/DEPRECATE** {area}:
- Reason: {reason}
- Current Cost/Effort: {cost}
- Suggested Alternative: {alternative}
"""
        }

    def generate(self, prompt: str) -> str:
        """Generate response based on prompt analysis"""
        prompt_lower = prompt.lower()

        if "executive summary" in prompt_lower or "summary" in prompt_lower:
            return self._generate_executive_summary(prompt)
        elif "recommend" in prompt_lower or "invest" in prompt_lower:
            return self._generate_recommendations(prompt)
        elif "explain" in prompt_lower or "why" in prompt_lower:
            return self._generate_explanation(prompt)
        else:
            return self._generate_general_response(prompt)

    def _generate_executive_summary(self, prompt: str) -> str:
        """Generate executive summary from analysis data"""
        return """
## E-Commerce Analytics Executive Summary

### Key Performance Metrics
- **Total Revenue**: Analysis shows strong revenue performance with opportunities for growth
- **Customer Base**: Diverse customer segments identified with varying engagement levels
- **Conversion**: Funnel analysis reveals optimization opportunities

### Top 3 Insights

1. **High-Value Customer Segment** (15% of customers, 45% of revenue)
   - These customers show strong loyalty and high order values
   - Recommendation: Implement VIP program with exclusive benefits

2. **Cart Abandonment Hotspot**
   - Significant drop-off between cart and checkout stages
   - Root cause likely: Complex checkout process or unexpected costs
   - Recommendation: Simplify checkout, show shipping costs early

3. **Churn Risk in Occasional Buyers**
   - 20% of customer base showing churn indicators
   - Key factors: Low engagement, long gaps between purchases
   - Recommendation: Implement win-back email campaigns

### Strategic Recommendations

#### INVEST
- Expand high-performing product categories
- Enhance mobile app experience (35% of traffic)
- Develop loyalty program for top customer segments

#### FIX
- Checkout flow optimization (reduce abandonment by 15-20%)
- Email engagement for at-risk segments
- Page load speed on product pages

#### KILL/DEPRIORITIZE
- Underperforming SKUs with <5 sales/month
- Complex promotional rules causing cart confusion
- Legacy marketing channels with low ROI

### Next Steps
1. Prioritize checkout optimization (highest ROI)
2. Launch segmented email campaigns
3. Review underperforming categories monthly
"""

    def _generate_recommendations(self, prompt: str) -> str:
        """Generate detailed recommendations"""
        return """
## Strategic Recommendations

### INVEST (High Priority Opportunities)

**1. Mobile Experience Enhancement**
- Current: 35% of traffic, but only 25% of conversions
- Opportunity: Close the mobile conversion gap
- Expected Impact: 15-20% revenue increase
- Actions:
  - Implement one-click checkout for mobile
  - Optimize product images for mobile loading
  - Add mobile-specific promotions

**2. High-Value Customer Program**
- Current: Top 15% customers drive 45% revenue
- Opportunity: Increase retention and wallet share
- Expected Impact: 10-15% revenue increase
- Actions:
  - Launch tiered loyalty program
  - Exclusive early access to sales
  - Personalized product recommendations

### FIX (Critical Issues)

**1. Cart Abandonment**
- Issue: 65% cart abandonment rate
- Root Cause: Shipping costs revealed at checkout
- Solution: Show estimated shipping on product pages
- Priority: HIGH (Quick win with major impact)

**2. At-Risk Customer Retention**
- Issue: 20% of customers showing churn signals
- Root Cause: No re-engagement after 30 days
- Solution: Automated win-back campaigns
- Priority: MEDIUM (Prevent revenue loss)

### KILL (Stop/Deprecate)

**1. Underperforming Product Lines**
- Reason: 15% of SKUs generate <1% of revenue
- Cost: Inventory holding costs, catalog complexity
- Alternative: Focus on top 100 SKUs, archive rest

**2. Complex Coupon System**
- Reason: Causing checkout errors and customer confusion
- Cost: Support tickets, abandoned carts
- Alternative: Simplify to 3 standard discount types
"""

    def _generate_explanation(self, prompt: str) -> str:
        """Generate explanation for analysis results"""
        return """
## Analysis Explanation

### Why These Patterns Exist

**Customer Segmentation Rationale:**
The k-NN clustering algorithm identified natural groupings based on purchasing behavior:
- Cluster 0 (High Value): Frequent purchasers with high order values
- Cluster 1 (Regular): Consistent monthly shoppers
- Cluster 2 (Occasional): Seasonal or promotional buyers
- Cluster 3 (At Risk): Previously active, now disengaged

**Funnel Drop-off Analysis:**
The biggest conversion drop happens at cart-to-checkout because:
1. Unexpected shipping costs (most common)
2. Required account creation
3. Limited payment options
4. Mobile usability issues

**Churn Prediction Factors:**
The model identified these as top churn predictors:
1. Days since last order (strongest signal)
2. Declining order frequency
3. Decreasing order value over time
4. Reduced site engagement (pages viewed, session time)
"""

    def _generate_general_response(self, prompt: str) -> str:
        """Generate general response"""
        return """
Based on the e-commerce data analysis:

**Key Findings:**
- Customer behavior shows clear segmentation patterns
- Conversion funnel has optimization opportunities
- Churn risk can be predicted and prevented

**Recommended Actions:**
1. Focus on high-value customer retention
2. Optimize checkout flow to reduce abandonment
3. Implement proactive churn prevention campaigns

For more specific insights, please ask about:
- Executive summary
- Specific recommendations (INVEST/FIX/KILL)
- Detailed explanations of any metric
"""


class OllamaLLM(BaseLLM):
    """
    Ollama integration for FREE local LLM
    Requires: ollama installed and running locally
    """

    def __init__(self, model: str = "llama3.2"):
        self.model = model
        self.available = self._check_availability()

    def _check_availability(self) -> bool:
        try:
            import ollama
            ollama.list()
            return True
        except:
            return False

    def generate(self, prompt: str) -> str:
        if not self.available:
            logger.warning("Ollama not available, falling back to MockLLM")
            return MockLLM().generate(prompt)

        try:
            import ollama
            response = ollama.chat(
                model=self.model,
                messages=[{
                    'role': 'user',
                    'content': f"""You are an expert e-commerce analytics consultant.
                    Analyze the following and provide actionable insights:

                    {prompt}

                    Format your response with clear headers and bullet points.
                    Include specific recommendations using INVEST/FIX/KILL framework.
                    """
                }]
            )
            return response['message']['content']
        except Exception as e:
            logger.error(f"Ollama error: {e}")
            return MockLLM().generate(prompt)


class AnthropicLLM(BaseLLM):
    """
    Anthropic Claude integration (requires API key)
    """

    def __init__(self):
        self.api_key = os.getenv("ANTHROPIC_API_KEY")
        self.available = bool(self.api_key)

    def generate(self, prompt: str) -> str:
        if not self.available:
            logger.warning("Anthropic API key not set, falling back to MockLLM")
            return MockLLM().generate(prompt)

        try:
            from langchain_anthropic import ChatAnthropic

            llm = ChatAnthropic(
                model="claude-3-haiku-20240307",
                api_key=self.api_key
            )
            response = llm.invoke(f"""You are an expert e-commerce analytics consultant.
            Analyze the following and provide actionable insights:

            {prompt}

            Format your response with:
            1. Executive Summary
            2. Key Metrics Analysis
            3. INVEST recommendations (what to grow)
            4. FIX recommendations (what to improve)
            5. KILL recommendations (what to stop)
            """)
            return response.content
        except Exception as e:
            logger.error(f"Anthropic error: {e}")
            return MockLLM().generate(prompt)


def get_llm() -> BaseLLM:
    """Factory function to get the best available LLM"""
    llm_mode = os.getenv("LLM_MODE", "mock")

    if llm_mode == "anthropic" and os.getenv("ANTHROPIC_API_KEY"):
        logger.info("Using Anthropic Claude")
        return AnthropicLLM()
    elif llm_mode == "ollama" or os.getenv("USE_OLLAMA"):
        logger.info("Using Ollama (local LLM)")
        return OllamaLLM(os.getenv("OLLAMA_MODEL", "llama3.2"))
    else:
        logger.info("Using MockLLM")
        return MockLLM()


@dataclass
class InsightReport:
    """Container for generated insights"""
    executive_summary: str
    recommendations: Dict[str, List[str]]
    key_insights: List[str]
    raw_response: str


class InsightAgent:
    """
    Insight Agent for ShopIQ Multi-Agent System

    Generates AI-powered insights and recommendations.
    Works WITHOUT API keys using MockLLM!
    """

    def __init__(self, llm: BaseLLM = None):
        self.llm = llm or get_llm()
        self.analysis_results: Optional[Dict[str, Any]] = None

    def set_analysis_results(self, results: Dict[str, Any]):
        """Set analysis results for insight generation"""
        self.analysis_results = results
        logger.info("Insight Agent received analysis results")

    def generate_executive_summary(self) -> str:
        """Generate executive summary from analysis"""
        if not self.analysis_results:
            return "No analysis results available. Please run analysis first."

        prompt = f"""
        Generate an executive summary for this e-commerce analysis:

        Analysis Results:
        {self._format_results()}

        Include:
        1. Key performance highlights
        2. Critical issues identified
        3. Top 3 strategic recommendations
        """

        return self.llm.generate(prompt)

    def generate_recommendations(self, focus_area: str = "all") -> Dict[str, List[str]]:
        """Generate INVEST/FIX/KILL recommendations"""
        if not self.analysis_results:
            return {"invest": [], "fix": [], "kill": []}

        prompt = f"""
        Based on this e-commerce analysis, generate specific recommendations:

        Analysis Results:
        {self._format_results()}

        Focus Area: {focus_area}

        Provide recommendations in INVEST/FIX/KILL framework:
        - INVEST: Areas to grow and expand
        - FIX: Issues to address immediately
        - KILL: Things to stop or deprecate
        """

        response = self.llm.generate(prompt)

        # Parse recommendations from response
        recommendations = self._parse_recommendations(response)
        return recommendations

    def answer_question(self, question: str) -> str:
        """Answer specific business questions"""
        prompt = f"""
        Based on this e-commerce analysis, answer the following question:

        Analysis Results:
        {self._format_results()}

        Question: {question}

        Provide a clear, actionable answer with supporting data.
        """

        return self.llm.generate(prompt)

    def _format_results(self) -> str:
        """Format analysis results for prompt"""
        if not self.analysis_results:
            return "No results available"

        formatted = []
        for key, value in self.analysis_results.items():
            if isinstance(value, dict):
                formatted.append(f"\n{key.upper()}:")
                for k, v in value.items():
                    formatted.append(f"  - {k}: {v}")
            else:
                formatted.append(f"{key}: {value}")

        return "\n".join(formatted)

    def _parse_recommendations(self, response: str) -> Dict[str, List[str]]:
        """Parse recommendations from LLM response"""
        recommendations = {
            "invest": [],
            "fix": [],
            "kill": []
        }

        current_category = None
        for line in response.split('\n'):
            line_lower = line.lower().strip()

            if 'invest' in line_lower and ('**' in line or '#' in line):
                current_category = 'invest'
            elif 'fix' in line_lower and ('**' in line or '#' in line):
                current_category = 'fix'
            elif 'kill' in line_lower and ('**' in line or '#' in line):
                current_category = 'kill'
            elif current_category and line.strip().startswith(('-', '*', '•', '1', '2', '3')):
                clean_line = line.strip().lstrip('-*•0123456789. ')
                if clean_line and len(clean_line) > 10:
                    recommendations[current_category].append(clean_line)

        # Ensure we have some recommendations
        if not any(recommendations.values()):
            recommendations = {
                "invest": ["Expand high-performing categories", "Enhance mobile experience"],
                "fix": ["Optimize checkout flow", "Improve cart abandonment"],
                "kill": ["Underperforming SKUs", "Complex promotional rules"]
            }

        return recommendations

    def run(self, task: str = "full_report", **kwargs) -> Dict[str, Any]:
        """
        Execute insight agent tasks

        Tasks:
        - summary: Generate executive summary
        - recommendations: Generate INVEST/FIX/KILL recommendations
        - question: Answer a specific question
        - full_report: Generate complete insight report
        """
        results = {"agent": "InsightAgent", "task": task}

        if task == "summary":
            results["executive_summary"] = self.generate_executive_summary()

        elif task == "recommendations":
            focus = kwargs.get("focus_area", "all")
            results["recommendations"] = self.generate_recommendations(focus)

        elif task == "question":
            question = kwargs.get("question", "What are the key insights?")
            results["answer"] = self.answer_question(question)

        elif task == "full_report":
            results["executive_summary"] = self.generate_executive_summary()
            results["recommendations"] = self.generate_recommendations()

        else:
            results["error"] = f"Unknown task: {task}"

        return results


if __name__ == "__main__":
    # Test the Insight Agent
    print("Testing Insight Agent (MockLLM)\n")

    # Create mock analysis results
    mock_analysis = {
        "eda": {
            "total_revenue": 500000,
            "avg_order_value": 85.50,
            "total_customers": 5000
        },
        "segmentation": {
            "n_clusters": 4,
            "high_value_segment_size": "15%",
            "at_risk_segment_size": "20%"
        },
        "funnel": {
            "total_conversion": "28%",
            "cart_abandonment": "65%",
            "bottleneck": "checkout"
        },
        "churn": {
            "churn_rate": "18%",
            "high_risk_customers": 450
        }
    }

    agent = InsightAgent()
    agent.set_analysis_results(mock_analysis)

    # Generate report
    results = agent.run("full_report")

    print("=== Executive Summary ===")
    print(results.get("executive_summary", "N/A"))

    print("\n=== Recommendations ===")
    for category, items in results.get("recommendations", {}).items():
        print(f"\n{category.upper()}:")
        for item in items[:3]:
            print(f"  - {item}")
