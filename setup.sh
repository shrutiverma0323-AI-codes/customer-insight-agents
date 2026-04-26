#!/bin/bash
# =============================================================================
# ShopIQ Setup Script
# =============================================================================

echo "🛍️  ShopIQ Multi-Agent Analytics Setup"
echo "======================================="
echo ""

# Check Python version
python3 --version || { echo "❌ Python 3 is required"; exit 1; }

# Create virtual environment
echo "📦 Creating virtual environment..."
python3 -m venv venv

# Activate virtual environment
echo "🔄 Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "⬆️  Upgrading pip..."
pip install --upgrade pip

# Install dependencies
echo "📥 Installing dependencies..."
pip install -r requirements.txt

# Create data directories
echo "📁 Creating data directories..."
mkdir -p data/raw data/processed

# Run quick test
echo ""
echo "🧪 Running quick test..."
python3 -c "
from agents.data_agent import DataAgent
from agents.insight_agent import MockLLM

# Test Data Agent
agent = DataAgent(data_dir='data')
df = agent.load_data()
print(f'   ✅ Generated {len(df)} sample rows')

# Test MockLLM
llm = MockLLM()
print('   ✅ MockLLM initialized (no API key needed)')
"

echo ""
echo "======================================="
echo "✅ Setup complete!"
echo ""
echo "To run the project:"
echo ""
echo "  1. Activate environment:"
echo "     source venv/bin/activate"
echo ""
echo "  2. Run CLI analysis:"
echo "     python main.py"
echo ""
echo "  3. Or launch dashboard:"
echo "     streamlit run dashboard/app.py"
echo ""
echo "======================================="
