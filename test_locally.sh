#!/bin/bash

# CancerDTI Local Testing Script
# This script runs all tests and validates the project locally

set -e  # Exit on error

echo "=========================================="
echo "CancerDTI - Local Testing Suite"
echo "=========================================="
echo ""

# Colors for output
GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Step 1: Check Python version
echo -e "${YELLOW}[STEP 1]${NC} Checking Python version..."
PYTHON_VERSION=$(python --version 2>&1 | awk '{print $2}')
echo -e "${GREEN}✓${NC} Python version: $PYTHON_VERSION"
echo ""

# Step 2: Check virtual environment
echo -e "${YELLOW}[STEP 2]${NC} Checking virtual environment..."
if [[ -z "$VIRTUAL_ENV" ]]; then
    echo -e "${RED}✗${NC} Not in a virtual environment. Run: python -m venv venv && source venv/bin/activate"
    exit 1
else
    echo -e "${GREEN}✓${NC} Virtual environment active: $VIRTUAL_ENV"
fi
echo ""

# Step 3: Install dependencies
echo -e "${YELLOW}[STEP 3]${NC} Installing dependencies..."
if pip install -q -r requirements.txt; then
    echo -e "${GREEN}✓${NC} Dependencies installed"
else
    echo -e "${RED}✗${NC} Failed to install dependencies"
    exit 1
fi
echo ""

# Step 4: Install dev dependencies
echo -e "${YELLOW}[STEP 4]${NC} Installing dev dependencies..."
if pip install -q pytest pytest-cov black flake8; then
    echo -e "${GREEN}✓${NC} Dev dependencies installed"
else
    echo -e "${RED}✗${NC} Failed to install dev dependencies"
    exit 1
fi
echo ""

# Step 5: Run linting with Flake8
echo -e "${YELLOW}[STEP 5]${NC} Running Flake8 linting..."
if flake8 . --max-line-length=100 --ignore=E203,W503 --exclude=.venv,__pycache__,build,dist > /dev/null 2>&1; then
    echo -e "${GREEN}✓${NC} Flake8 passed"
else
    echo -e "${YELLOW}⚠${NC} Flake8 warnings (non-blocking)"
    flake8 . --max-line-length=100 --ignore=E203,W503 --exclude=.venv,__pycache__,build,dist || true
fi
echo ""

# Step 6: Run unit tests
echo -e "${YELLOW}[STEP 6]${NC} Running unit tests..."
if pytest tests/ -v --tb=short; then
    echo -e "${GREEN}✓${NC} All tests passed"
else
    echo -e "${RED}✗${NC} Tests failed"
    exit 1
fi
echo ""

# Step 7: Run tests with coverage
echo -e "${YELLOW}[STEP 7]${NC} Running tests with coverage..."
if pytest tests/ --cov=. --cov-report=html --cov-report=term-missing; then
    echo -e "${GREEN}✓${NC} Coverage report generated: htmlcov/index.html"
else
    echo -e "${YELLOW}⚠${NC} Coverage report generation issue (non-blocking)"
fi
echo ""

# Step 8: Train baseline model
echo -e "${YELLOW}[STEP 8]${NC} Training baseline toxicity classifier..."
if python scripts/train_toxicity_classifier.py > /tmp/train.log 2>&1; then
    echo -e "${GREEN}✓${NC} Model trained successfully"
    tail -10 /tmp/train.log
else
    echo -e "${RED}✗${NC} Model training failed"
    cat /tmp/train.log
    exit 1
fi
echo ""

# Step 9: Verify data files
echo -e "${YELLOW}[STEP 9]${NC} Verifying data files..."
if [ -d "data" ] && [ -d "models" ]; then
    echo -e "${GREEN}✓${NC} Data and models directories created"
    echo "  - Data files: $(ls data/ | wc -l) file(s)"
    echo "  - Model files: $(ls models/ | wc -l) file(s)"
else
    echo -e "${YELLOW}⚠${NC} Data/models directories not found"
fi
echo ""

# Summary
echo "=========================================="
echo -e "${GREEN}✓ LOCAL TESTING COMPLETE${NC}"
echo "=========================================="
echo ""
echo "Next steps:"
echo "  1. Review coverage report: open htmlcov/index.html"
echo "  2. Run the demo app: streamlit run app.py"
echo "  3. Explore notebooks: jupyter notebook notebooks/"
echo ""
