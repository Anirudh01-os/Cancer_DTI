@echo off
REM CancerDTI Local Testing Script for Windows

echo ==========================================
echo CancerDTI - Local Testing Suite (Windows)
echo ==========================================
echo.

REM Step 1: Check Python version
echo [STEP 1] Checking Python version...
python --version
if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Python not found. Install Python 3.11+ from python.org
    exit /b 1
)
echo.

REM Step 2: Check virtual environment
echo [STEP 2] Checking virtual environment...
if "%VIRTUAL_ENV%"=="" (
    echo ERROR: Not in a virtual environment.
    echo Run: python -m venv venv
    echo Then: venv\Scripts\activate
    exit /b 1
) else (
    echo Virtual environment active: %VIRTUAL_ENV%
)
echo.

REM Step 3: Install dependencies
echo [STEP 3] Installing dependencies...
pip install -q -r requirements.txt
if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Failed to install dependencies
    exit /b 1
)
echo Dependencies installed
echo.

REM Step 4: Install dev dependencies
echo [STEP 4] Installing dev dependencies...
pip install -q pytest pytest-cov black flake8
echo Dev dependencies installed
echo.

REM Step 5: Run linting
echo [STEP 5] Running Flake8 linting...
flake8 . --max-line-length=100 --ignore=E203,W503 --exclude=.venv,__pycache__,build,dist
if %ERRORLEVEL% NEQ 0 (
    echo Flake8 warnings (non-blocking)
)
echo.

REM Step 6: Run tests
echo [STEP 6] Running unit tests...
pytest tests/ -v --tb=short
if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Tests failed
    exit /b 1
)
echo.

REM Step 7: Run tests with coverage
echo [STEP 7] Running tests with coverage...
pytest tests/ --cov=. --cov-report=html --cov-report=term-missing
echo Coverage report generated: htmlcov\index.html
echo.

REM Step 8: Train model
echo [STEP 8] Training baseline model...
python scripts/train_toxicity_classifier.py
if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Model training failed
    exit /b 1
)
echo.

echo ==========================================
echo SUCCESS - ALL TESTS PASSED
echo ==========================================
echo.
echo Next steps:
echo   1. Review coverage report: open htmlcov\index.html
echo   2. Run the demo app: streamlit run app.py
echo   3. Explore notebooks: jupyter notebook notebooks\
echo.
