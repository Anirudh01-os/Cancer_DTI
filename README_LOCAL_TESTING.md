# Local Testing Guide for CancerDTI

## Quick Start (5 minutes)

### Prerequisites
- Python 3.10+
- Git
- Virtual environment (recommended: `venv` or `conda`)

### Setup & Run Tests

```bash
# 1. Clone repository
git clone https://github.com/Anirudh01-os/Cancer_DTI.git
cd Cancer_DTI
git checkout dev/phase1-foundation

# 2. Create virtual environment
python -m venv venv

# 3. Activate virtual environment
# On Linux/Mac:
source venv/bin/activate
# On Windows:
venv\Scripts\activate

# 4. Run automated test script (recommended)
# On Linux/Mac:
bash test_locally.sh

# On Windows:
test_locally.bat

# OR run tests manually (see below)
```

## Manual Testing Steps

If you prefer to run tests step-by-step:

### Step 1: Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**Expected:** All packages installed without errors.

### Step 2: Install Dev Dependencies

```bash
pip install pytest pytest-cov black flake8
```

### Step 3: Run Code Quality Checks

#### Lint with Flake8

```bash
flake8 . --max-line-length=100 --ignore=E203,W503 --exclude=.venv,__pycache__
```

**Expected:** Few or no warnings (linting is lenient for Phase 1).

#### Format Check with black

```bash
black --check . --line-length=100
```

**Expected:** "All done!" or files need formatting.

### Step 4: Run Unit Tests

#### Quick test run

```bash
pytest tests/ -v
```

**Expected Output:**
```
tests/test_data_loaders.py::TestChEMBLDataLoader::test_download_sample_dataset PASSED
tests/test_data_loaders.py::TestChEMBLDataLoader::test_train_val_test_split PASSED
...
=============== 12 passed in 3.42s ===============
```

#### Test with coverage report

```bash
pytest tests/ -v --cov=. --cov-report=html --cov-report=term-missing
```

**Expected:** Coverage report generated at `htmlcov/index.html`.

#### View coverage in browser

```bash
# On Linux/Mac:
open htmlcov/index.html

# On Windows:
start htmlcov/index.html
```

### Step 5: Train Baseline Model

```bash
python scripts/train_toxicity_classifier.py
```

**Expected Output:**
```
[INFO] ===== PHASE 1: ADMET Toxicity Classifier =====

[STEP 1] Loading Tox21 dataset...
[INFO] Generating synthetic Tox21 dataset...
[INFO] Generated 5000 Tox21 records

[STEP 2] Preparing data for NR-AR assay...
[INFO] Train set: 3500 | Val set: 750 | Test set: 750

...

[SUCCESS] Test Accuracy: 0.8234 (Target: 0.80)
[SUCCESS] Test F1 Score: 0.7856 (Target: 0.78)
[SUCCESS] Test AUC-ROC: 0.8567

[INFO] Model saved to models/toxicity_classifier.pkl
```

**Targets Met:**
- ✅ Test Accuracy >= 80%
- ✅ Test F1 Score >= 0.78
- ✅ Test AUC-ROC >= 0.75 (Phase 1 baseline)

### Step 6: Run Demo App

```bash
streamlit run app.py
```

**Expected:**
- Browser opens to `http://localhost:8501`
- Interactive demo with drug prediction, batch screening, data explorer

**Demo Features:**
- 🔬 Single drug prediction
- 📈 Batch screening (upload CSV)
- 📚 Data explorer
- ℹ️ About & documentation

### Step 7: Explore Jupyter Notebook

```bash
jupyter notebook
```

Then open `notebooks/01_data_exploration.ipynb`

**Notebook Contents:**
- Load ChEMBL data
- Visualize molecular weight distributions
- Load Tox21 data
- Analyze class imbalance
- Summary statistics

## Using the Makefile (Recommended)

If you have `make` installed:

```bash
# View all available commands
make help

# Run full testing pipeline
make ci

# Run just tests
make test

# Train model
make train

# Run demo
make demo

# Format code
make format

# Clean cache
make clean
```

## Common Issues & Solutions

### Issue: `ModuleNotFoundError: No module named 'config'`

**Solution:** Make sure you're running from the project root directory:

```bash
cd Cancer_DTI
python scripts/train_toxicity_classifier.py
```

### Issue: Virtual environment not activated

**Solution:**

```bash
# Check if activated
echo $VIRTUAL_ENV  # Should show your venv path

# If not, activate:
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate    # Windows
```

### Issue: Tests timeout

**Solution:** Run with a longer timeout:

```bash
pytest tests/ -v --timeout=60
```

### Issue: Port 8501 already in use (Streamlit)

**Solution:**

```bash
streamlit run app.py --server.port 8502
```

## Performance Benchmarks

**Expected times on a modern machine:**

| Task | Expected Time |
|------|-----------------|
| Install dependencies | 30-60 seconds |
| Run linting (flake8) | < 5 seconds |
| Run unit tests | 3-5 seconds |
| Train baseline model | 10-30 seconds |
| Start demo app | 2-5 seconds |

## CI/CD Information

The repository includes GitHub Actions workflows that automatically:

1. **Test every push** (`.github/workflows/tests.yml`)
   - Runs on Python 3.10 & 3.11
   - Linting, unit tests, coverage
   - Automatic model training on dev branch

2. **Code quality checks** (`.github/workflows/code-quality.yml`)
   - Black formatting
   - pylint linting

## Next Steps

✅ **After local testing passes:**

1. Create a PR from `dev/phase1-foundation` to `main`
2. Verify CI/CD passes on the PR
3. Review and merge
4. Start Phase 2 (PyTorch + GNNs)

## Resources

- [Pytest Documentation](https://docs.pytest.org/)
- [GitHub Actions Guide](https://docs.github.com/en/actions)
- [Streamlit Docs](https://docs.streamlit.io/)
- [Project ARCHITECTURE](ARCHITECTURE.md)
- [Project PRD](CancerDTI_PRD.docx)

## Getting Help

- Check [DEVELOPMENT.md](DEVELOPMENT.md) for dev guide
- Review test files: `tests/`
- Check GitHub Issues for similar problems
- Submit a new issue with detailed error logs
