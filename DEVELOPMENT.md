# Development Guide for CancerDTI

## Quick Start

### 1. Clone and Setup

```bash
git clone https://github.com/Anirudh01-os/Cancer_DTI.git
cd Cancer_DTI

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env with your settings if needed
```

### 3. Generate Data and Train

```bash
# Generate synthetic datasets and train baseline classifier
python scripts/train_toxicity_classifier.py
```

### 4. Run Tests

```bash
pytest tests/ -v
```

### 5. Explore Data

```bash
# Start Jupyter
jupyter notebook
# Open notebooks/01_data_exploration.ipynb
```

## Project Structure

```
Cancer_DTI/
├── config.py                    # Central configuration
├── requirements.txt             # Dependencies
├── ARCHITECTURE.md              # Architecture documentation
├── DEVELOPMENT.md               # This file
├── README.md                    # Project overview
│
├── data/                        # Data loading modules
│   ├── chembl_downloader.py
│   └── tox21_loader.py
│
├── models/                      # ML model implementations
│   └── baseline_toxicity_classifier.py
│
├── utils/                       # Utility functions
│   └── molecular_descriptors.py
│
├── scripts/                     # Executable scripts
│   └── train_toxicity_classifier.py
│
├── tests/                       # Unit tests
│   ├── test_data_loaders.py
│   ├── test_models.py
│   └── test_descriptors.py
│
└── notebooks/                   # Jupyter notebooks
    └── 01_data_exploration.ipynb
```

## Common Tasks

### Train the Toxicity Classifier

```bash
python scripts/train_toxicity_classifier.py
```

**Expected Output:**
- Trains Random Forest on Tox21 NR-AR assay
- Reports train/val/test metrics
- Saves model to `models/toxicity_classifier.pkl`
- Target: >= 80% test accuracy, >= 0.75 AUC

### Compute Molecular Descriptors

```python
from utils.molecular_descriptors import MolecularDescriptorCalculator

calc = MolecularDescriptorCalculator()
smiles = "CC(=O)Oc1ccccc1C(=O)O"  # Aspirin
descriptors = calc.compute_descriptors(smiles)
print(descriptors)
```

### Load and Predict with Trained Model

```python
from models.baseline_toxicity_classifier import ToxicityClassifier
import pandas as pd

# Load trained model
clf = ToxicityClassifier.load("models/toxicity_classifier.pkl")

# Prepare features
X_new = pd.DataFrame({
    "mw": [300.0],
    "logp": [2.5],
    "hbd": [2],
    "hba": [5],
})

# Predict
predictions, probabilities = clf.predict(X_new)
print(f"Prediction: {predictions[0]}")
print(f"Toxicity Probability: {probabilities[0]:.4f}")
```

## Testing

### Run All Tests

```bash
pytest tests/ -v
```

### Run Specific Test

```bash
pytest tests/test_models.py::TestToxicityClassifier::test_model_training -v
```

### Run with Coverage

```bash
pytest tests/ --cov=. --cov-report=html
open htmlcov/index.html  # View coverage report
```

## Code Quality

### Format Code with Black

```bash
black .
```

### Check with Flake8

```bash
flake8 . --max-line-length=100
```

### Type Checking with MyPy

```bash
mypy . --ignore-missing-imports
```

## Git Workflow

### Create Feature Branch

```bash
git checkout -b feature/my-feature
```

### Commit Work

```bash
git add .
git commit -m "feat: descriptive message"
```

### Push and Create PR

```bash
git push origin feature/my-feature
# Then create PR on GitHub
```

## Debugging

### Enable Debug Logging

Add to your script:

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

### Use Python Debugger

```python
import pdb; pdb.set_trace()
```

### Jupyter Debugging

```python
%debug  # After an error in a cell
```

## Performance Profiling

### Profile Training Time

```python
import time

start = time.time()
clf.train(X_train, y_train)
end = time.time()
print(f"Training took {end - start:.2f} seconds")
```

### Memory Profiling

```bash
pip install memory-profiler
python -m memory_profiler scripts/train_toxicity_classifier.py
```

## FAQ

**Q: Where are the datasets stored?**

A: In the `data/` directory (created at runtime).

**Q: How do I change random seed for reproducibility?**

A: Edit `RANDOM_STATE` in `.env` or `config.py`.

**Q: How do I use real ChEMBL data instead of synthetic?**

A: Update `ChEMBLDataLoader.download_sample_dataset()` to call the ChEMBL REST API.

**Q: How do I integrate RDKit for real descriptors?**

A: Install `pip install rdkit` and uncomment the RDKit import in `utils/molecular_descriptors.py`.

## Resources

- [Scikit-learn Documentation](https://scikit-learn.org/)
- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [RDKit Documentation](https://www.rdkit.org/docs/)
- [PyTorch Tutorial](https://pytorch.org/tutorials/)
- [Streamlit Documentation](https://docs.streamlit.io/)
