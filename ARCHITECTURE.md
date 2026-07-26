# CancerDTI Architecture

## Project Overview

CancerDTI is a 3-month solo AI drug discovery project designed to predict drug-protein interactions for cancer targets. This document describes the project structure and architecture.

## Phase 1: Foundation (Weeks 1-4)

### Objective
Establish core Python skills, data pipelines, and baseline ML model.

### Deliverables
1. **Data Pipeline** (`data/`)
   - ChEMBL synthetic data loader
   - Tox21 toxicity dataset loader
   - Train/val/test splitting utilities

2. **ML Model** (`models/`)
   - Random Forest baseline toxicity classifier
   - Achieves >= 0.75 AUC on Tox21 test set

3. **Feature Engineering** (`utils/`)
   - Molecular descriptor calculator (via RDKit)
   - Lipinski rule validator

4. **Testing & Documentation**
   - Unit tests for data loaders and models
   - Exploratory Jupyter notebook

### Directory Structure

```
Cancer_DTI/
├── config.py                           # Project configuration
├── requirements.txt                    # Python dependencies
├── .env.example                        # Environment variables template
│
├── data/                               # Data loading and preprocessing
│   ├── __init__.py
│   ├── chembl_downloader.py           # ChEMBL dataset loader
│   └── tox21_loader.py                # Tox21 toxicity dataset loader
│
├── models/                             # ML models
│   ├── __init__.py
│   └── baseline_toxicity_classifier.py # Random Forest classifier
│
├── utils/                              # Utilities
│   ├── __init__.py
│   └── molecular_descriptors.py        # Descriptor computation
│
├── scripts/                            # Training scripts
│   ├── __init__.py
│   └── train_toxicity_classifier.py    # Training pipeline
│
├── tests/                              # Unit tests
│   ├── __init__.py
│   ├── test_data_loaders.py
│   ├── test_models.py
│   └── test_descriptors.py
│
├── notebooks/                          # Jupyter notebooks
│   ├── __init__.py
│   └── 01_data_exploration.ipynb       # Data exploration
│
├── data/                               # Data storage (created at runtime)
├── models/                             # Model storage (created at runtime)
└── logs/                               # Logs (created at runtime)
```

## Data Flow

### Phase 1 Data Pipeline

```
[Synthetic ChEMBL Data] ---> [ChEMBLDataLoader]
                                    |
                                    v
                          [Feature Engineering]
                          (Molecular Descriptors)
                                    |
                                    v
                          [Train/Val/Test Split]
                                    |
         +---+ +---+ +---+
         v   v   v   v
    [Train] [Val] [Test]
         |               |        |
         v               v        v
  [Random Forest] ----> [Metrics] <---- [Evaluation]
         |
         v
    [Model Save]
```

## Configuration Management

### Environment Variables (.env)
- `RANDOM_STATE`: Reproducibility seed (default: 42)
- `TEST_SIZE`: Test set fraction (default: 0.2)
- `VAL_SIZE`: Validation set fraction (default: 0.1)
- `BATCH_SIZE`: Batch size for training (default: 32)
- `LEARNING_RATE`: Learning rate (default: 0.001)

### Hard-coded Configuration (config.py)
- Data source URLs
- Cancer target proteins (50 key oncology targets)
- Model hyperparameters
- Success metric targets

## Key Technologies

### Phase 1
- **Python 3.11**: Core language
- **Pandas**: Data manipulation
- **NumPy**: Numerical computing
- **Scikit-learn**: ML baseline models
- **Matplotlib/Seaborn**: Visualization
- **RDKit**: Cheminformatics (optional, for real descriptors)

### Future Phases
- **PyTorch**: Deep learning
- **PyTorch Geometric**: Graph Neural Networks
- **Hugging Face Transformers**: Protein language models (ESM2)
- **Streamlit**: Web interface

## Testing Strategy

### Unit Tests
- Data loader correctness
- Model training and prediction
- Descriptor computation
- Data splitting logic

### Run Tests
```bash
pytest tests/ -v
```

## Development Workflow

### Branch Strategy
- `main`: Production code (stable)
- `dev/phase1-foundation`: Phase 1 development
- `feature/*`: Feature branches

### Commit Discipline
- One logical change per commit
- Descriptive commit messages
- Daily commits (at minimum)

## Success Metrics (Phase 1)

| Metric | Target |
|--------|--------|
| ADMET Toxicity Accuracy | >= 80% |
| ADMET F1 Score | >= 0.78 |
| Toxicity AUC-ROC | >= 0.75 (Phase 1), >= 0.85 (Full project) |
| Test Coverage | >= 80% |
| Code Quality | Passes flake8, mypy linting |

## Next Steps (Phase 2: Weeks 5-8)

1. Implement PyTorch neural networks
2. Integrate RDKit for real molecular descriptors
3. Build GNN for drug molecule encoding
4. Implement protein language model (ESM2) integration

## Documentation

- **This file**: Overall architecture
- **README.md**: Project overview and quick start
- **Code comments**: Inline documentation
- **Jupyter notebooks**: Exploratory analysis
- **Docstrings**: Function-level documentation
