"""Script to train the baseline toxicity classifier."""

import sys
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.tox21_loader import Tox21Loader
from models.baseline_toxicity_classifier import ToxicityClassifier
from utils.molecular_descriptors import MolecularDescriptorCalculator
from config import TOX21_ASSAYS


def main():
    """Main training pipeline."""
    print("[INFO] ===== PHASE 1: ADMET Toxicity Classifier =====")

    # Load Tox21 data
    print("\n[STEP 1] Loading Tox21 dataset...")
    loader = Tox21Loader()

    try:
        tox21_df = loader.load_dataset()
        print("[INFO] Loaded existing Tox21 dataset")
    except FileNotFoundError:
        print("[INFO] Generating synthetic Tox21 dataset...")
        tox21_df = loader.generate_synthetic_tox21()
        loader.save_dataset(tox21_df)

    # Train on first assay (NR-AR) as proof of concept
    assay = "NR-AR"
    print(f"\n[STEP 2] Preparing data for {assay} assay...")
    train_df, val_df, test_df = loader.train_val_test_split(tox21_df, assay)

    # For Phase 1, use synthetic features (molecular descriptors)
    # In reality, these would be computed from RDKit
    print("\n[STEP 3] Computing molecular descriptors...")
    print("[INFO] Using synthetic descriptors for Phase 1 prototype")

    # Create synthetic descriptor features
    def create_feature_set(df):
        import numpy as np
        n_samples = len(df)
        features = pd.DataFrame({
            "mw": np.random.uniform(150, 500, n_samples),
            "logp": np.random.uniform(-2, 5, n_samples),
            "hbd": np.random.randint(0, 6, n_samples),
            "hba": np.random.randint(0, 11, n_samples),
            "rotatable_bonds": np.random.randint(0, 10, n_samples),
            "tpsa": np.random.uniform(0, 140, n_samples),
        })
        return features

    X_train = create_feature_set(train_df)
    X_val = create_feature_set(val_df)
    X_test = create_feature_set(test_df)

    y_train = train_df["label"].values
    y_val = val_df["label"].values
    y_test = test_df["label"].values

    # Train classifier
    print("\n[STEP 4] Training Random Forest classifier...")
    clf = ToxicityClassifier(n_estimators=100)
    train_metrics = clf.train(X_train, y_train, X_val, y_val)

    # Evaluate on test set
    print("\n[STEP 5] Evaluating on test set...")
    test_metrics = clf.evaluate(X_test, y_test)

    # Save model
    print("\n[STEP 6] Saving model...")
    clf.save()

    # Print summary
    print("\n" + "=" * 60)
    print("[INFO] TRAINING SUMMARY")
    print("=" * 60)
    print(f"Assay: {assay}")
    print(f"Train Set Size: {len(train_df)}")
    print(f"Val Set Size: {len(val_df)}")
    print(f"Test Set Size: {len(test_df)}")
    print(f"\nTrain Metrics:")
    for key, value in train_metrics.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
    print(f"\nTest Metrics:")
    for key, value in test_metrics.items():
        if not isinstance(value, (dict, list)):
            if isinstance(value, float):
                print(f"  {key}: {value:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
