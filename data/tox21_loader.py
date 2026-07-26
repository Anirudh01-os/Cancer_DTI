"""Module for loading and processing Tox21 toxicity dataset."""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Dict
import requests
from tqdm import tqdm

from config import DATA_DIR, RANDOM_STATE, TEST_SIZE, VAL_SIZE, TOX21_ASSAYS


class Tox21Loader:
    """Handles Tox21 toxicity dataset loading and processing."""

    TOX21_URL = "https://raw.githubusercontent.com/deepchem/deepchem/master/datasets/tox21.csv.gz"

    @staticmethod
    def generate_synthetic_tox21() -> pd.DataFrame:
        """
        Generate synthetic Tox21-like dataset for Phase 1.
        Production version will download real Tox21 data.
        """
        print("[INFO] Generating synthetic Tox21 toxicity dataset...")

        np.random.seed(RANDOM_STATE)
        n_samples = 5000

        data = {
            "chembl_id": [f"CHEMBL{i}" for i in range(1, n_samples + 1)],
            "smiles": [f"C{'C' * (i % 20)}" for i in range(n_samples)],
        }

        # Add toxicity labels for each assay
        for assay in TOX21_ASSAYS:
            # Class imbalance: ~70% negative, 30% positive
            data[assay] = np.random.choice([0, 1], n_samples, p=[0.7, 0.3])

        df = pd.DataFrame(data)
        print(f"[INFO] Generated {len(df)} Tox21 records")
        return df

    @staticmethod
    def save_dataset(df: pd.DataFrame, filename: str = "tox21_synthetic.csv") -> Path:
        """Save Tox21 dataset to disk."""
        filepath = DATA_DIR / filename
        df.to_csv(filepath, index=False)
        print(f"[INFO] Tox21 dataset saved to {filepath}")
        return filepath

    @staticmethod
    def load_dataset(filename: str = "tox21_synthetic.csv") -> pd.DataFrame:
        """Load Tox21 dataset from disk."""
        filepath = DATA_DIR / filename
        if not filepath.exists():
            raise FileNotFoundError(f"Tox21 dataset not found at {filepath}")
        return pd.read_csv(filepath)

    @staticmethod
    def train_val_test_split(df: pd.DataFrame, assay: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split Tox21 dataset for a specific assay.
        """
        df = df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

        n = len(df)
        train_idx = int(n * (1 - TEST_SIZE - VAL_SIZE))
        val_idx = int(n * (1 - TEST_SIZE))

        train_df = df[["smiles", assay]].iloc[:train_idx]
        val_df = df[["smiles", assay]].iloc[train_idx:val_idx]
        test_df = df[["smiles", assay]].iloc[val_idx:]

        train_df.columns = ["smiles", "label"]
        val_df.columns = ["smiles", "label"]
        test_df.columns = ["smiles", "label"]

        print(f"[INFO] {assay} - Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")
        return train_df, val_df, test_df

    @staticmethod
    def get_class_distribution(df: pd.DataFrame, assay: str) -> Dict:
        """Get class distribution for an assay."""
        counts = df[assay].value_counts()
        distribution = {
            "negative": int(counts.get(0, 0)),
            "positive": int(counts.get(1, 0)),
            "imbalance_ratio": float(counts.get(0, 1) / counts.get(1, 1)) if counts.get(1, 1) > 0 else 0,
        }
        return distribution


if __name__ == "__main__":
    # Example usage
    loader = Tox21Loader()
    df = loader.generate_synthetic_tox21()
    loader.save_dataset(df)
    train_df, val_df, test_df = loader.train_val_test_split(df, "NR-AR")
    dist = loader.get_class_distribution(df, "NR-AR")
    print(f"\n[INFO] Class Distribution for NR-AR: {dist}")
