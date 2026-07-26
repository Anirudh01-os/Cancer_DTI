"""Module for downloading and processing ChEMBL data."""

import os
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple
import requests
from tqdm import tqdm

from config import DATA_DIR, RANDOM_STATE, TEST_SIZE, VAL_SIZE


class ChEMBLDataLoader:
    """Handles downloading and processing ChEMBL data."""

    CHEMBL_API = "https://www.ebi.ac.uk/chembl/api/data"
    SAMPLE_SIZE = 10000  # Start with 10k compounds for Phase 1

    @staticmethod
    def download_sample_dataset() -> pd.DataFrame:
        """
        Download a sample of ChEMBL bioactive compounds.
        This is a placeholder that generates synthetic data for Phase 1.
        Production version will use the actual ChEMBL API.
        """
        print("[INFO] Generating synthetic ChEMBL-like dataset for Phase 1...")

        # For Phase 1, we'll create a synthetic dataset
        # Week 1-2: Focus on data pipeline, not actual downloads
        np.random.seed(RANDOM_STATE)

        data = {
            "chembl_id": [f"CHEMBL{i}" for i in range(1, ChEMBLDataLoader.SAMPLE_SIZE + 1)],
            "smiles": np.random.choice(
                [
                    "CC(=O)Oc1ccccc1C(=O)O",  # Aspirin
                    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",  # Caffeine
                    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",  # Ibuprofen
                ] + [f"C{'C' * (i % 10)}CC(=O)O" for i in range(100)],
                ChEMBLDataLoader.SAMPLE_SIZE,
            ),
            "mw": np.random.uniform(150, 500, ChEMBLDataLoader.SAMPLE_SIZE),
            "logp": np.random.uniform(-2, 5, ChEMBLDataLoader.SAMPLE_SIZE),
            "hbd": np.random.randint(0, 6, ChEMBLDataLoader.SAMPLE_SIZE),
            "hba": np.random.randint(0, 11, ChEMBLDataLoader.SAMPLE_SIZE),
            "rotatable_bonds": np.random.randint(0, 10, ChEMBLDataLoader.SAMPLE_SIZE),
            "target_id": np.random.choice([f"CHEMBL{i}" for i in range(1000, 1050)], ChEMBLDataLoader.SAMPLE_SIZE),
            "activity_value": np.random.uniform(0, 100000, ChEMBLDataLoader.SAMPLE_SIZE),
            "activity_type": np.random.choice(["IC50", "EC50", "Ki"], ChEMBLDataLoader.SAMPLE_SIZE),
            "binding_affinity": np.random.choice([0, 1], ChEMBLDataLoader.SAMPLE_SIZE),  # Binary: binds (1) or not (0)
        }

        df = pd.DataFrame(data)
        print(f"[INFO] Generated {len(df)} records")
        return df

    @staticmethod
    def save_dataset(df: pd.DataFrame, filename: str = "chembl_sample.csv") -> Path:
        """Save dataset to disk."""
        filepath = DATA_DIR / filename
        df.to_csv(filepath, index=False)
        print(f"[INFO] Dataset saved to {filepath}")
        return filepath

    @staticmethod
    def load_dataset(filename: str = "chembl_sample.csv") -> pd.DataFrame:
        """Load dataset from disk."""
        filepath = DATA_DIR / filename
        if not filepath.exists():
            raise FileNotFoundError(f"Dataset not found at {filepath}")
        return pd.read_csv(filepath)

    @staticmethod
    def train_val_test_split(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split dataset into train, validation, and test sets.
        Default split: 70% train, 15% val, 15% test.
        """
        df = df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

        n = len(df)
        train_idx = int(n * (1 - TEST_SIZE - VAL_SIZE))
        val_idx = int(n * (1 - TEST_SIZE))

        train_df = df[:train_idx]
        val_df = df[train_idx:val_idx]
        test_df = df[val_idx:]

        print(f"[INFO] Train set: {len(train_df)} | Val set: {len(val_df)} | Test set: {len(test_df)}")
        return train_df, val_df, test_df

    @staticmethod
    def get_dataset_stats(df: pd.DataFrame) -> dict:
        """Compute basic statistics on the dataset."""
        stats = {
            "total_compounds": len(df),
            "unique_targets": df["target_id"].nunique(),
            "avg_mw": df["mw"].mean(),
            "avg_logp": df["logp"].mean(),
            "binding_positive_rate": df["binding_affinity"].mean(),
            "activity_types": df["activity_type"].value_counts().to_dict(),
        }
        return stats


if __name__ == "__main__":
    # Example usage
    loader = ChEMBLDataLoader()
    df = loader.download_sample_dataset()
    loader.save_dataset(df)
    train_df, val_df, test_df = loader.train_val_test_split(df)
    stats = loader.get_dataset_stats(df)
    print("\n[INFO] Dataset Statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
