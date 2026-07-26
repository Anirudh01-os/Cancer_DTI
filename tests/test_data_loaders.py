"""Unit tests for data loaders."""

import pytest
import pandas as pd
from pathlib import Path

from data.chembl_downloader import ChEMBLDataLoader
from data.tox21_loader import Tox21Loader


class TestChEMBLDataLoader:
    """Tests for ChEMBL data loader."""

    def test_download_sample_dataset(self):
        """Test downloading sample ChEMBL dataset."""
        loader = ChEMBLDataLoader()
        df = loader.download_sample_dataset()

        assert isinstance(df, pd.DataFrame)
        assert len(df) == ChEMBLDataLoader.SAMPLE_SIZE
        assert "smiles" in df.columns
        assert "mw" in df.columns
        assert "binding_affinity" in df.columns

    def test_train_val_test_split(self):
        """Test data splitting."""
        loader = ChEMBLDataLoader()
        df = loader.download_sample_dataset()

        train_df, val_df, test_df = loader.train_val_test_split(df)

        total = len(train_df) + len(val_df) + len(test_df)
        assert total == len(df)

    def test_get_dataset_stats(self):
        """Test dataset statistics computation."""
        loader = ChEMBLDataLoader()
        df = loader.download_sample_dataset()

        stats = loader.get_dataset_stats(df)

        assert "total_compounds" in stats
        assert "unique_targets" in stats
        assert stats["total_compounds"] == len(df)


class TestTox21Loader:
    """Tests for Tox21 data loader."""

    def test_generate_synthetic_tox21(self):
        """Test Tox21 dataset generation."""
        loader = Tox21Loader()
        df = loader.generate_synthetic_tox21()

        assert isinstance(df, pd.DataFrame)
        assert "smiles" in df.columns
        assert len(df) > 0

    def test_get_class_distribution(self):
        """Test class distribution computation."""
        loader = Tox21Loader()
        df = loader.generate_synthetic_tox21()

        dist = loader.get_class_distribution(df, "NR-AR")

        assert "negative" in dist
        assert "positive" in dist
        assert dist["negative"] + dist["positive"] == len(df)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
