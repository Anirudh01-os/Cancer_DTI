"""Unit tests for ML models."""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path

from models.baseline_toxicity_classifier import ToxicityClassifier
from config import MODELS_DIR


class TestToxicityClassifier:
    """Tests for toxicity classifier."""

    @pytest.fixture
    def sample_data(self):
        """Create sample training data."""
        np.random.seed(42)
        n_samples = 100
        X = pd.DataFrame({
            "mw": np.random.uniform(150, 500, n_samples),
            "logp": np.random.uniform(-2, 5, n_samples),
            "hbd": np.random.randint(0, 6, n_samples),
            "hba": np.random.randint(0, 11, n_samples),
        })
        y = np.random.choice([0, 1], n_samples)
        return X, y

    def test_model_training(self, sample_data):
        """Test model training."""
        X, y = sample_data
        clf = ToxicityClassifier()
        metrics = clf.train(X, y)

        assert "train_accuracy" in metrics
        assert 0 <= metrics["train_accuracy"] <= 1

    def test_model_prediction(self, sample_data):
        """Test model prediction."""
        X, y = sample_data
        clf = ToxicityClassifier()
        clf.train(X, y)

        pred, pred_proba = clf.predict(X)

        assert len(pred) == len(X)
        assert len(pred_proba) == len(X)
        assert all(p in [0, 1] for p in pred)
        assert all(0 <= p <= 1 for p in pred_proba)

    def test_model_save_load(self, sample_data):
        """Test model saving and loading."""
        X, y = sample_data
        clf = ToxicityClassifier()
        clf.train(X, y)
        filepath = MODELS_DIR / "test_model.pkl"
        clf.save(str(filepath))

        clf_loaded = ToxicityClassifier.load(str(filepath))
        assert clf_loaded.is_trained

        # Clean up
        filepath.unlink()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
