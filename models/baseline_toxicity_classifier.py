"""Baseline Random Forest toxicity classifier."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import auc, roc_curve, f1_score, accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
import pickle
from pathlib import Path
from typing import Tuple

from config import MODELS_DIR, RANDOM_STATE, ADMET_TOXICITY_ACCURACY_TARGET, ADMET_F1_TARGET


class ToxicityClassifier:
    """Random Forest baseline for ADMET toxicity prediction."""

    def __init__(self, n_estimators: int = 100, random_state: int = RANDOM_STATE):
        self.model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state, n_jobs=-1)
        self.scaler = StandardScaler()
        self.is_trained = False
        self.feature_columns = None

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame = None,
        y_val: pd.Series = None,
    ) -> dict:
        """
        Train the Random Forest model.
        
        Args:
            X_train: Training features (molecular descriptors)
            y_train: Training labels (toxicity: 0 or 1)
            X_val: Validation features
            y_val: Validation labels
        
        Returns:
            Dictionary with training metrics
        """
        print("[INFO] Training Toxicity Classifier...")
        self.feature_columns = X_train.columns.tolist()

        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        self.model.fit(X_train_scaled, y_train)
        self.is_trained = True

        # Training metrics
        train_pred = self.model.predict(X_train_scaled)
        train_acc = accuracy_score(y_train, train_pred)
        train_f1 = f1_score(y_train, train_pred)
        train_auc = self._compute_auc(X_train_scaled, y_train)

        metrics = {
            "train_accuracy": train_acc,
            "train_f1": train_f1,
            "train_auc": train_auc,
        }

        print(f"[INFO] Train Accuracy: {train_acc:.4f}")
        print(f"[INFO] Train F1 Score: {train_f1:.4f}")
        print(f"[INFO] Train AUC-ROC: {train_auc:.4f}")

        # Validation metrics (if provided)
        if X_val is not None and y_val is not None:
            X_val_scaled = self.scaler.transform(X_val)
            val_pred = self.model.predict(X_val_scaled)
            val_acc = accuracy_score(y_val, val_pred)
            val_f1 = f1_score(y_val, val_pred)
            val_auc = self._compute_auc(X_val_scaled, y_val)

            metrics["val_accuracy"] = val_acc
            metrics["val_f1"] = val_f1
            metrics["val_auc"] = val_auc

            print(f"[INFO] Val Accuracy: {val_acc:.4f}")
            print(f"[INFO] Val F1 Score: {val_f1:.4f}")
            print(f"[INFO] Val AUC-ROC: {val_auc:.4f}")

        return metrics

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
        """
        Evaluate model on test set.
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before evaluation.")

        X_test_scaled = self.scaler.transform(X_test)
        test_pred = self.model.predict(X_test_scaled)
        test_pred_proba = self.model.predict_proba(X_test_scaled)[:, 1]

        test_acc = accuracy_score(y_test, test_pred)
        test_f1 = f1_score(y_test, test_pred)
        test_auc = self._compute_auc(X_test_scaled, y_test)
        cm = confusion_matrix(y_test, test_pred)

        metrics = {
            "test_accuracy": test_acc,
            "test_f1": test_f1,
            "test_auc": test_auc,
            "confusion_matrix": cm,
            "predictions": test_pred,
            "probabilities": test_pred_proba,
        }

        print(f"\n[INFO] ===== TEST RESULTS =====")
        print(f"[INFO] Test Accuracy: {test_acc:.4f} (Target: {ADMET_TOXICITY_ACCURACY_TARGET})")
        print(f"[INFO] Test F1 Score: {test_f1:.4f} (Target: {ADMET_F1_TARGET})")
        print(f"[INFO] Test AUC-ROC: {test_auc:.4f}")
        print(f"[INFO] Confusion Matrix:\n{cm}")

        return metrics

    def predict(self, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Make predictions on new data.
        
        Returns:
            Tuple of (class predictions, probability predictions)
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions.")

        X_scaled = self.scaler.transform(X)
        pred = self.model.predict(X_scaled)
        pred_proba = self.model.predict_proba(X_scaled)[:, 1]

        return pred, pred_proba

    def _compute_auc(self, X: np.ndarray, y: np.ndarray) -> float:
        """Compute AUC-ROC score."""
        pred_proba = self.model.predict_proba(X)[:, 1]
        fpr, tpr, _ = roc_curve(y, pred_proba)
        return auc(fpr, tpr)

    def save(self, filepath: str = None) -> Path:
        """
        Save model and scaler to disk.
        """
        if filepath is None:
            filepath = MODELS_DIR / "toxicity_classifier.pkl"
        else:
            filepath = Path(filepath)

        with open(filepath, "wb") as f:
            pickle.dump({"model": self.model, "scaler": self.scaler}, f)

        print(f"[INFO] Model saved to {filepath}")
        return filepath

    @staticmethod
    def load(filepath: str):
        """
        Load model and scaler from disk.
        """
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Model not found at {filepath}")

        with open(filepath, "rb") as f:
            data = pickle.load(f)

        clf = ToxicityClassifier()
        clf.model = data["model"]
        clf.scaler = data["scaler"]
        clf.is_trained = True
        print(f"[INFO] Model loaded from {filepath}")
        return clf
