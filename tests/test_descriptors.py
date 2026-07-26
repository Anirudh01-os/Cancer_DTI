"""Unit tests for molecular descriptor calculations."""

import pytest
from utils.molecular_descriptors import MolecularDescriptorCalculator


class TestMolecularDescriptorCalculator:
    """Tests for molecular descriptor calculator."""

    def test_compute_descriptors(self):
        """Test descriptor computation."""
        smiles = "CC(=O)Oc1ccccc1C(=O)O"  # Aspirin
        calc = MolecularDescriptorCalculator()

        try:
            desc = calc.compute_descriptors(smiles)
            assert desc is not None
            assert "mw" in desc
            assert "logp" in desc
            assert isinstance(desc["mw"], float)
        except ImportError:
            pytest.skip("RDKit not installed")

    def test_lipinski_violations(self):
        """Test Lipinski rule violations."""
        smiles = "CC(=O)Oc1ccccc1C(=O)O"  # Aspirin
        calc = MolecularDescriptorCalculator()

        try:
            violations = calc.lipinski_violations(smiles)
            assert violations is not None
            assert "passes_lipinski" in violations
        except ImportError:
            pytest.skip("RDKit not installed")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
