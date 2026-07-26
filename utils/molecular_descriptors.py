"""Compute molecular descriptors from SMILES strings."""

import pandas as pd
import numpy as np
from typing import List, Dict

try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, Crippen, Lipinski
    RDKit_AVAILABLE = True
except ImportError:
    RDKit_AVAILABLE = False
    print("[WARNING] RDKit not available. Install via: pip install rdkit")


class MolecularDescriptorCalculator:
    """Calculate molecular descriptors from SMILES strings."""

    @staticmethod
    def smiles_to_mol(smiles: str):
        """Convert SMILES to RDKit mol object."""
        if not RDKit_AVAILABLE:
            raise ImportError("RDKit is required for this functionality")
        return Chem.MolFromSmiles(smiles)

    @staticmethod
    def compute_descriptors(smiles: str) -> Dict[str, float]:
        """
        Compute key molecular descriptors.
        
        Returns:
            Dictionary of descriptor names and values
        """
        if not RDKit_AVAILABLE:
            raise ImportError("RDKit is required for this functionality")

        mol = MolecularDescriptorCalculator.smiles_to_mol(smiles)
        if mol is None:
            return None

        descriptors = {
            "mw": Descriptors.MolWt(mol),
            "logp": Crippen.MolLogP(mol),
            "hbd": Descriptors.NumHDonors(mol),
            "hba": Descriptors.NumHAcceptors(mol),
            "rotatable_bonds": Descriptors.NumRotatableBonds(mol),
            "aromatic_rings": Descriptors.NumAromaticRings(mol),
            "tpsa": Descriptors.TPSA(mol),
            "molar_refractivity": Crippen.MolMR(mol),
        }

        return descriptors

    @staticmethod
    def compute_descriptors_batch(smiles_list: List[str]) -> pd.DataFrame:
        """
        Compute descriptors for a batch of SMILES strings.
        
        Args:
            smiles_list: List of SMILES strings
        
        Returns:
            DataFrame with computed descriptors
        """
        descriptors_list = []

        for smiles in smiles_list:
            desc = MolecularDescriptorCalculator.compute_descriptors(smiles)
            if desc is not None:
                desc["smiles"] = smiles
                descriptors_list.append(desc)

        return pd.DataFrame(descriptors_list)

    @staticmethod
    def lipinski_violations(smiles: str) -> Dict[str, bool]:
        """
        Check for Lipinski's Rule of Five violations.
        
        Returns:
            Dictionary indicating which rules are violated
        """
        if not RDKit_AVAILABLE:
            raise ImportError("RDKit is required for this functionality")

        mol = MolecularDescriptorCalculator.smiles_to_mol(smiles)
        if mol is None:
            return None

        violations = {
            "mw_violation": Descriptors.MolWt(mol) > 500,
            "logp_violation": Crippen.MolLogP(mol) > 5,
            "hbd_violation": Descriptors.NumHDonors(mol) > 5,
            "hba_violation": Descriptors.NumHAcceptors(mol) > 10,
        }

        violations["total_violations"] = sum(violations.values())
        violations["passes_lipinski"] = violations["total_violations"] <= 1

        return violations


if __name__ == "__main__":
    # Example usage
    calc = MolecularDescriptorCalculator()

    smiles_examples = [
        "CC(=O)Oc1ccccc1C(=O)O",  # Aspirin
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",  # Caffeine
    ]

    print("[INFO] Computing molecular descriptors...")
    for smiles in smiles_examples:
        print(f"\nSMILES: {smiles}")
        desc = calc.compute_descriptors(smiles)
        if desc:
            for key, value in desc.items():
                print(f"  {key}: {value:.4f}")
        else:
            print("  Failed to parse SMILES")

    print("\n[INFO] Checking Lipinski violations...")
    for smiles in smiles_examples:
        print(f"\nSMILES: {smiles}")
        violations = calc.lipinski_violations(smiles)
        if violations:
            print(f"  Passes Lipinski: {violations['passes_lipinski']}")
            print(f"  Total violations: {violations['total_violations']}")
