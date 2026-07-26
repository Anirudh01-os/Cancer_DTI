"""Configuration module for CancerDTI project."""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Project paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / os.getenv('DATA_DIR', 'data')
MODELS_DIR = PROJECT_ROOT / os.getenv('MODELS_DIR', 'models')
LOGS_DIR = PROJECT_ROOT / os.getenv('LOGS_DIR', 'logs')

# Ensure directories exist
DATA_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)

# Random seed
RANDOM_STATE = int(os.getenv('RANDOM_STATE', 42))

# Data split ratios
TEST_SIZE = float(os.getenv('TEST_SIZE', 0.2))
VAL_SIZE = float(os.getenv('VAL_SIZE', 0.1))

# Model hyperparameters
BATCH_SIZE = int(os.getenv('BATCH_SIZE', 32))
LEARNING_RATE = float(os.getenv('LEARNING_RATE', 0.001))
NUM_EPOCHS = int(os.getenv('NUM_EPOCHS', 50))

# API Configuration
PUBCHEM_API_BASE = os.getenv('PUBCHEM_API_BASE', 'https://pubchem.ncbi.nlm.nih.gov/rest/pug')

# HuggingFace
ESM2_MODEL = os.getenv('ESM2_MODEL', 'facebook/esm2_t33_650M_UR50D')
HUGGINGFACE_HUB_TOKEN = os.getenv('HUGGINGFACE_HUB_TOKEN')

# Tox21 Dataset Configuration
TOX21_ASSAYS = [
    'NR-AR',
    'NR-AR-LBD',
    'NR-AhR',
    'NR-Aromatase',
    'NR-ER',
    'NR-ER-LBD',
    'NR-PPAR-gamma',
    'SR-ARE',
    'SR-ATAD5',
    'SR-HSE',
    'SR-MMP',
    'SR-p53',
]

TOX21_TOXICITY_THRESHOLD = 0.5  # Binary classification threshold

# Cancer Gene Census Configuration (50 key cancer targets)
CANCER_TARGETS = {
    'EGFR': 'Epidermal Growth Factor Receptor',
    'KRAS': 'Kirsten Rat Sarcoma Viral Oncogene Homolog',
    'TP53': 'Tumor Protein 53',
    'PTEN': 'Phosphatase and Tensin Homolog',
    'PIK3CA': 'Phosphoinositide-3-Kinase Catalytic Alpha',
    'BRCA1': 'Breast Cancer Type 1 Susceptibility Protein',
    'BRCA2': 'Breast Cancer Type 2 Susceptibility Protein',
    'MYC': 'Myc Proto-Oncogene Protein',
    'BCR-ABL': 'Breakpoint Cluster Region - Abelson Murine Leukemia',
    'HER2': 'Human Epidermal Growth Factor Receptor 2',
    'RB1': 'Retinoblastoma Protein 1',
    'APC': 'Adenomatous Polyposis Coli',
    'BRAF': 'B-Raf Proto-Oncogene',
    'NRAS': 'Neuroblastoma RAS Viral Oncogene Homolog',
    'HRAS': 'Harvey Rat Sarcoma Viral Oncogene Homolog',
    'NF1': 'Neurofibromin 1',
    'CDKN2A': 'Cyclin-Dependent Kinase Inhibitor 2A',
    'STK11': 'Serine/Threonine Kinase 11',
    'TP73': 'Tumor Protein 73',
    'MDM2': 'Mouse Double Minute 2',
    'MDM4': 'Mouse Double Minute 4',
    'ABL1': 'Abelson Murine Leukemia Viral Oncogene Homolog 1',
    'CHEK2': 'Checkpoint Kinase 2',
    'RUNX1': 'Runt Related Transcription Factor 1',
    'ETV6': 'ETS Variant Transcription Factor 6',
    'JAK2': 'Janus Kinase 2',
    'JAK1': 'Janus Kinase 1',
    'STAT3': 'Signal Transducer and Activator of Transcription 3',
    'MAPK1': 'Mitogen-Activated Protein Kinase 1',
    'AKT1': 'Protein Kinase B',
    'mTOR': 'Mechanistic Target of Rapamycin',
    'PARP1': 'Poly(ADP-Ribose) Polymerase 1',
    'VEGFA': 'Vascular Endothelial Growth Factor A',
    'FLT1': 'Fms-Like Tyrosine Kinase 1',
    'KDR': 'Kinase Insert Domain Receptor',
    'FGFR1': 'Fibroblast Growth Factor Receptor 1',
    'ERBB3': 'Receptor Tyrosine-Protein Kinase erbB-3',
    'ERBB4': 'Receptor Tyrosine-Protein Kinase erbB-4',
    'MET': 'Mesenchymal-Epithelial Transition Factor',
    'ROS1': 'ROS Proto-Oncogene 1',
    'ALK': 'Anaplastic Lymphoma Kinase',
    'PDGFRA': 'Platelet-Derived Growth Factor Receptor Alpha',
    'PDGFRB': 'Platelet-Derived Growth Factor Receptor Beta',
    'SRC': 'Proto-Oncogene Tyrosine-Protein Kinase Src',
    'LYN': 'Proto-Oncogene Tyrosine-Protein Kinase Lyn',
    'YES1': 'Proto-Oncogene Tyrosine-Protein Kinase Yes',
    'FYN': 'Proto-Oncogene Tyrosine-Protein Kinase Fyn',
    'BTK': 'Bruton Tyrosine Kinase',
    'NTRK1': 'Neurotrophic Receptor Tyrosine Kinase 1',
}

# Model Performance Targets
DTI_AUC_TARGET = 0.85
ADMET_TOXICITY_ACCURACY_TARGET = 0.80
ADMET_F1_TARGET = 0.78
INFERENCE_TIME_LIMIT = 5.0  # seconds
