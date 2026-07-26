CancerDTI — 
AI Drug Discovery SystemCancerDTI is an open-source, AI-powered system that predicts the interaction between a drug molecule and a cancer-related protein target. It is designed specifically for small labs, researchers in developing countries, and students who want to understand the decision, not just the answer.  
🚨 The ProblemDeveloping a single drug costs an average of $2.5 billion.  
The process takes 10–15 years per drug.
There is an 86% failure rate in clinical trials.  Existing AI tools are often closed-source, inaccessible black boxes that require deep cheminformatics knowledge and cost millions in licensing fees.  
💡 The SolutionCancerDTI combines Graph Neural Networks (GNNs) for molecular understanding, protein language models for biological target encoding, and an explainability layer. It visually shows why a particular molecule is predicted to be effective or harmful, atom by atom.  

Core ModulesModule 
       1: DTI Predictor: Predicts whether a drug molecule will bind to a cancer protein target. It outputs a binding score (0–1) and a prediction confidence interval.  Module 
       2: ADMET Screener: Predicts the drug's safety and bioavailability profile. It generates scores for Absorption, Distribution, Metabolism, Excretion, and Toxicity.  
       Module 3: Explainer & Visualiser: Shows why the model made its prediction. It generates an atom-by-atom attention heatmap and an interactive 3D structure. 
🏗️ System ArchitectureThe high-level architecture of the system is designed as follows:  Plaintext  USER INPUT (Drug Name / SMILES + Cancer Target)
       |                          |
       v                          v
  Drug Encoder               Protein Encoder
  (GNN via RDKit)            (ESM2 via HuggingFace)
       |                          |
       +---------> FUSION <-------+
                      |
              Fully Connected
                 Layers
                    |
         +----------+----------+
         |          |          |
    DTI Score    ADMET       Explainer
   (0-1 Prob)   Profile    (Atom Heatmap)
         |          |          |
         +----------+----------+
                    |
          STREAMLIT WEB INTERFACE
       (Interactive Dashboard + 3D Viewer)
✨ Key FeaturesAccessible Drug Input: Users can type a drug name or SMILES string. The system auto-fetches SMILES from PubChem if a drug name is given.  Cancer Target Selection: Includes a dropdown of the top 50 validated cancer protein targets sourced from the COSMIC database.  Overall Drug Viability Score: A composite score combining DTI and ADMET metrics into a single 0–100 rating with a color-coded verdict.  
Explainability Heatmap: Utilizes GNNExplainer to generate atom-level attention visualizations. 
Each atom is colored by its contribution to the binding prediction (green = positive, red = negative, grey = neutral).  
3D Molecular Viewer: Features an interactive 3D structure using py3Dmol embedded in the web app, allowing users to rotate, zoom, and inspect molecules. 
Uncertainty Reporting: Implements Monte Carlo Dropout to generate and display a 95% confidence interval on the DTI score. 
🛠️ Technology StackCore: Python 3.11  Deep Learning & GNNs: PyTorch, PyTorch Geometric  Classical ML: Scikit-learn 
Protein Language Model: ESM2 (Meta AI via HuggingFace)  Cheminformatics: RDKit  Explainability: Captum, GNNExplainer  
Visualisation: py3Dmol, Matplotlib, Seaborn  Web App & Deployment: Streamlit, HuggingFace Spaces  
📊 Data SourcesChEMBL: Provides primary training data for the DTI model and ADMET labels.
BindingDB: Serves as secondary DTI training data and validation set.  
COSMIC (Cancer Gene Census): Source of the validated cancer target proteins.  
UniProt: Provides full amino acid sequences for the ESM2 encoder.  
Tox21 Challenge Dataset: Used for training the ADMET toxicity classifier.  
PubChem: Facilitates drug name to SMILES conversion. 
📈 Success Metrics  DTI Prediction AUC-ROC: >= 0.85 
ADMET Toxicity Accuracy: >= 80%  ADMET F1 Score: >= 0.78  
Explainability Coverage: 100% of predictions must have an atom-level explanation 
Inference Speed: < 5 seconds per drug-target pair 
👨‍💻 AuthorDeveloped by Anirudh Koppuravuri, a Computer Science and Engineering junior at Vellore Institute of Technology(VIT) 
