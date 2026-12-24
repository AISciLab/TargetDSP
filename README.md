# TargetDSP

**TargetDSP** (Target-aware Drug Sensitivity Prediction) predicts how a cancer cell line responds to a drug. It estimates **log₂(AUC)**, the base-2 logarithm of the area under the dose–response curve. In the CTRP experiments, lower values indicate greater drug sensitivity.

This PyTorch implementation combines tandem mass spectra and molecular structure with gene expression and genetic dependency scores. 

## Quick start

Run from the repository root in a fresh Python environment. The CPU test runs without study data or pretrained weights. We tested it with Python 3.9.23 and PyTorch 2.1.2.

```bash
python -m pip install -r requirements.txt

```

## Training data

The study used 16,543 response measurements from the Cancer Therapeutics Response Portal (CTRP) across 101 drugs and 231 cell lines. MS/MS spectra came from MassSpecGym and molecular structures from PubChem SMILES. Of the 100 genes with the most variable dependency scores in DepMap Public 24Q4, 93 were present in the expression data.


## Train and evaluate







