# ENZYMES GNN Model Testing

## Setup Instructions

1. **Create a Python virtual environment** (recommended):
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

2. **Install required dependencies:**
   ```bash
   pip install torch torch-geometric scikit-learn
   ```
   If you plan to generate reports or plots, also install:
   ```bash
   pip install python-docx matplotlib
   ```

3. **Download the ENZYMES dataset:**
   The script will automatically download the dataset using PyTorch Geometric's TUDataset loader.

## Running Model Tests

To test the best GCN models on the ENZYMES dataset:

```bash
python test_model.py
```

This script will:
- Load the ENZYMES dataset
- Load the best GCN-1 and GCN-2 layer models from the `best_models/` folder
- Evaluate both models on the test set
- Print their accuracy and F1 scores

