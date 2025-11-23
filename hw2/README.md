# MNIST Model Testing

This repository contains scripts for training and testing deep learning models on the MNIST handwritten digit dataset.

## Overview

The project includes several model architectures:
- **CNN** (Convolutional Neural Network)
- **DNN** (Deep Neural Network)  
- **ResNet** (Residual Neural Network)

## Testing Pre-trained Models

### Prerequisites

Before running the test script, ensure you have:

1. **Python 3.x** installed on your system
2. **Virtual environment** set up with required dependencies
3. **Pre-trained model files** in the `best_models/` directory

### Required Dependencies

The following Python packages are required:
- `tensorflow` (for loading models and MNIST dataset)
- `numpy` (for numerical operations)
- `scikit-learn` (for evaluation metrics)


### Running the Test Script

To evaluate all pre-trained models on the MNIST test dataset:

```bash
python3 test_model.py
```

### What the Script Does

The `test_model.py` script:

1. **Loads the MNIST test dataset** (10,000 samples)
2. **Evaluates each best model:**
   - `BEST_CNN_overall.h5` - Best CNN model
   - `BEST_DNN_overall.h5` - Best DNN model  
   - `BEST_ResNet_overall.h5` - Best ResNet model

3. **Provides detailed metrics** for each model:
   - Overall accuracy score

4. **Displays a summary comparison** ranking models by accuracy

### Expected Output

The script will display:
- Test dataset information
- Individual model evaluation results
- Detailed classification reports
- Final summary table with accuracy rankings

### Notes

- The script automatically downloads the MNIST dataset if not already cached
- Test results are consistent across runs (no randomness in evaluation)
- Models were trained on the MNIST training set and are evaluated on the separate test set
- All models use the same preprocessing (normalization to [0,1] range)