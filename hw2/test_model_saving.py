#!/usr/bin/env python3
"""
Test script to verify model.save() functionality
"""

from model import load_data, create_model, create_dnn_model, create_resnet_model
import tensorflow as tf
from tensorflow import keras
import os

def test_model_saving():
    """Test that all models can be saved and loaded correctly"""
    print("Testing model.save() functionality...")
    
    # Create test directory
    os.makedirs("test_models", exist_ok=True)
    
    # Load a small subset of data for quick testing
    (x_train, y_train), (x_test, y_test) = load_data()
    x_train_small = x_train[:100]
    y_train_small = y_train[:100]
    x_test_small = x_test[:50]
    y_test_small = y_test[:50]
    
    models_to_test = [
        ('CNN', create_model(), x_train_small, x_test_small),
        ('DNN', create_dnn_model(), x_train_small.squeeze(), x_test_small.squeeze()),
        ('ResNet', create_resnet_model(), x_train_small, x_test_small)
    ]
    
    for model_name, model, train_x, test_x in models_to_test:
        print(f"\nTesting {model_name}...")
        
        # Quick training (1 epoch)
        model.fit(train_x, y_train_small, epochs=1, verbose=0)
        
        # Test prediction before saving
        pred_before = model.predict(test_x, verbose=0)
        
        # Save model
        model_path = f"test_models/{model_name}_test.h5"
        model.save(model_path)
        print(f"✅ {model_name} saved to {model_path}")
        
        # Load model
        loaded_model = keras.models.load_model(model_path)
        print(f"✅ {model_name} loaded successfully")
        
        # Test prediction after loading
        pred_after = loaded_model.predict(test_x, verbose=0)
        
        # Verify predictions are the same
        import numpy as np
        if np.allclose(pred_before, pred_after, rtol=1e-5):
            print(f"✅ {model_name} predictions match after save/load")
        else:
            print(f"❌ {model_name} predictions don't match!")
    
    print("\n" + "="*50)
    print("Model saving test completed!")
    print("Files created in test_models/ directory:")
    for file in os.listdir("test_models"):
        if file.endswith('.h5'):
            print(f"  - {file}")
    print("="*50)

if __name__ == "__main__":
    test_model_saving()