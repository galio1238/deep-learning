#!/usr/bin/env python3
"""
Quick test of the enhanced compare_models with best model saving
"""

import sys
import os
sys.path.append('.')

# Import our enhanced comparison functions
from compare_models import main

if __name__ == "__main__":
    # Set epochs to 2 for quick testing
    import compare_models
    
    # Temporarily modify the epochs in the train_and_evaluate_model function
    original_main = compare_models.main
    
    def quick_main():
        print("Running QUICK TEST with 2 epochs...")
        # Monkey patch the epochs parameter
        original_train = compare_models.train_and_evaluate_model
        
        def quick_train(*args, **kwargs):
            kwargs['epochs'] = 2
            return original_train(*args, **kwargs)
        
        compare_models.train_and_evaluate_model = quick_train
        
        try:
            original_main()
        finally:
            # Restore original function
            compare_models.train_and_evaluate_model = original_train
    
    quick_main()