#!/usr/bin/env python3
"""
Test script to run ResNet model automatically
"""

from model import load_data, create_resnet_model, model_training

if __name__ == "__main__":
    print("Loading MNIST data...")
    (x_train, y_train), (x_test, y_test) = load_data()
    
    print("\n" + "="*50)
    print("TRAINING RESNET MODEL")
    print("="*50)
    
    print("Creating ResNet model...")
    model = create_resnet_model()
    
    print("\nResNet Model Summary:")
    print(model.summary())
    
    print("\nStarting training...")
    history, metrics = model_training(model, x_train, y_train, x_test, y_test)
    
    print("\n" + "="*50)
    print("FINAL RESNET METRICS SUMMARY:")
    print("="*50)
    print(f"Test Accuracy: {metrics['test_accuracy']:.4f}")
    print(f"F1 Score (weighted): {metrics['f1_weighted']:.4f}")
    print(f"F1 Score (macro): {metrics['f1_macro']:.4f}")
    print(f"AUC Score: {metrics['auc_score']:.4f}")
    print("="*50)