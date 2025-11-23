#!/usr/bin/env python3
"""
Demo script showing how the best model saving works for each architecture
"""

from model import load_data, create_model, create_dnn_model, create_resnet_model
from compare_models import create_model_with_lr, train_and_evaluate_model
import os

def demo_best_model_saving():
    """Demonstrate saving best models for each architecture"""
    print("DEMO: Best Model Saving for Each Architecture")
    print("=" * 60)
    
    # Load data
    print("Loading MNIST data...")
    (x_train, y_train), (x_test, y_test) = load_data()
    
    # Use smaller dataset for demo
    x_train_small = x_train[:2000]
    y_train_small = y_train[:2000]
    x_test_small = x_test[:500]
    y_test_small = y_test[:500]
    
    x_train_dnn = x_train_small.squeeze()
    x_test_dnn = x_test_small.squeeze()
    
    models = ['CNN', 'DNN', 'ResNet']
    learning_rates = [0.01, 0.001]  # Just 2 LRs for demo
    
    best_models_by_type = {}
    
    # Train each architecture with different learning rates
    for model_name in models:
        print(f"\n📊 TESTING {model_name} ARCHITECTURE")
        print("-" * 40)
        
        model_results = []
        
        for lr in learning_rates:
            print(f"  Training {model_name} with LR={lr}...")
            
            model = create_model_with_lr(model_name, lr)
            
            # Use appropriate data format
            if model_name == 'DNN':
                train_x, test_x = x_train_dnn, x_test_dnn
            else:
                train_x, test_x = x_train_small, x_test_small
            
            # Train and evaluate (2 epochs for demo)
            result = train_and_evaluate_model(
                model, model_name, lr, train_x, y_train_small, test_x, y_test_small, epochs=2
            )
            model_results.append(result)
            
            print(f"    Result: Accuracy={result['test_accuracy']:.4f}, F1={result['f1_weighted']:.4f}")
        
        # Find best model for this architecture
        best_for_this_model = max(model_results, key=lambda x: x['test_accuracy'])
        best_models_by_type[model_name] = best_for_this_model
        
        # Save the best model for this architecture
        best_model_path = f"best_models/BEST_{model_name}_overall.h5"
        os.makedirs("best_models", exist_ok=True)
        best_for_this_model['trained_model'].save(best_model_path)
        
        print(f"  🏆 BEST {model_name}: LR={best_for_this_model['learning_rate']}")
        print(f"      Accuracy: {best_for_this_model['test_accuracy']:.4f}")
        print(f"      Saved as: {best_model_path}")
    
    # Find overall best
    all_results = []
    for results in [best_models_by_type[model] for model in models]:
        all_results.append(results)
    
    overall_best = max(all_results, key=lambda x: x['test_accuracy'])
    overall_best_path = "best_models/BEST_OVERALL_MODEL.h5"
    overall_best['trained_model'].save(overall_best_path)
    
    print(f"\n🏆 OVERALL CHAMPION: {overall_best['model_name']}")
    print(f"   Saved as: {overall_best_path}")
    
    # Create summary
    print(f"\n📁 SAVED MODELS SUMMARY:")
    print("=" * 40)
    for model_name, result in best_models_by_type.items():
        print(f"Best {model_name:6}: BEST_{model_name}_overall.h5 (Acc: {result['test_accuracy']:.4f}, LR: {result['learning_rate']})")
    print(f"Best Overall: BEST_OVERALL_MODEL.h5 (Acc: {overall_best['test_accuracy']:.4f})")
    
    # Show files created
    print(f"\n📂 Files in best_models/ directory:")
    for file in sorted(os.listdir("best_models")):
        if file.endswith('.h5'):
            print(f"  ✅ {file}")

if __name__ == "__main__":
    demo_best_model_saving()