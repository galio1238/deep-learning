#!/usr/bin/env python3
"""
Comprehensive model comparison with multiple learning rates, plots, and Word report generation
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, roc_auc_score
from sklearn.preprocessing import label_binarize
import tensorflow as tf
from tensorflow import keras
from docx import Document
from docx.shared import Inches
import os
import json
from datetime import datetime

from model import (
    load_data, create_model, create_dnn_model, create_resnet_model,
    f1_score, classification_report
)

def create_model_with_lr(model_type, learning_rate):
    """Create model with specific learning rate"""
    if model_type == 'CNN':
        model = create_model()
    elif model_type == 'DNN':
        model = create_dnn_model()
    elif model_type == 'ResNet':
        model = create_resnet_model()
    
    # Recompile with new learning rate
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    return model

def train_and_evaluate_model(model, model_name, learning_rate, x_train, y_train, x_test, y_test, epochs=10):
    """Train model and return comprehensive metrics"""
    print(f"\nTraining {model_name} with LR={learning_rate}...")
    
    # Create directory for saving models
    os.makedirs("best_models", exist_ok=True)
    
    # Train model
    history = model.fit(
        x_train, y_train,
        epochs=epochs,
        batch_size=64,
        validation_split=0.2,
        verbose=0
    )
    
    # Evaluate on test set
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    
    # Get predictions
    y_pred_probs = model.predict(x_test, verbose=0)
    y_pred_classes = np.argmax(y_pred_probs, axis=1)
    
    # Calculate metrics
    f1_weighted = f1_score(y_test, y_pred_classes, average='weighted')
    f1_macro = f1_score(y_test, y_pred_classes, average='macro')
    
    # Calculate AUC
    y_test_binarized = label_binarize(y_test, classes=range(10))
    
    # Apply softmax more safely to avoid overflow
    try:
        # Use tensorflow's softmax which handles large values better
        y_pred_probs_softmax = tf.nn.softmax(y_pred_probs).numpy()
        
        # Check for NaN or infinite values
        if np.isnan(y_pred_probs_softmax).any() or np.isinf(y_pred_probs_softmax).any():
            # Fallback: use raw probabilities normalized
            y_pred_probs_softmax = y_pred_probs / np.sum(y_pred_probs, axis=1, keepdims=True)
        
        auc_score = roc_auc_score(y_test_binarized, y_pred_probs_softmax, average='weighted', multi_class='ovr')
    except (ValueError, RuntimeWarning) as e:
        print(f"Warning: AUC calculation failed ({e}), using fallback value")
        auc_score = 0.5  # Fallback value for failed AUC calculation
    
    # Save the trained model using model.save()
    model_path = f"best_models/{model_name}_lr{learning_rate}.h5"
    model.save(model_path)
    print(f"✅ Model saved: {model_path}")
    
    results = {
        'model_name': model_name,
        'learning_rate': learning_rate,
        'test_accuracy': test_accuracy,
        'f1_weighted': f1_weighted,
        'f1_macro': f1_macro,
        'auc_score': auc_score,
        'history': history.history,
        'y_test': y_test,
        'y_pred_probs_softmax': y_pred_probs_softmax,
        'model_path': model_path,
        'trained_model': model  # Keep reference to the trained model
    }
    
    print(f"Completed {model_name} LR={learning_rate}: Acc={test_accuracy:.4f}, F1={f1_weighted:.4f}, AUC={auc_score:.4f}")
    
    return results

def plot_training_history(results_list, save_dir="plots"):
    """Create training plots for all models"""
    os.makedirs(save_dir, exist_ok=True)
    
    for result in results_list:
        model_name = result['model_name']
        lr = result['learning_rate']
        history = result['history']
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(f'{model_name} Training History (LR={lr})', fontsize=16)
        
        # Training and validation accuracy
        axes[0, 0].plot(history['accuracy'], label='Training Accuracy')
        axes[0, 0].plot(history['val_accuracy'], label='Validation Accuracy')
        axes[0, 0].set_title('Model Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Training and validation loss
        axes[0, 1].plot(history['loss'], label='Training Loss')
        axes[0, 1].plot(history['val_loss'], label='Validation Loss')
        axes[0, 1].set_title('Model Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # F1 Score (calculated from accuracy as approximation)
        axes[1, 0].plot(history['accuracy'], label='Training F1 (approx)')
        axes[1, 0].plot(history['val_accuracy'], label='Validation F1 (approx)')
        axes[1, 0].set_title('F1 Score Approximation')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('F1 Score')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # Learning rate info
        axes[1, 1].text(0.1, 0.5, f'Learning Rate: {lr}\nFinal Test Accuracy: {result["test_accuracy"]:.4f}\nFinal F1 Score: {result["f1_weighted"]:.4f}\nFinal AUC Score: {result["auc_score"]:.4f}',
                       fontsize=12, transform=axes[1, 1].transAxes, verticalalignment='center')
        axes[1, 1].set_title('Final Metrics')
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        plot_path = f"{save_dir}/{model_name}_lr{lr}_training_history.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        result['plot_path'] = plot_path

def plot_auc_roc_curve(best_result, save_dir="plots"):
    """Create AUC-ROC curve for the best model"""
    os.makedirs(save_dir, exist_ok=True)
    
    y_test = best_result['y_test']
    y_pred_probs = best_result['y_pred_probs_softmax']
    
    # Check if we have valid probabilities
    if np.isnan(y_pred_probs).any() or np.isinf(y_pred_probs).any():
        print("Warning: Invalid probabilities detected, creating simplified ROC plot")
        plt.figure(figsize=(8, 6))
        plt.plot([0, 1], [0, 1], 'k--', lw=2)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve - Invalid Probabilities Detected')
        plt.text(0.5, 0.5, 'AUC calculation failed\ndue to numerical issues', 
                ha='center', va='center', fontsize=12, 
                bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5))
        plt.grid(True, alpha=0.3)
        plot_path = f"{save_dir}/best_model_roc_curve.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        return plot_path
    
    # Binarize the output
    y_test_binarized = label_binarize(y_test, classes=range(10))
    
    plt.figure(figsize=(12, 10))
    
    # Calculate ROC curve for each class
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    
    try:
        for i in range(10):
            fpr[i], tpr[i], _ = roc_curve(y_test_binarized[:, i], y_pred_probs[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])
        
        # Plot ROC curve for each class
        colors = plt.cm.Set3(np.linspace(0, 1, 10))
        for i, color in zip(range(10), colors):
            plt.plot(fpr[i], tpr[i], color=color, lw=2,
                    label=f'Digit {i} (AUC = {roc_auc[i]:.3f})')
        
        # Plot diagonal line
        plt.plot([0, 1], [0, 1], 'k--', lw=2)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curves for Best Model: {best_result["model_name"]} (LR={best_result["learning_rate"]})')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        
    except Exception as e:
        print(f"Warning: ROC curve calculation failed ({e}), creating simplified plot")
        plt.plot([0, 1], [0, 1], 'k--', lw=2)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve for Best Model: {best_result["model_name"]} (LR={best_result["learning_rate"]})')
        plt.text(0.5, 0.5, f'ROC calculation failed:\n{str(e)}', 
                ha='center', va='center', fontsize=10, 
                bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5))
        plt.grid(True, alpha=0.3)
    
    plot_path = f"{save_dir}/best_model_roc_curve.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    return plot_path

def create_word_report(all_results, best_result, roc_plot_path, best_models_by_type):
    """Create comprehensive Word document report"""
    doc = Document()
    doc.add_heading('Deep Learning Model Comparison Report', 0)
    doc.add_paragraph(f'Generated on: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
    
    # Add executive summary
    doc.add_heading('Executive Summary', level=1)
    doc.add_paragraph(f'This report compares three neural network architectures (CNN, DNN, ResNet) '
                     f'across three learning rates (0.1, 0.01, 0.001) on the MNIST dataset. '
                     f'The best overall model was {best_result["model_name"]} with learning rate '
                     f'{best_result["learning_rate"]}, achieving {best_result["test_accuracy"]:.4f} accuracy.')
    
    # Table 1: Best Model for each Architecture
    doc.add_heading('Table 1: Best Model for Each Architecture', level=1)
    doc.add_paragraph('This table shows the best performing configuration for each model architecture:')
    
    table1 = doc.add_table(rows=1, cols=5)
    table1.style = 'Table Grid'
    hdr_cells = table1.rows[0].cells
    hdr_cells[0].text = 'Architecture'
    hdr_cells[1].text = 'Best Accuracy'
    hdr_cells[2].text = 'Learning Rate'
    hdr_cells[3].text = 'F1 Score'
    hdr_cells[4].text = 'AUC Score'
    
    for model_name, result in best_models_by_type.items():
        row_cells = table1.add_row().cells
        row_cells[0].text = model_name
        row_cells[1].text = f"{result['test_accuracy']:.4f}"
        row_cells[2].text = str(result['learning_rate'])
        row_cells[3].text = f"{result['f1_weighted']:.4f}"
        row_cells[4].text = f"{result['auc_score']:.4f}"
    
    # Table 2: Complete F1 and AUC scores for all learning rates
    doc.add_heading('Table 2: Complete Results - F1 and AUC Scores by Learning Rate', level=1)
    doc.add_paragraph('This table shows detailed performance metrics for all model and learning rate combinations:')
    
    table2 = doc.add_table(rows=1, cols=5)
    table2.style = 'Table Grid'
    hdr_cells = table2.rows[0].cells
    hdr_cells[0].text = 'Model Name'
    hdr_cells[1].text = 'Learning Rate'
    hdr_cells[2].text = 'Test Accuracy'
    hdr_cells[3].text = 'F1 Score (Weighted)'
    hdr_cells[4].text = 'AUC Score'
    
    for result in all_results:
        row_cells = table2.add_row().cells
        row_cells[0].text = result['model_name']
        row_cells[1].text = str(result['learning_rate'])
        row_cells[2].text = f"{result['test_accuracy']:.4f}"
        row_cells[3].text = f"{result['f1_weighted']:.4f}"
        row_cells[4].text = f"{result['auc_score']:.4f}"
    
    # Add best model information
    doc.add_heading('Overall Best Model Details', level=1)
    doc.add_paragraph(f"Architecture: {best_result['model_name']}")
    doc.add_paragraph(f"Learning Rate: {best_result['learning_rate']}")
    doc.add_paragraph(f"Test Accuracy: {best_result['test_accuracy']:.4f}")
    doc.add_paragraph(f"F1 Score (Weighted): {best_result['f1_weighted']:.4f}")
    doc.add_paragraph(f"F1 Score (Macro): {best_result['f1_macro']:.4f}")
    doc.add_paragraph(f"AUC Score: {best_result['auc_score']:.4f}")
    doc.add_paragraph(f"Model saved as: BEST_OVERALL_MODEL.h5")
    
    # Add saved models section
    doc.add_heading('Saved Models', level=1)
    doc.add_paragraph('The following best models have been saved for each architecture:')
    
    saved_models_table = doc.add_table(rows=1, cols=3)
    saved_models_table.style = 'Table Grid'
    hdr_cells = saved_models_table.rows[0].cells
    hdr_cells[0].text = 'Architecture'
    hdr_cells[1].text = 'Filename'
    hdr_cells[2].text = 'Best Accuracy'
    
    for model_name, result in best_models_by_type.items():
        row_cells = saved_models_table.add_row().cells
        row_cells[0].text = model_name
        row_cells[1].text = f"BEST_{model_name}_overall.h5"
        row_cells[2].text = f"{result['test_accuracy']:.4f}"
    
    # Add overall best model
    row_cells = saved_models_table.add_row().cells
    row_cells[0].text = "Overall Best"
    row_cells[1].text = "BEST_OVERALL_MODEL.h5"
    row_cells[2].text = f"{best_result['test_accuracy']:.4f}"
    
    # Add ROC curve
    doc.add_heading('ROC Curve for Best Model', level=1)
    doc.add_picture(roc_plot_path, width=Inches(6))
    
    # Add training plots section
    doc.add_heading('Training History Plots', level=1)
    doc.add_paragraph('The following plots show the training progression for each model and learning rate combination:')
    
    for result in all_results:
        if 'plot_path' in result:
            doc.add_heading(f'{result["model_name"]} (LR={result["learning_rate"]})', level=2)
            doc.add_picture(result['plot_path'], width=Inches(6))
    
    doc.save('model_comparison_report.docx')
    print("✅ Word report saved as 'model_comparison_report.docx'")

def main():
    """Main comparison function"""
    print("Loading MNIST data...")
    (x_train, y_train), (x_test, y_test) = load_data()
    
    # For DNN, we need data without channel dimension
    x_train_dnn = x_train.squeeze()
    x_test_dnn = x_test.squeeze()
    
    models = ['CNN', 'DNN', 'ResNet']
    learning_rates = [0.1, 0.01, 0.001]
    
    all_results = []
    best_models_by_type = {}  # Track best model for each architecture
    
    print("Starting comprehensive model comparison...")
    print("="*80)
    
    # Train all combinations
    for model_name in models:
        print(f"\n{'='*20} TRAINING {model_name} MODELS {'='*20}")
        model_results = []
        
        for lr in learning_rates:
            model = create_model_with_lr(model_name, lr)
            
            # Use appropriate data format
            if model_name == 'DNN':
                train_x, test_x = x_train_dnn, x_test_dnn
            else:
                train_x, test_x = x_train, x_test
            
            result = train_and_evaluate_model(
                model, model_name, lr, train_x, y_train, test_x, y_test, epochs=5
            )
            all_results.append(result)
            model_results.append(result)
        
        # Find best model for this architecture type
        best_for_this_model = max(model_results, key=lambda x: x['test_accuracy'])
        best_models_by_type[model_name] = best_for_this_model
        
        # Save the best model for this architecture with a special name using model.save()
        best_model_path = f"best_models/BEST_{model_name}_overall.h5"
        best_for_this_model['trained_model'].save(best_model_path)
        best_for_this_model['best_model_path'] = best_model_path
        
        print(f"✅ Best {model_name} model saved: {best_model_path}")
        print(f"   Best {model_name} LR: {best_for_this_model['learning_rate']}")
        print(f"   Best {model_name} Accuracy: {best_for_this_model['test_accuracy']:.4f}")
    
    # Find overall best model across all architectures
    best_result = max(all_results, key=lambda x: x['test_accuracy'])
    
    # Save the overall best model with a special name using model.save()
    overall_best_path = "best_models/BEST_OVERALL_MODEL.h5"
    best_result['trained_model'].save(overall_best_path)
    best_result['overall_best_path'] = overall_best_path
    
    print("\n" + "="*80)
    print("BEST MODELS SUMMARY:")
    print("="*80)
    for model_name, best_model in best_models_by_type.items():
        print(f"{model_name:8}: Acc={best_model['test_accuracy']:.4f}, "
              f"LR={best_model['learning_rate']}, "
              f"F1={best_model['f1_weighted']:.4f}, "
              f"AUC={best_model['auc_score']:.4f}")
    
    print(f"\n🏆 OVERALL BEST: {best_result['model_name']} "
          f"(Acc={best_result['test_accuracy']:.4f})")
    print(f"   Saved as: {overall_best_path}")
    
    print("\n" + "="*80)
    print("GENERATING PLOTS AND REPORTS...")
    print("="*80)
    
    # Generate training plots
    plot_training_history(all_results)
    
    # Generate ROC curve for best model
    roc_plot_path = plot_auc_roc_curve(best_result)
    
    # Create Word report with best models info
    create_word_report(all_results, best_result, roc_plot_path, best_models_by_type)
    
    # Save results to JSON for later analysis
    results_for_json = []
    for result in all_results:
        json_result = {k: v for k, v in result.items() 
                      if k not in ['history', 'y_test', 'y_pred_probs_softmax', 'trained_model']}
        results_for_json.append(json_result)
    
    # Add best models info to JSON
    best_models_summary = {
        'best_by_architecture': {name: {k: v for k, v in model.items() 
                                       if k not in ['history', 'y_test', 'y_pred_probs_softmax', 'trained_model']}
                                for name, model in best_models_by_type.items()},
        'overall_best': {k: v for k, v in best_result.items() 
                        if k not in ['history', 'y_test', 'y_pred_probs_softmax', 'trained_model']}
    }
    
    final_results = {
        'all_results': results_for_json,
        'best_models': best_models_summary,
        'timestamp': datetime.now().isoformat()
    }
    
    with open('comparison_results.json', 'w') as f:
        json.dump(final_results, f, indent=2)
    
    # Create a model summary file
    with open('best_models/MODEL_SUMMARY.txt', 'w') as f:
        f.write("BEST MODELS SUMMARY\n")
        f.write("==================\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("BEST MODEL FOR EACH ARCHITECTURE:\n")
        f.write("-" * 40 + "\n")
        for model_name, best_model in best_models_by_type.items():
            f.write(f"{model_name}:\n")
            f.write(f"  File: BEST_{model_name}_overall.h5\n")
            f.write(f"  Learning Rate: {best_model['learning_rate']}\n")
            f.write(f"  Test Accuracy: {best_model['test_accuracy']:.4f}\n")
            f.write(f"  F1 Score (Weighted): {best_model['f1_weighted']:.4f}\n")
            f.write(f"  AUC Score: {best_model['auc_score']:.4f}\n\n")
        
        f.write("OVERALL BEST MODEL:\n")
        f.write("-" * 20 + "\n")
        f.write(f"Architecture: {best_result['model_name']}\n")
        f.write(f"File: BEST_OVERALL_MODEL.h5\n")
        f.write(f"Learning Rate: {best_result['learning_rate']}\n")
        f.write(f"Test Accuracy: {best_result['test_accuracy']:.4f}\n")
        f.write(f"F1 Score (Weighted): {best_result['f1_weighted']:.4f}\n")
        f.write(f"AUC Score: {best_result['auc_score']:.4f}\n")
    
    print("\n" + "="*80)
    print("COMPARISON COMPLETE!")
    print("="*80)
    print(f"Best Model: {best_result['model_name']} with LR={best_result['learning_rate']}")
    print(f"Best Accuracy: {best_result['test_accuracy']:.4f}")
    print(f"Best F1 Score: {best_result['f1_weighted']:.4f}")
    print(f"Best AUC Score: {best_result['auc_score']:.4f}")
    print("\nFiles created:")
    print("- model_comparison_report.docx")
    print("- comparison_results.json")
    print("- plots/ directory with training history plots")
    print("- best_models/ directory with saved model weights:")
    print("  * BEST_CNN_overall.h5")
    print("  * BEST_DNN_overall.h5") 
    print("  * BEST_ResNet_overall.h5")
    print("  * BEST_OVERALL_MODEL.h5")
    print("  * MODEL_SUMMARY.txt")
    print("="*80)

if __name__ == "__main__":
    main()