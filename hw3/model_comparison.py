#!/usr/bin/env python3
"""
Model Comparison and Visualization Script

This script:
1. Compares all 4 models using Dice and IoU metrics
2. Shows visual comparison of predictions on a selected image
3. Creates side-by-side plots showing original, ground truth, and all model predictions
"""

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd

# Import our custom modules
from load_models import load_models, dice_coef, dice_loss, iou_coef
from data_loader import create_dataset, load_single_image, load_image, load_mask

def evaluate_all_models():
    """
    Evaluate all models on test data and return metrics.
    
    Returns:
        dict: Results containing dice and IoU scores for each model
    """
    print("🔬 Evaluating all models on test data...")
    print("=" * 60)
    
    # Load models
    models = load_models()
    
    # Load test data (batch size 1 for easier processing)
    test_ds, _ = create_dataset("test", batch_size=1, use_padding=False)
    
    if test_ds is None:
        print("❌ Failed to load test data!")
        return None
    
    results = {}
    
    # Evaluate each model
    for model_name, model in models.items():
        if model is None:
            print(f"❌ {model_name}: Not loaded")
            continue
            
        print(f"\n🔍 Evaluating {model_name}...")
        
        dice_scores = []
        iou_scores = []
        
        # Test on all available samples
        for images, masks in test_ds:
            predictions = model.predict(images, verbose=0)
            
            # Calculate metrics
            dice_score = dice_coef(masks, predictions).numpy()
            iou_score = iou_coef(masks, predictions).numpy()
            
            dice_scores.append(dice_score)
            iou_scores.append(iou_score)
        
        avg_dice = np.mean(dice_scores)
        avg_iou = np.mean(iou_scores)
        std_dice = np.std(dice_scores)
        std_iou = np.std(iou_scores)
        
        results[model_name] = {
            'dice_scores': dice_scores,
            'iou_scores': iou_scores,
            'avg_dice': avg_dice,
            'avg_iou': avg_iou,
            'std_dice': std_dice,
            'std_iou': std_iou,
            'parameters': model.count_params()
        }
        
        print(f"  📊 Dice Score: {avg_dice:.4f} ± {std_dice:.4f}")
        print(f"  📊 IoU Score:  {avg_iou:.4f} ± {std_iou:.4f}")
        print(f"  🔢 Parameters: {model.count_params():,}")
    
    return results

def create_comparison_table(results):
    """
    Create a comparison table of all models.
    
    Args:
        results: Dictionary of evaluation results
    """
    print("\n" + "=" * 80)
    print("📈 MODEL COMPARISON RESULTS")
    print("=" * 80)
    
    if not results:
        print("❌ No results to display")
        return
    
    # Create DataFrame for better formatting
    data = []
    for model_name, result in results.items():
        data.append({
            'Model': model_name,
            'Dice Score': f"{result['avg_dice']:.4f} ± {result['std_dice']:.4f}",
            'IoU Score': f"{result['avg_iou']:.4f} ± {result['std_iou']:.4f}",
            'Parameters': f"{result['parameters']:,}",
            'Dice_Raw': result['avg_dice'],
            'IoU_Raw': result['avg_iou']
        })
    
    df = pd.DataFrame(data)
    df = df.sort_values('Dice_Raw', ascending=False)
    
    print(f"{'Rank':<4} {'Model Name':<35} {'Dice Score':<18} {'IoU Score':<18} {'Parameters':<12}")
    print("-" * 85)
    
    for i, row in df.iterrows():
        rank_emoji = "🥇" if df.index.tolist().index(i) == 0 else "🥈" if df.index.tolist().index(i) == 1 else "🥉" if df.index.tolist().index(i) == 2 else f" {df.index.tolist().index(i)+1}."
        print(f"{rank_emoji:<4} {row['Model']:<35} {row['Dice Score']:<18} {row['IoU Score']:<18} {row['Parameters']:<12}")
    
    best_model = df.iloc[0]['Model']
    print(f"\n🏆 Best performing model: {best_model}")
    print(f"   Dice Score: {df.iloc[0]['Dice Score']}")
    print(f"   IoU Score: {df.iloc[0]['IoU Score']}")

def visualize_predictions_comparison(image_idx=0):
    """
    Create a comprehensive visualization comparing all model predictions.
    
    Args:
        image_idx: Index of the test image to use for comparison (0-19 for test set)
    """
    print(f"\n🎨 Creating visual comparison for test image {image_idx}...")
    
    # Load models
    models = load_models()
    valid_models = {name: model for name, model in models.items() if model is not None}
    
    if not valid_models:
        print("❌ No valid models found!")
        return
    
    # Get the specific image and mask
    img_dir = Path("Data/test/image")
    mask_dir = Path("Data/test/mask")
    
    # Get sorted list of image files
    img_files = sorted([f for f in img_dir.glob("*.png") if not f.name.endswith(':Zone.Identifier')])
    
    if image_idx >= len(img_files):
        print(f"❌ Image index {image_idx} out of range. Available: 0-{len(img_files)-1}")
        return
    
    img_path = img_files[image_idx]
    mask_path = mask_dir / img_path.name
    
    if not mask_path.exists():
        print(f"❌ Mask file not found: {mask_path}")
        return
    
    print(f"📸 Using image: {img_path.name}")
    
    # Load original image and mask
    original_image = load_image(str(img_path))
    ground_truth_mask = load_mask(str(mask_path))
    
    # Prepare image for model prediction (add batch dimension)
    input_image = tf.expand_dims(original_image, 0)
    
    # Get predictions from all models
    predictions = {}
    metrics = {}
    
    for model_name, model in valid_models.items():
        pred = model.predict(input_image, verbose=0)[0]  # Remove batch dimension
        predictions[model_name] = pred
        
        # Calculate metrics for this specific image
        dice_score = dice_coef(tf.expand_dims(ground_truth_mask, 0), tf.expand_dims(pred, 0)).numpy()
        iou_score = iou_coef(tf.expand_dims(ground_truth_mask, 0), tf.expand_dims(pred, 0)).numpy()
        
        metrics[model_name] = {
            'dice': dice_score,
            'iou': iou_score
        }
    
    # Create visualization
    num_models = len(valid_models)
    fig, axes = plt.subplots(2, num_models + 2, figsize=(4*(num_models + 2), 8))
    
    # Original image (top left)
    axes[0, 0].imshow(original_image)
    axes[0, 0].set_title('Original Image', fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')
    
    # Ground truth mask (bottom left)
    axes[1, 0].imshow(ground_truth_mask.squeeze(), cmap='gray')
    axes[1, 0].set_title('Ground Truth Mask', fontsize=12, fontweight='bold')
    axes[1, 0].axis('off')
    
    # Empty space (top row, second column)
    axes[0, 1].axis('off')
    axes[1, 1].axis('off')
    
    # Model predictions
    for idx, (model_name, prediction) in enumerate(predictions.items()):
        col_idx = idx + 2
        
        # Prediction mask (top row)
        pred_squeezed = prediction.squeeze()
        axes[0, col_idx].imshow(pred_squeezed, cmap='gray')
        dice_val = metrics[model_name]['dice']
        iou_val = metrics[model_name]['iou']
        axes[0, col_idx].set_title(f'{model_name}\nDice: {dice_val:.3f}, IoU: {iou_val:.3f}', 
                                   fontsize=10, fontweight='bold')
        axes[0, col_idx].axis('off')
        
        # Overlay prediction on original (bottom row)
        axes[1, col_idx].imshow(original_image)
        axes[1, col_idx].imshow(pred_squeezed, alpha=0.5, cmap='Reds')
        axes[1, col_idx].set_title(f'{model_name} Overlay', fontsize=10, fontweight='bold')
        axes[1, col_idx].axis('off')
    
    plt.suptitle(f'Model Predictions Comparison - Image: {img_path.name}', 
                 fontsize=16, fontweight='bold', y=0.95)
    plt.tight_layout()
    
    # Save the figure
    output_path = f"model_comparison_image_{image_idx}.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"💾 Visualization saved as: {output_path}")
    
    # Print detailed metrics for this image
    print(f"\n📊 Detailed metrics for {img_path.name}:")
    print("-" * 50)
    for model_name, metric in metrics.items():
        print(f"{model_name:<35} Dice: {metric['dice']:.4f}, IoU: {metric['iou']:.4f}")

def main():
    """
    Main function to run complete model comparison.
    """
    print("🎯 U-Net Models Comprehensive Comparison")
    print("=" * 60)
    
    # Evaluate all models
    results = evaluate_all_models()
    
    if results:
        # Show comparison table
        create_comparison_table(results)
        
        # Create visual comparison
        print(f"\n🖼️  Available test images: 0-19")
        image_choice = 0  # You can change this to any number 0-19
        visualize_predictions_comparison(image_choice)
        
        # Optionally, create visualizations for multiple images
        print(f"\n🎨 Creating additional comparisons...")
        for img_idx in [1, 5, 10]:  # Compare on images 1, 5, and 10
            if img_idx < 20:  # Make sure we don't exceed available images
                visualize_predictions_comparison(img_idx)
    
    print(f"\n✅ Comparison completed!")
    print(f"📈 Check the generated PNG files for visual comparisons")

if __name__ == "__main__":
    main()