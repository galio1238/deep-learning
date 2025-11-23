#!/usr/bin/env python3
"""
Script to load the 4 U-Net models from different runs and assign them descriptive names.

The models are loaded from the seg_runs directory and assigned the following names:
1: unet2blocksNonormalization (from run1)
2: unet2blocksWithnormalization (from run2)  
3: unet3blocksNonormalization (from run3)
4: unet3blocksWithnormalization (from run4)
"""

import tensorflow as tf
from tensorflow import keras
import os
import sys
import numpy as np
from pathlib import Path

# Define custom metrics that might be used in the models
def dice_coef(y_true, y_pred, eps=1e-7):
    """
    Dice coefficient metric for image segmentation.
    
    Args:
        y_true: Ground truth masks
        y_pred: Predicted masks
        eps: Small epsilon value to avoid division by zero
    
    Returns:
        Dice coefficient value
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    intersection = tf.reduce_sum(y_true * y_pred, axis=[1,2,3])
    union = tf.reduce_sum(y_true + y_pred, axis=[1,2,3])
    return tf.reduce_mean((2. * intersection + eps) / (union + eps))

def dice_loss(y_true, y_pred):
    """
    Dice loss function for image segmentation.
    
    Args:
        y_true: Ground truth masks
        y_pred: Predicted masks
    
    Returns:
        Dice loss value (1 - dice_coef)
    """
    return 1 - dice_coef(y_true, y_pred)

def iou_coef(y_true, y_pred, smooth=1):
    """
    Intersection over Union (IoU) coefficient for image segmentation.
    
    Args:
        y_true: Ground truth masks
        y_pred: Predicted masks
        smooth: Smoothing factor to avoid division by zero
    
    Returns:
        IoU coefficient value
    """
    intersection = tf.reduce_sum(tf.abs(y_true * y_pred), axis=[1,2,3])
    union = tf.reduce_sum(y_true, axis=[1,2,3]) + tf.reduce_sum(y_pred, axis=[1,2,3]) - intersection
    return tf.reduce_mean((intersection + smooth) / (union + smooth), axis=0)

def load_models():
    """
    Load the 4 U-Net models from their respective run directories.
    
    Returns:
        dict: Dictionary containing the loaded models with descriptive names
    """
    
    # Define the base path for the model runs (relative path)
    base_path = "seg_runs"
    
    # Dictionary to store the loaded models
    models = {}
    
    # Model paths and their corresponding names
    model_configs = {
        "unet2blocksNonormalization": os.path.join(base_path, "run1", "ckpts", "best.keras"),
        "unet2blocksWithnormalization": os.path.join(base_path, "run2", "ckpts", "best.keras"),
        "unet3blocksNonormalization": os.path.join(base_path, "run3", "ckpts", "best.keras"),
        "unet3blocksWithnormalization": os.path.join(base_path, "run4", "ckpts", "best.keras")
    }
    
    print("Loading U-Net models...")
    print("=" * 50)
    
    # Define custom objects for model loading
    custom_objects = {
        'dice_coef': dice_coef,
        'dice_loss': dice_loss,
        'iou_coef': iou_coef
    }
    
    # Load each model
    for model_name, model_path in model_configs.items():
        try:
            if os.path.exists(model_path):
                print(f"Loading {model_name}...")
                model = keras.models.load_model(model_path, custom_objects=custom_objects)
                models[model_name] = model
                print(f"✓ Successfully loaded {model_name}")
                print(f"  Model input shape: {model.input_shape}")
                print(f"  Model output shape: {model.output_shape}")
                print(f"  Total parameters: {model.count_params():,}")
                print()
            else:
                print(f"✗ Model file not found: {model_path}")
                models[model_name] = None
        except Exception as e:
            print(f"✗ Error loading {model_name}: {str(e)}")
            models[model_name] = None
    
    print("=" * 50)
    print("Model loading complete!")
    
    # Print summary of loaded models
    loaded_count = sum(1 for model in models.values() if model is not None)
    print(f"Successfully loaded {loaded_count}/{len(models)} models")
    
    return models

def get_model_summary(models):
    """
    Print a summary of all loaded models.
    
    Args:
        models (dict): Dictionary of loaded models
    """
    print("\nModel Summary:")
    print("=" * 60)
    
    for name, model in models.items():
        if model is not None:
            print(f"\n{name}:")
            print(f"  Input Shape: {model.input_shape}")
            print(f"  Output Shape: {model.output_shape}")
            print(f"  Parameters: {model.count_params():,}")
            print(f"  Layers: {len(model.layers)}")
        else:
            print(f"\n{name}: Failed to load")

def index_by_numeric_stem(dirpath: Path):
    """
    Index files in a directory by their numeric stem (filename without extension).
    
    Args:
        dirpath: Path to directory containing files
        
    Returns:
        dict: Dictionary mapping numeric stems to file paths
    """
    out = {}
    for p in dirpath.iterdir():
        if p.is_file() and not p.name.startswith('.') and not p.name.endswith(':Zone.Identifier'):
            stem = p.stem
            if stem.isdigit():
                out[int(stem)] = p
    return out

def load_image(path):
    """
    Load and preprocess an image file.
    
    Args:
        path: Path to image file
        
    Returns:
        Preprocessed image tensor (256, 256, 3)
    """
    x = tf.io.read_file(path)
    x = tf.image.decode_image(x, channels=3, expand_animations=False)
    x = tf.image.resize(x, (256, 256), method="bilinear")
    x = tf.cast(x, tf.float32) / 255.0
    return x  # (256, 256, 3)

def load_mask(path):
    """
    Load and preprocess a mask file.
    
    Args:
        path: Path to mask file
        
    Returns:
        Preprocessed mask tensor (256, 256, 1)
    """
    m = tf.io.read_file(path)
    m = tf.image.decode_image(m, channels=1, expand_animations=False)
    m = tf.image.resize(m, (256, 256), method="nearest")  # preserve labels
    # If masks are 0/255, binarize; remove if masks already 0/1 or multi-class
    m = tf.cast(m > 127, tf.float32)
    return m  # (256, 256, 1)

def load_pair(ip, mp):
    """
    Load an image-mask pair.
    
    Args:
        ip: Image path
        mp: Mask path
        
    Returns:
        Tuple of (image, mask) tensors
    """
    return load_image(ip), load_mask(mp)

def load_test_data():
    """
    Load test data from the Data/test directory.
    
    Returns:
        Tuple of (train_ds, val_ds) TensorFlow datasets
    """
    print("Loading test data...")
    
    # --- paths ---
    IMG_DIR = Path("Data/test/image")
    MSK_DIR = Path("Data/test/mask")
    
    if not IMG_DIR.exists():
        print(f"❌ Image directory not found: {IMG_DIR}")
        return None, None
    
    if not MSK_DIR.exists():
        print(f"❌ Mask directory not found: {MSK_DIR}")
        return None, None
    
    imgs = index_by_numeric_stem(IMG_DIR)
    msks = index_by_numeric_stem(MSK_DIR)
    
    keys = sorted(set(imgs.keys()) & set(msks.keys()))
    if not keys:
        raise RuntimeError("No matching numeric stems found.")
    
    img_paths = [str(imgs[k]) for k in keys]
    msk_paths = [str(msks[k]) for k in keys]
    
    print(f"✓ Found {len(keys)} image-mask pairs")
    print("Example pair:", img_paths[0], "<->", msk_paths[0])
    
    # --- config ---
    VAL_FRAC    = 0.10       # ~10% for validation
    MIN_VAL     = 2          # keep at least 2 samples for val
    BATCH       = 4          # batch size
    USE_PADDING = True       # use padding for batching
    
    # --- build single-example dataset from your paths ---
    N = len(img_paths)
    base = tf.data.Dataset.from_tensor_slices((img_paths, msk_paths))
    base = base.map(load_pair, num_parallel_calls=tf.data.AUTOTUNE)
    
    # deterministic split
    base = base.shuffle(N, seed=42, reshuffle_each_iteration=False).cache()
    v = max(MIN_VAL, int(VAL_FRAC * N))
    val_single   = base.take(v)
    train_single = base.skip(v)
    
    # --- (re)batch ---
    if USE_PADDING:
        # keeps pixels unchanged; just pads with zeros so shapes line up within a batch
        PAD_SHAPES = ([None, None, 3], [None, None, 1])
        PAD_VALUES = (0.0, 0.0)
        
        train_ds = train_single.padded_batch(
            batch_size=BATCH,
            padded_shapes=PAD_SHAPES,
            padding_values=PAD_VALUES
        ).prefetch(tf.data.AUTOTUNE)
        
        val_ds = val_single.padded_batch(
            batch_size=BATCH,
            padded_shapes=PAD_SHAPES,
            padding_values=PAD_VALUES
        ).prefetch(tf.data.AUTOTUNE)
    else:
        # no padding; preserves native sizes (but forces batch size = 1)
        train_ds = train_single.batch(1).prefetch(tf.data.AUTOTUNE)
        val_ds   = val_single.batch(1).prefetch(tf.data.AUTOTUNE)
    
    # --- sanity check ---
    for xb, yb in train_ds.take(1):
        print("train batch shape:", xb.shape, yb.shape)
        break
    for xb, yb in val_ds.take(1):
        print("val   batch shape:", xb.shape, yb.shape)
        break
    
    return train_ds, val_ds

def main():
    """Main function to load models and data."""
    
    # Load all models
    models = load_models()
    
    # Load test data
    train_ds, val_ds = load_test_data()
    
    # Store models in global variables for easy access
    globals().update(models)
    globals()['train_ds'] = train_ds
    globals()['val_ds'] = val_ds
    
    # Print model summary
    get_model_summary(models)
    
    # Print instructions for accessing models and data
    print("\n" + "=" * 60)
    print("Models are now available as:")
    print("- unet2blocksNonormalization")
    print("- unet2blocksWithnormalization") 
    print("- unet3blocksNonormalization")
    print("- unet3blocksWithnormalization")
    print("\nDatasets are available as:")
    print("- train_ds (training dataset)")
    print("- val_ds (validation dataset)")
    print("\nYou can also access them via the 'models' dictionary.")
    print("Example usage:")
    print("  prediction = unet2blocksNonormalization.predict(train_ds)")
    print("  print(models['unet2blocksNonormalization'].summary())")
    print("  for images, masks in train_ds.take(1): ...")
    
    return models, train_ds, val_ds

if __name__ == "__main__":
    # Load the models and data when script is run directly
    loaded_models, train_dataset, val_dataset = main()