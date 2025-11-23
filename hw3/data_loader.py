#!/usr/bin/env python3
"""
Data loading utilities for the U-Net segmentation project.

This script provides functions to load and preprocess images and masks
from the Data directory for model evaluation and inference.
"""

import tensorflow as tf
from pathlib import Path
import numpy as np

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

def create_dataset(data_type="test", val_fraction=0.1, batch_size=4, use_padding=True):
    """
    Create TensorFlow datasets from the Data directory.
    
    Args:
        data_type: Either "test" or "train" to specify which data to load
        val_fraction: Fraction of data to use for validation
        batch_size: Batch size for the datasets
        use_padding: Whether to use padding for batching
        
    Returns:
        Tuple of (train_ds, val_ds) TensorFlow datasets
    """
    print(f"Creating datasets from {data_type} data...")
    
    # --- paths ---
    base_dir = Path("Data")
    IMG_DIR = base_dir / data_type / "image"
    MSK_DIR = base_dir / data_type / "mask"
    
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
    print("Example pair:", Path(img_paths[0]).name, "<->", Path(msk_paths[0]).name)
    
    # --- config ---
    MIN_VAL = 2  # keep at least 2 samples for val
    
    # --- build single-example dataset from your paths ---
    N = len(img_paths)
    base = tf.data.Dataset.from_tensor_slices((img_paths, msk_paths))
    base = base.map(load_pair, num_parallel_calls=tf.data.AUTOTUNE)
    
    # deterministic split
    base = base.shuffle(N, seed=42, reshuffle_each_iteration=False).cache()
    v = max(MIN_VAL, int(val_fraction * N))
    val_single   = base.take(v)
    train_single = base.skip(v)
    
    # --- (re)batch ---
    if use_padding:
        # keeps pixels unchanged; just pads with zeros so shapes line up within a batch
        PAD_SHAPES = ([None, None, 3], [None, None, 1])
        PAD_VALUES = (0.0, 0.0)
        
        train_ds = train_single.padded_batch(
            batch_size=batch_size,
            padded_shapes=PAD_SHAPES,
            padding_values=PAD_VALUES
        ).prefetch(tf.data.AUTOTUNE)
        
        val_ds = val_single.padded_batch(
            batch_size=batch_size,
            padded_shapes=PAD_SHAPES,
            padding_values=PAD_VALUES
        ).prefetch(tf.data.AUTOTUNE)
    else:
        # no padding; preserves native sizes (but forces batch size = 1)
        train_ds = train_single.batch(1).prefetch(tf.data.AUTOTUNE)
        val_ds   = val_single.batch(1).prefetch(tf.data.AUTOTUNE)
    
    # --- sanity check ---
    for xb, yb in train_ds.take(1):
        print(f"{data_type} train batch shape:", xb.shape, yb.shape)
        break
    for xb, yb in val_ds.take(1):
        print(f"{data_type} val   batch shape:", xb.shape, yb.shape)
        break
    
    return train_ds, val_ds

def load_single_image(image_path, preprocess=True):
    """
    Load a single image for inference.
    
    Args:
        image_path: Path to the image file
        preprocess: Whether to preprocess the image (resize + normalize)
        
    Returns:
        Image tensor ready for model prediction
    """
    if preprocess:
        img = load_image(str(image_path))
        return tf.expand_dims(img, 0)  # Add batch dimension
    else:
        x = tf.io.read_file(str(image_path))
        x = tf.image.decode_image(x, channels=3, expand_animations=False)
        return x

if __name__ == "__main__":
    # Example usage
    print("Testing data loading...")
    
    # Load test datasets
    test_train_ds, test_val_ds = create_dataset("test", batch_size=2)
    
    print("\nTest data loaded successfully!")
    print("Available functions:")
    print("- create_dataset(data_type, val_fraction, batch_size, use_padding)")
    print("- load_single_image(image_path, preprocess)")
    print("- load_image(path), load_mask(path), load_pair(img_path, mask_path)")