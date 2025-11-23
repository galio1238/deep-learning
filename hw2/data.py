from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt

def load_data():
    """
    Load and analyze the MNIST dataset
    Returns the dataset splits and analysis results
    """
    # Load MNIST dataset
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    
    return (x_train, y_train), (x_test, y_test)

def analyze_dataset():
    """
    Comprehensive analysis of the MNIST dataset to answer all required questions
    """
    print("=" * 60)
    print("MNIST Dataset Analysis")
    print("=" * 60)
    
    # Load the dataset
    (x_train, y_train), (x_test, y_test) = load_data()
    
    # Combine train and test for overall statistics
    x_all = np.concatenate([x_train, x_test], axis=0)
    y_all = np.concatenate([y_train, y_test], axis=0)
    
    # Question 1: How many data samples are included in the dataset?
    total_samples = len(x_all)
    train_samples = len(x_train)
    test_samples = len(x_test)
    
    print(f"1) Dataset Size:")
    print(f"   - Total samples: {total_samples:,}")
    print(f"   - Training samples: {train_samples:,}")
    print(f"   - Test samples: {test_samples:,}")
    print()
    
    # Question 2: Which problem will this dataset try to address?
    print(f"2) Problem Type:")
    print(f"   - Classification problem: Handwritten digit recognition")
    print(f"   - Task: Classify images of handwritten digits (0-9)")
    print(f"   - Number of classes: {len(np.unique(y_all))}")
    print()
    
    # Question 3: What is the minimum value and the maximum value in the dataset?
    min_value = np.min(x_all)
    max_value = np.max(x_all)
    mean_value = np.mean(x_all)
    std_value = np.std(x_all)
    
    print(f"3) Value Range:")
    print(f"   - Minimum value: {min_value}")
    print(f"   - Maximum value: {max_value}")
    print(f"   - Mean value: {mean_value:.2f}")
    print(f"   - Standard deviation: {std_value:.2f}")
    print()
    
    # Question 4: What is the dimension of each data sample?
    sample_shape = x_all[0].shape
    print(f"4) Data Sample Dimensions:")
    print(f"   - Each sample shape: {sample_shape}")
    print(f"   - Height: {sample_shape[0]} pixels")
    print(f"   - Width: {sample_shape[1]} pixels")
    print(f"   - Channels: Grayscale (1 channel)")
    print(f"   - Total features per sample: {np.prod(sample_shape)}")
    print()
    
    # Question 5: Does the dataset have any missing information?
    missing_pixels = np.isnan(x_all).sum()
    missing_labels = np.isnan(y_all).sum()
    
    print(f"5) Missing Information:")
    print(f"   - Missing pixels in images: {missing_pixels}")
    print(f"   - Missing labels: {missing_labels}")
    print(f"   - Dataset completeness: {'Complete (no missing data)' if missing_pixels == 0 and missing_labels == 0 else 'Has missing data'}")
    print()
    
    # Question 6: What is the label of this dataset?
    unique_labels = np.unique(y_all)
    label_counts = np.bincount(y_all)
    
    print(f"6) Dataset Labels:")
    print(f"   - Label type: Integer digits (0-9)")
    print(f"   - Unique labels: {unique_labels}")
    print(f"   - Label distribution:")
    for label, count in enumerate(label_counts):
        percentage = (count / len(y_all)) * 100
        print(f"     Digit {label}: {count:,} samples ({percentage:.1f}%)")
    print()
    
    # Question 7: How many percent of data will you use for training, validation and testing?
    # Standard split: Use original train/test, then split train into train/validation
    validation_split = 0.2  # 20% of training data for validation
    
    train_size = len(x_train) * (1 - validation_split)
    val_size = len(x_train) * validation_split
    test_size = len(x_test)
    total_size = len(x_all)
    
    train_percent = (train_size / total_size) * 100
    val_percent = (val_size / total_size) * 100
    test_percent = (test_size / total_size) * 100
    
    print(f"7) Data Split Percentages:")
    print(f"   - Training: {train_percent:.1f}% ({int(train_size):,} samples)")
    print(f"   - Validation: {val_percent:.1f}% ({int(val_size):,} samples)")
    print(f"   - Testing: {test_percent:.1f}% ({int(test_size):,} samples)")
    print()
    
    # Question 8: What kind of data pre-processing will you use?
    print(f"8) Recommended Data Preprocessing:")
    print(f"   - Normalization: Scale pixel values from [0, 255] to [0, 1]")
    print(f"   - Reshaping: Flatten 28x28 images to 784-dimensional vectors (for fully connected networks)")
    print(f"   - Or keep 2D shape (28, 28, 1) for CNNs")
    print(f"   - One-hot encoding: Convert integer labels to categorical format")
    print(f"   - Data augmentation (optional): Rotation, shifting, zooming for better generalization")
    print()
    
    return {
        'total_samples': total_samples,
        'train_samples': train_samples,
        'test_samples': test_samples,
        'sample_shape': sample_shape,
        'min_value': min_value,
        'max_value': max_value,
        'unique_labels': unique_labels,
        'train_percent': train_percent,
        'val_percent': val_percent,
        'test_percent': test_percent
    }

def create_train_val_split(x_train, y_train, validation_split=0.2):
    """
    Split training data into training and validation sets
    """
    split_idx = int(len(x_train) * (1 - validation_split))
    
    x_train_split = x_train[:split_idx]
    y_train_split = y_train[:split_idx]
    x_val = x_train[split_idx:]
    y_val = y_train[split_idx:]
    
    return (x_train_split, y_train_split), (x_val, y_val)

def preprocess_data(x_train, y_train, x_val, y_val, x_test, y_test, normalize=True, flatten=False):
    """
    Apply preprocessing to the dataset
    """
    if normalize:
        x_train = x_train.astype('float32') / 255.0
        x_val = x_val.astype('float32') / 255.0
        x_test = x_test.astype('float32') / 255.0
    
    if flatten:
        x_train = x_train.reshape(x_train.shape[0], -1)
        x_val = x_val.reshape(x_val.shape[0], -1)
        x_test = x_test.reshape(x_test.shape[0], -1)
    
    # Convert labels to categorical
    y_train_cat = keras.utils.to_categorical(y_train, 10)
    y_val_cat = keras.utils.to_categorical(y_val, 10)
    y_test_cat = keras.utils.to_categorical(y_test, 10)
    
    return (x_train, y_train_cat), (x_val, y_val_cat), (x_test, y_test_cat)

def visualize_samples(x_data, y_data, num_samples=10):
    """
    Visualize sample images from the dataset
    """
    plt.figure(figsize=(15, 6))
    for i in range(num_samples):
        plt.subplot(2, 5, i + 1)
        plt.imshow(x_data[i], cmap='gray')
        plt.title(f'Label: {y_data[i]}')
        plt.axis('off')
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # Run the analysis
    analysis_results = analyze_dataset()
    
    # Load data for visualization
    (x_train, y_train), (x_test, y_test) = load_data()
    
    print("Showing sample images...")
    visualize_samples(x_train, y_train)