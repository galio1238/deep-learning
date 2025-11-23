import os
import numpy as np
from tensorflow import keras
from sklearn.metrics import accuracy_score, classification_report

def load_test_data():
    """
    Load and preprocess the MNIST test dataset
    """
    print("Loading MNIST test dataset...")
    (_, _), (x_test, y_test) = keras.datasets.mnist.load_data()
    
    # Normalize pixel values to [0, 1]
    x_test = x_test.astype('float32') / 255.0
    
    # Add channel dimension for CNN models
    x_test = np.expand_dims(x_test, axis=-1)
    
    print(f"Test dataset shape: {x_test.shape}")
    print(f"Test labels shape: {y_test.shape}")
    print(f"Number of test samples: {len(x_test)}")
    
    return x_test, y_test

def evaluate_model(model_path, model_name, x_test, y_test):
    """
    Load a model and evaluate it on the test dataset
    """
    print(f"\n{'='*60}")
    print(f"Evaluating {model_name}")
    print(f"Model file: {model_path}")
    print(f"{'='*60}")
    
    try:
        # Load the model
        model = keras.models.load_model(model_path)
        print("Model loaded successfully!")
        
        # Make predictions
        print("Making predictions...")
        predictions = model.predict(x_test, verbose=0)
        
        # Convert predictions to class labels
        if len(predictions.shape) > 1 and predictions.shape[1] > 1:
            # Multi-class output (logits or probabilities)
            y_pred = np.argmax(predictions, axis=1)
        else:
            # Single output
            y_pred = predictions.flatten()
        
        # Calculate accuracy
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"\nResults for {model_name}:")
        print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        return accuracy
        
    except Exception as e:
        print(f"Error loading or evaluating {model_name}: {str(e)}")
        return None

def main():
    """
    Main function to test all best models
    """
    print("MNIST Model Testing Script")
    print("="*60)
    
    # Load test data
    x_test, y_test = load_test_data()
    
    # Define the best models to test
    models_to_test = [
        ("best_models/BEST_CNN_overall.h5", "Best CNN Model"),
        ("best_models/BEST_DNN_overall.h5", "Best DNN Model"), 
        ("best_models/BEST_ResNet_overall.h5", "Best ResNet Model")
    ]
    
    # Store results
    results = {}
    
    # Test each model
    for model_path, model_name in models_to_test:
        if os.path.exists(model_path):
            accuracy = evaluate_model(model_path, model_name, x_test, y_test)
            if accuracy is not None:
                results[model_name] = accuracy
        else:
            print(f"\nWarning: Model file {model_path} not found!")
    
    # Print summary of results
    print(f"\n{'='*60}")
    print("SUMMARY OF RESULTS")
    print(f"{'='*60}")
    
    if results:
        print(f"{'Model Name':<25} {'Accuracy':<10} {'Percentage':<12}")
        print("-" * 50)
        
        # Sort by accuracy (descending)
        sorted_results = sorted(results.items(), key=lambda x: x[1], reverse=True)
        
        for model_name, accuracy in sorted_results:
            print(f"{model_name:<25} {accuracy:<10.4f} {accuracy*100:<12.2f}%")
        
        print(f"\nBest performing model: {sorted_results[0][0]} with {sorted_results[0][1]*100:.2f}% accuracy")
    else:
        print("No models were successfully evaluated.")

if __name__ == "__main__":
    main()