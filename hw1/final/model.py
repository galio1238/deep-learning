import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
import os
from datetime import datetime
from docx import Document
from docx.shared import Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH

def get_data(data_path):
    """Load the dataset with encoding handling"""
    try:
        df = pd.read_csv(data_path)
    except UnicodeDecodeError:
        try:
            df = pd.read_csv(data_path, encoding='latin-1')
        except UnicodeDecodeError:
            df = pd.read_csv(data_path, encoding='cp1252')
    return df


def preprocess_data(df):
    """Preprocess data for neural network"""
    print(f"Original dataset shape: {df.shape}")
    
    # Separate features and target
    X = df.drop('TARGET_deathRate', axis=1)
    y = df['TARGET_deathRate']
    
    # FEATURE ENGINEERING: Create new meaningful ratios
    print("🔧 Creating engineered features...")
    
    # Death-to-incidence ratio: avgDeathsPerYear / avgAnnCount
    # Higher ratio = more deadly cancer cases
    X['death_to_incidence_ratio'] = X['avgDeathsPerYear'] / (X['avgAnnCount'] + 1e-8)  # Add small epsilon to avoid division by zero
    
    # Incidence per capita: avgAnnCount / popEst2015  
    # Cancer cases per person in population
    X['incidence_per_capita'] = X['avgAnnCount'] / (X['popEst2015'] + 1e-8)
    
    # Deaths per capita: avgDeathsPerYear / popEst2015
    # Cancer deaths per person in population  
    X['deaths_per_capita'] = X['avgDeathsPerYear'] / (X['popEst2015'] + 1e-8)
    
    print(f"   ✅ Added 3 engineered features:")
    print(f"      - death_to_incidence_ratio: {X['death_to_incidence_ratio'].describe().loc[['mean', 'min', 'max']].to_dict()}")
    print(f"      - incidence_per_capita: {X['incidence_per_capita'].describe().loc[['mean', 'min', 'max']].to_dict()}")
    print(f"      - deaths_per_capita: {X['deaths_per_capita'].describe().loc[['mean', 'min', 'max']].to_dict()}")
    
    # Drop columns with excessive missing values (>70% missing)
    # missing_percentages = (X.isnull().sum() / len(X)) * 100
    # high_missing_cols = missing_percentages[missing_percentages > 70].index
    # if len(high_missing_cols) > 0:
    #     print(f"Dropping {len(high_missing_cols)} columns with >70% missing values:")
    #     for col in high_missing_cols:
    #         print(f"   - {col}: {missing_percentages[col]:.1f}% missing")
    #     X = X.drop(columns=high_missing_cols)
    
    
    # Drop categorical columns to keep it simple
    categorical_cols = X.select_dtypes(include=['object']).columns
    if len(categorical_cols) > 0:
        for col in categorical_cols:
            unique_count = X[col].nunique()
            unique_ratio = unique_count / len(X)
            if unique_ratio > 0.95:
                print(f"Dropping column '{col}' with {unique_count} unique values ({unique_ratio:.2%} unique ratio)")
                X = X.drop(columns=[col])
                continue
            # Target encoding to avoid dimension explosion
            # Create a temporary dataframe with categorical column and target
            temp_df = pd.concat([X[col], y], axis=1)
            category_means = temp_df.groupby(col)[y.name].mean()
            X[col] = X[col].map(category_means).fillna(y.mean())
        X = X.astype('float32')
        # print(f"Dropping {len(categorical_cols)} categorical columns: {list(categorical_cols)}")
        # X = X.drop(columns=categorical_cols)
    
    # Handle missing values
    print("Handling missing values with median imputation...")
    if X.isnull().sum().sum() > 0:
        imputer = SimpleImputer(strategy='median')
        X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns, index=X.index)
    
    print(f"Final shape: {X.shape}")
    return X, y

def create_dnn_model(input_dim, hidden_layers, learning_rate=0.001):
    """Create a simple DNN model
    
    Args:
        input_dim: Number of input features
        hidden_layers: List of hidden layer sizes (e.g., [16] or [30, 8])
        learning_rate: Learning rate for SGD optimizer
    """
    model = keras.Sequential()
    
    # Add hidden layers
    for i, layer_size in enumerate(hidden_layers):
        if i == 0:
            # First layer needs input shape
            model.add(keras.layers.Dense(layer_size, activation='swish', input_shape=(input_dim,)))
        else:
            model.add(keras.layers.Dense(layer_size, activation='swish'))

    # Output layer for regression
    model.add(keras.layers.Dense(1))
    
    # Compile with SGD optimizer
    model.compile(
        optimizer=keras.optimizers.SGD(learning_rate=learning_rate),
        loss='mse'
    )
    
    return model

def create_linear_model(input_dim, learning_rate=0.001):
    """Create a linear regression model using Keras for fair comparison
    
    Args:
        input_dim: Number of input features
        learning_rate: Learning rate for SGD optimizer
    """
    model = keras.Sequential()
    
    # Single linear layer (no hidden layers, no activation)
    model.add(keras.layers.Dense(1, input_shape=(input_dim,)))
    
    # Compile with SGD optimizer (same as DNN for fair comparison)
    model.compile(
        optimizer=keras.optimizers.SGD(learning_rate=learning_rate),
        loss='mse'
    )
    
    return model

def train_model(model, X_train, y_train, X_val, y_val, epochs=50):
    """Train the model with early stopping"""
    early_stop = keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=10, restore_best_weights=True
    )
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=32,
        callbacks=[early_stop],
        verbose=0  # Less verbose output
    )
    
    return history

def test_all_architectures_with_learning_rates(X_train, y_train, X_val, y_val, X_test, y_test, screenshot_folder):
    """Test all architectures with all learning rates, including linear regression baseline"""
    print("\n" + "="*80)
    print("COMPREHENSIVE EXPERIMENT: ALL MODELS × ALL LEARNING RATES")
    print("="*80)
    
    # Define architectures and learning rates
    architectures = {
        'Linear-Regression': None,  # Special case for linear regression
        'DNN-16': [16],
        'DNN-30-8': [30, 8], 
        'DNN-30-16-8': [30, 16, 8],
        'DNN-30-16-8-4': [30, 16, 8, 4],
    }
    
    learning_rates = [0.1, 0.01, 0.001, 0.0001]
    
    # Store all results
    all_results = {}
    
    for arch_name, hidden_layers in architectures.items():
        print(f"\n{'='*60}")
        print(f"TESTING MODEL: {arch_name}")
        if hidden_layers is None:
            print(f"Model Type: Linear Regression (No hidden layers)")
        else:
            print(f"Hidden Layers: {hidden_layers}")
        print(f"{'='*60}")
        
        print(f"{'Learning Rate':<15} {'Train':<10} {'Val':<10} {'Test R²':<10} {'Status':<10}")
        print("-" * 60)
        
        arch_results = {}
        
        for lr in learning_rates:
            try:
                # Create model based on type
                input_dim = X_train.shape[1]
                
                if arch_name == 'Linear-Regression':
                    model = create_linear_model(input_dim, learning_rate=lr)
                    model_type = "Linear"
                else:
                    model = create_dnn_model(input_dim, hidden_layers, learning_rate=lr)
                    model_type = "DNN"
                
                history = train_model(model, X_train, y_train, X_val, y_val)
                
                # Calculate test R² using r2_score
                test_pred = model.predict(X_test, verbose=0)
                test_r2 = r2_score(y_test, test_pred)
                
                # Store results
                arch_results[lr] = {
                    'test_r2': test_r2,
                    'status': 'Success',
                    'history': history,
                    'model_type': model_type
                }
                
                # Plot training curve for this specific combination
                plot_individual_training_curve(history, arch_name, lr, screenshot_folder)
                
                print(f"{lr:<15} {'N/A':<10} {'N/A':<10} {test_r2:<10.4f} {'Success':<10}")

            except Exception as e:
                arch_results[lr] = {
                    'test_r2': float('-inf'),
                    'status': 'Failed',
                    'history': None,
                    'model_type': model_type if 'model_type' in locals() else 'Unknown'
                }
                print(f"{lr:<15} {'N/A':<10} {'N/A':<10} {'N/A':<10} {'Failed':<10}")
        
        # Find best learning rate for this architecture
        successful_results = {lr: result for lr, result in arch_results.items() 
                            if result['status'] == 'Success'}
        
        if successful_results:
            best_lr_for_arch = max(successful_results.keys(), 
                                 key=lambda x: successful_results[x]['test_r2'])
            best_r2_for_arch = successful_results[best_lr_for_arch]['test_r2']
            
            emoji = "📊" if arch_name == 'Linear-Regression' else "🏆"
            print(f"\n{emoji} Best for {arch_name}: LR={best_lr_for_arch}, Test R²={best_r2_for_arch:.4f}")
        else:
            print(f"\n❌ All learning rates failed for {arch_name}")
        
        all_results[arch_name] = arch_results
    
    return all_results


def test_module():
    """Load both DNN and linear regression models and test dataset to predict and print R2"""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Load test data
    data_path = os.path.join(current_dir, "cancer_reg-1.csv")
    df = get_data(data_path)
    X, y = preprocess_data(df)
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Load DNN model
    dnn_model_path = os.path.join(current_dir, "best_dnn_model.keras")
    dnn_model = tf.keras.models.load_model(dnn_model_path)
    dnn_predictions = dnn_model.predict(X_scaled, verbose=0).flatten()
    dnn_r2 = r2_score(y, dnn_predictions)
    print(f"DNN R2: {dnn_r2:.4f}")
    
    # Load Linear model
    linear_model_path = os.path.join(current_dir, "best_linear_model.keras")
    linear_model = tf.keras.models.load_model(linear_model_path)
    linear_predictions = linear_model.predict(X_scaled, verbose=0).flatten()
    linear_r2 = r2_score(y, linear_predictions)
    print(f"Linear R2: {linear_r2:.4f}")


if __name__ == "__main__":
    test_module()
    # # Set random seeds for reproducibility
    # np.random.seed(34)
    # tf.random.set_seed(12)

    # current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # # Load test data
    # data_path = os.path.join(current_dir, "cancer_reg-1.csv")
    
    # print("Loading and preprocessing data...")
    # df = get_data(data_path)
    # X, y = preprocess_data(df)
    
    # # Split data
    # X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, random_state=34)
    # X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.176, random_state=28)
    
    # # Scale features (CRITICAL for neural networks!)
    # scaler = StandardScaler()
    # X_train_scaled = scaler.fit_transform(X_train)
    # X_val_scaled = scaler.transform(X_val)
    # X_test_scaled = scaler.transform(X_test)
    
    # # Define architectures for reference
    # architectures = {
    #     'Linear-Regression': None,  # Baseline linear model
    #     'DNN-16': [16],
    #     'DNN-30-8': [30, 8], 
    #     'DNN-30-16-8': [30, 16, 8],
    #     'DNN-30-16-8-4': [30, 16, 8, 4],
    # }
    
    # # COMPREHENSIVE EXPERIMENT: Test all combinations
    # all_results = test_all_architectures_with_learning_rates(
    #     X_train_scaled, y_train, X_val_scaled, y_val, X_test_scaled, y_test, screenshot_folder
    # )
    