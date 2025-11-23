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


def create_timestamped_folder():
    """Create a timestamped folder for storing model training screenshots"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder_name = f"model_training_screenshots_{timestamp}"
    
    # Create the folder if it doesn't exist
    if not os.path.exists(folder_name):
        os.makedirs(folder_name)
        print(f"📁 Created folder: {folder_name}")
    
    return folder_name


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


def plot_best_training_curves(all_results, screenshot_folder):
    """Plot MSE training curves for the best performing models"""
    # Find best overall combination (highest test R²)
    best_combo = None
    best_test_r2 = float('-inf')
    best_linear_combo = None
    best_linear_r2 = float('-inf')
    
    for arch_name, arch_results in all_results.items():
        for lr, results in arch_results.items():
            if results['status'] == 'Success' and results['test_r2'] > best_test_r2:
                best_test_r2 = results['test_r2']
                best_combo = {
                    'architecture': arch_name,
                    'learning_rate': lr,
                    'results': results
                }
            
            # Track best linear regression model separately
            if arch_name == 'Linear-Regression' and results['status'] == 'Success' and results['test_r2'] > best_linear_r2:
                best_linear_r2 = results['test_r2']
                best_linear_combo = {
                    'architecture': arch_name,
                    'learning_rate': lr,
                    'results': results
                }
    
    if best_combo and best_combo['results']['history']:
        history = best_combo['results']['history']
        
        plt.figure(figsize=(8, 6))
        
        # Plot MSE
        plt.plot(history.history['loss'], label='Training MSE', color='blue', linewidth=2)
        plt.plot(history.history['val_loss'], label='Validation MSE', color='red', linewidth=2)
        plt.title(f'MSE Over Epochs\n{best_combo["architecture"]} (LR={best_combo["learning_rate"]})')
        plt.xlabel('Epoch')
        plt.ylabel('Mean Squared Error')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        best_curves_path = os.path.join(screenshot_folder, 'best_model_training_curves.png')
        plt.savefig(best_curves_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"\n📈 Training curves saved as '{best_curves_path}' for best model:")
        print(f"   Architecture: {best_combo['architecture']}")
        print(f"   Learning Rate: {best_combo['learning_rate']}")
        print(f"   Final Test R²: {best_combo['results']['test_r2']:.4f}")
        print(f"   Training stopped at epoch: {len(history.history['loss'])}")
    else:
        print("❌ No successful training history found to plot")


def plot_architecture_comparison_curves(all_results, screenshot_folder):
    """Plot MSE curves for best learning rate of each architecture"""
    plt.figure(figsize=(15, 10))
    
    subplot_idx = 1
    architectures_plotted = 0
    
    for arch_name, arch_results in all_results.items():
        # Find best learning rate for this architecture
        successful_results = {lr: result for lr, result in arch_results.items() 
                            if result['status'] == 'Success'}
        
        if successful_results:
            best_lr = max(successful_results.keys(), 
                         key=lambda x: successful_results[x]['test_r2'])
            best_result = successful_results[best_lr]
            
            if best_result['history']:
                plt.subplot(2, 2, subplot_idx)
                history = best_result['history']
                
                plt.plot(history.history['loss'], label='Training MSE', color='blue', linewidth=2)
                plt.plot(history.history['val_loss'], label='Validation MSE', color='red', linewidth=2)
                plt.title(f'{arch_name} (LR={best_lr})\nTest R²={best_result["test_r2"]:.4f}')
                plt.xlabel('Epoch')
                plt.ylabel('MSE')
                plt.legend()
                plt.grid(True, alpha=0.3)
                
                subplot_idx += 1
                architectures_plotted += 1
                
                if architectures_plotted >= 4:  # Limit to 4 subplots
                    break
    
    plt.tight_layout()
    comparison_path = os.path.join(screenshot_folder, 'architecture_comparison_curves.png')
    plt.savefig(comparison_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n📊 Training curves comparison saved as '{comparison_path}' for {architectures_plotted} architectures")


def plot_individual_training_curve(history, arch_name, learning_rate, screenshot_folder):
    """Plot MSE training curve for a single architecture/learning rate combination"""
    plt.figure(figsize=(10, 6))
    
    # Plot training and validation MSE
    plt.plot(history.history['loss'], label='Training MSE', color='blue', linewidth=2)
    plt.plot(history.history['val_loss'], label='Validation MSE', color='red', linewidth=2)
    
    # Customize the plot
    plt.title(f'Model Loss: {arch_name} (LR={learning_rate})\n')
    plt.xlabel('Epoch')
    plt.ylabel('Mean Squared Error')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Add some styling
    plt.tight_layout()
    
    # Save the plot in the timestamped folder
    filename = f'training_curve_{arch_name}_LR{learning_rate}.png'
    filepath = os.path.join(screenshot_folder, filename)
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()  # Close the figure to free memory
    
    print(f"📈 Training curve saved as {filepath} for {arch_name} with LR={learning_rate}")


def create_word_report(all_results, data_info, screenshot_folder):
    """Create a comprehensive Word document with all results and plots"""
    doc = Document()
    
    # Title
    title = doc.add_heading('Deep Neural Network (DNN) Comprehensive Experiments Report', 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    
    # Executive Summary
    doc.add_heading('Executive Summary', level=1)
    doc.add_paragraph(
        'This report presents a comprehensive analysis of Deep Neural Network (DNN) performance '
        'across different architectures and learning rates. The experiment tested 4 different '
        'architectures with 4 different SGD learning rates, totaling 16 combinations.'
    )
    
    # Data Information
    doc.add_heading('Dataset Information', level=1)
    doc.add_paragraph(f"Original dataset shape: {data_info['original_shape']}")
    doc.add_paragraph(f"Final dataset shape: {data_info['final_shape']}")
    doc.add_paragraph(f"Training samples: {data_info['train_size']}")
    doc.add_paragraph(f"Validation samples: {data_info['val_size']}")
    doc.add_paragraph(f"Test samples: {data_info['test_size']}")
    
    # Architectures tested
    doc.add_heading('Architectures Tested', level=1)
    architectures = {
        'DNN-16': [16],
        'DNN-30-8': [30, 8], 
        'DNN-30-16-8': [30, 16, 8],
        'DNN-30-16-8-4': [30, 16, 8, 4],
    }
    for arch_name, layers in architectures.items():
        doc.add_paragraph(f"{arch_name}: {layers}", style='List Bullet')
    
    doc.add_paragraph("Learning rates tested: 0.1, 0.01, 0.001, 0.0001", style='List Bullet')
    
    # Results Summary Table
    doc.add_heading('Results Summary', level=1)
    
    # Create table
    table = doc.add_table(rows=1, cols=5)
    table.style = 'Table Grid'
    hdr_cells = table.rows[0].cells
    hdr_cells[0].text = 'Model'
    hdr_cells[1].text = 'LR: 0.1 (𝑹𝟐 )'
    hdr_cells[2].text = 'LR: 0.01 (𝑹𝟐 )'
    hdr_cells[3].text = 'LR: 0.001 (𝑹𝟐 )'
    hdr_cells[4].text = 'LR: 0.0001 (𝑹𝟐 )'
    
    # Add data to table
    for arch_name, arch_results in all_results.items():
        row_cells = table.add_row().cells
        row_cells[0].text = arch_name
        
        # Fill in R² values for each learning rate
        learning_rates = [0.1, 0.01, 0.001, 0.0001]
        for i, lr in enumerate(learning_rates):
            if lr in arch_results and arch_results[lr]['status'] == 'Success':
                row_cells[i + 1].text = f"{arch_results[lr]['test_r2']:.4f}"
            else:
                row_cells[i + 1].text = 'N/A'
    
    # Best Results Analysis
    doc.add_heading('Best Results Analysis', level=1)
    
    # Find best overall combination (highest R²)
    best_combo = None
    best_test_r2 = float('-inf')
    
    for arch_name, arch_results in all_results.items():
        for lr, results in arch_results.items():
            if results['status'] == 'Success' and results['test_r2'] > best_test_r2:
                best_test_r2 = results['test_r2']
                best_combo = {
                    'architecture': arch_name,
                    'learning_rate': lr,
                    'results': results
                }
    
    if best_combo:
        doc.add_paragraph(f"Best Overall Configuration:")
        doc.add_paragraph(f"Architecture: {best_combo['architecture']}", style='List Bullet')
        doc.add_paragraph(f"Learning Rate: {best_combo['learning_rate']}", style='List Bullet')
        doc.add_paragraph(f"Test R²: {best_combo['results']['test_r2']:.4f}", style='List Bullet')
    
    # Best for each architecture
    doc.add_heading('Best Learning Rate for Each Architecture', level=2)
    for arch_name, arch_results in all_results.items():
        successful_results = {lr: result for lr, result in arch_results.items() 
                            if result['status'] == 'Success'}
        
        if successful_results:
            best_lr = max(successful_results.keys(), 
                         key=lambda x: successful_results[x]['test_r2'])
            best_result = successful_results[best_lr]
            
            doc.add_paragraph(
                f"{arch_name}: LR={best_lr}, Test R²={best_result['test_r2']:.4f}",
                style='List Bullet'
            )
        else:
            doc.add_paragraph(f"{arch_name}: All learning rates failed", style='List Bullet')
    
    # Individual Training Curves Section
    doc.add_heading('Individual Training Curves', level=1)
    doc.add_paragraph(
        'The following plots show the training and validation MSE curves for each '
        'successful architecture/learning rate combination:'
    )
    
    # Add individual plots
    plot_count = 0
    for arch_name, arch_results in all_results.items():
        for lr, results in arch_results.items():
            if results['status'] == 'Success':
                plot_count += 1
                filename = f'training_curve_{arch_name}_LR{lr}.png'
                filepath = os.path.join(screenshot_folder, filename)
                if os.path.exists(filepath):
                    doc.add_heading(f'{arch_name} (Learning Rate: {lr})', level=2)
                    doc.add_paragraph(
                        f"Test R²: {results['test_r2']:.4f}"
                    )
                    doc.add_picture(filepath, width=Inches(6))
                    doc.add_paragraph()  # Add space
    
    # Summary Plots Section
    doc.add_heading('Summary Visualizations', level=1)
    
    # Best model curves
    best_curves_path = os.path.join(screenshot_folder, 'best_model_training_curves.png')
    if os.path.exists(best_curves_path):
        doc.add_heading('Best Model Training Curves', level=2)
        doc.add_paragraph('MSE curves for the best performing model:')
        doc.add_picture(best_curves_path, width=Inches(6))
        doc.add_paragraph()
    
    # Architecture comparison
    comparison_path = os.path.join(screenshot_folder, 'architecture_comparison_curves.png')
    if os.path.exists(comparison_path):
        doc.add_heading('Architecture Comparison', level=2)
        doc.add_paragraph('Comparison of MSE curves for the best learning rate of each architecture:')
        doc.add_picture(comparison_path, width=Inches(6))
        doc.add_paragraph()
    
    # Conclusions
    doc.add_heading('Conclusions', level=1)
    doc.add_paragraph(
        f'The experiment successfully tested {plot_count} architecture/learning rate combinations. '
        'The results show the impact of both architecture depth and learning rate on model performance. '
        'Feature scaling proved essential for neural network training, and early stopping helped prevent overfitting.'
    )
    
    if best_combo:
        doc.add_paragraph(
            f'The optimal configuration was {best_combo["architecture"]} with learning rate '
            f'{best_combo["learning_rate"]}, achieving a test R² of {best_combo["results"]["test_r2"]:.4f}.'
        )
    
    # Save the document in the screenshot folder
    doc_path = os.path.join(screenshot_folder, 'DNN_Comprehensive_Report.docx')
    doc.save(doc_path)
    print(f"📄 Comprehensive report saved as '{doc_path}'")


if __name__ == "__main__":
    # Set random seeds for reproducibility
    np.random.seed(34)
    tf.random.set_seed(12)
    
    print("="*80)
    print("COMPREHENSIVE MODEL COMPARISON EXPERIMENTS")
    print("="*80)
    print("This script tests:")
    print("- 1 Linear Regression baseline model")
    print("- 4 different DNN architectures")
    print("- 4 different SGD learning rates for each")
    print("- Total: 20 model combinations (5 models × 4 learning rates)")

    # Load and prepare data
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(current_dir, "..", "data", "cancer_reg-1.csv")
    
    print("\n📁 Loading and preprocessing data...")
    df = get_data(data_path)
    X, y = preprocess_data(df)
    
    # Split data
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, random_state=34)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.176, random_state=28)
    
    # Scale features (CRITICAL for neural networks!)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"✅ Data ready: {X_train.shape[0]} train, {X_val.shape[0]} val, {X_test.shape[0]} test")
    
    # Create timestamped folder for screenshots
    screenshot_folder = create_timestamped_folder()
    
    # Define architectures for reference
    architectures = {
        'Linear-Regression': None,  # Baseline linear model
        'DNN-16': [16],
        'DNN-30-8': [30, 8], 
        'DNN-30-16-8': [30, 16, 8],
        'DNN-30-16-8-4': [30, 16, 8, 4],
    }
    
    # COMPREHENSIVE EXPERIMENT: Test all combinations
    all_results = test_all_architectures_with_learning_rates(
        X_train_scaled, y_train, X_val_scaled, y_val, X_test_scaled, y_test, screenshot_folder
    )

    # Plot training curves for best models
    print("\n" + "="*80)
    print("TRAINING CURVES VISUALIZATION")
    print("="*80)
    
    plot_best_training_curves(all_results, screenshot_folder)
    plot_architecture_comparison_curves(all_results, screenshot_folder)

    # Create comprehensive Word report
    print("\n" + "="*80)
    print("GENERATING COMPREHENSIVE WORD REPORT")
    print("="*80)
    
    data_info = {
        'original_shape': df.shape,
        'final_shape': X.shape,
        'train_size': X_train.shape[0],
        'val_size': X_val.shape[0],
        'test_size': X_test.shape[0]
    }
    
    create_word_report(all_results, data_info, screenshot_folder)

    # Find and train the best model for future use
    print("\n" + "="*80)
    print("TRAINING BEST MODEL FOR FUTURE USE")
    print("="*80)
    
    # Find best overall combination and best linear combination
    best_combo = None
    best_test_r2 = float('-inf')
    best_linear_combo = None
    best_linear_r2 = float('-inf')
    
    for arch_name, arch_results in all_results.items():
        for lr, results in arch_results.items():
            if results['status'] == 'Success' and results['test_r2'] > best_test_r2:
                best_test_r2 = results['test_r2']
                best_combo = {
                    'architecture': arch_name,
                    'learning_rate': lr,
                    'hidden_layers': architectures[arch_name],
                    'test_r2': results['test_r2']
                }
            
            # Track best linear regression model separately
            if arch_name == 'Linear-Regression' and results['status'] == 'Success' and results['test_r2'] > best_linear_r2:
                best_linear_r2 = results['test_r2']
                best_linear_combo = {
                    'architecture': arch_name,
                    'learning_rate': lr,
                    'hidden_layers': [],
                    'test_r2': results['test_r2']
                }
    
    if best_combo:
        print(f"🏆 Best model configuration found:")
        print(f"   Architecture: {best_combo['architecture']}")
        print(f"   Hidden Layers: {best_combo['hidden_layers']}")
        print(f"   Learning Rate: {best_combo['learning_rate']}")
        print(f"   Test R²: {best_combo['test_r2']:.4f}")
        
        # Create and train the best model with more epochs
        print(f"\n🔥 Training best model with extended epochs...")
        input_dim = X_train_scaled.shape[1]
        best_model = create_dnn_model(
            input_dim, 
            best_combo['hidden_layers'], 
            learning_rate=best_combo['learning_rate']
        )
        
        # Train with more epochs for better convergence
        early_stop = keras.callbacks.EarlyStopping(
            monitor='val_loss', 
            patience=15,  # More patience for final training
            restore_best_weights=True,
            verbose=1
        )
        
        final_history = best_model.fit(
            X_train_scaled, y_train,
            validation_data=(X_val_scaled, y_val),
            epochs=100,  # More epochs for final training
            batch_size=32,
            callbacks=[early_stop],
            verbose=1
        )
        
        # Final evaluation
        final_test_pred = best_model.predict(X_test_scaled, verbose=0)
        final_test_r2 = r2_score(y_test, final_test_pred)
        final_test_mse = mean_squared_error(y_test, final_test_pred)
        
        print(f"\n✅ Final model performance:")
        print(f"   Final Test R²: {final_test_r2:.4f}")
        print(f"   Final Test MSE: {final_test_mse:.4f}")
        print(f"   Training stopped at epoch: {len(final_history.history['loss'])}")
        
        # Save the best model
        model_path = os.path.join(screenshot_folder, 'best_dnn_model.keras')
        best_model.save(model_path)
        print(f"💾 Best model saved as '{model_path}'")
        
        # Save model information
        model_info = {
            'architecture': best_combo['architecture'],
            'hidden_layers': best_combo['hidden_layers'],
            'learning_rate': best_combo['learning_rate'],
            'input_dim': input_dim,
            'final_test_r2': final_test_r2,
            'final_test_mse': final_test_mse,
            'training_epochs': len(final_history.history['loss']),
            'data_preprocessing': {
                'scaler_mean': scaler.mean_.tolist(),
                'scaler_scale': scaler.scale_.tolist(),
                'feature_names': X.columns.tolist()
            }
        }
        
        # Save model info as JSON
        import json
        info_path = os.path.join(screenshot_folder, 'best_model_info.json')
        with open(info_path, 'w') as f:
            json.dump(model_info, f, indent=2)
        print(f"📋 Model info saved as '{info_path}'")
        
        # Save the scaler for future use
        import joblib
        scaler_path = os.path.join(screenshot_folder, 'feature_scaler.pkl')
        joblib.dump(scaler, scaler_path)
        print(f"🔧 Feature scaler saved as '{scaler_path}'")
        
        # Plot final training curve
        plt.figure(figsize=(12, 5))
        
        plt.subplot(1, 2, 1)
        plt.plot(final_history.history['loss'], label='Training MSE', color='blue', linewidth=2)
        plt.plot(final_history.history['val_loss'], label='Validation MSE', color='red', linewidth=2)
        plt.title(f'Final Model Training Curve\n{best_combo["architecture"]} (LR={best_combo["learning_rate"]})')
        plt.xlabel('Epoch')
        plt.ylabel('Mean Squared Error')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot predictions vs actual
        plt.subplot(1, 2, 2)
        plt.scatter(y_test, final_test_pred, alpha=0.6, color='blue')
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', linewidth=2)
        plt.xlabel('Actual Values')
        plt.ylabel('Predicted Values')
        plt.title(f'Predictions vs Actual\nR² = {final_test_r2:.4f}')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        final_plot_path = os.path.join(screenshot_folder, 'final_best_model_analysis.png')
        plt.savefig(final_plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"📊 Final model analysis plot saved as '{final_plot_path}'")
        
        print(f"\n🎯 Model deployment files saved in '{screenshot_folder}':")
        print(f"   • best_dnn_model.keras - The trained model")
        print(f"   • best_model_info.json - Model configuration and performance")
        print(f"   • feature_scaler.pkl - Preprocessing scaler")
        print(f"   • final_best_model_analysis.png - Final analysis plots")
    
    # Save best linear regression model for future use
    if best_linear_combo:
        print(f"\n📈 Training and saving best Linear Regression model...")
        print(f"   Architecture: {best_linear_combo['architecture']}")
        print(f"   Learning Rate: {best_linear_combo['learning_rate']}")
        print(f"   Test R²: {best_linear_combo['test_r2']:.4f}")
        
        # Create and train the best linear model
        input_dim = X_train_scaled.shape[1]
        best_linear_model = create_linear_model(
            input_dim, 
            learning_rate=best_linear_combo['learning_rate']
        )
        
        # Train the linear model
        early_stop_linear = keras.callbacks.EarlyStopping(
            monitor='val_loss', 
            patience=15,
            restore_best_weights=True,
            verbose=0
        )
        
        linear_history = best_linear_model.fit(
            X_train_scaled, y_train,
            validation_data=(X_val_scaled, y_val),
            epochs=100,
            batch_size=32,
            callbacks=[early_stop_linear],
            verbose=0
        )
        
        # Evaluate linear model
        linear_test_pred = best_linear_model.predict(X_test_scaled, verbose=0)
        linear_test_r2 = r2_score(y_test, linear_test_pred)
        linear_test_mse = mean_squared_error(y_test, linear_test_pred)
        
        # Save the linear model
        linear_model_path = os.path.join(screenshot_folder, 'best_linear_model.keras')
        best_linear_model.save(linear_model_path)
        print(f"💾 Best Linear model saved as '{linear_model_path}'")
        
        # Save linear model information
        linear_model_info = {
            'architecture': best_linear_combo['architecture'],
            'model_type': 'Linear Regression',
            'learning_rate': best_linear_combo['learning_rate'],
            'input_dim': input_dim,
            'final_test_r2': linear_test_r2,
            'final_test_mse': linear_test_mse,
            'training_epochs': len(linear_history.history['loss']),
            'data_preprocessing': {
                'scaler_mean': scaler.mean_.tolist(),
                'scaler_scale': scaler.scale_.tolist(),
                'feature_names': X.columns.tolist()
            }
        }
        
        # Save linear model info as JSON
        linear_info_path = os.path.join(screenshot_folder, 'best_linear_model_info.json')
        with open(linear_info_path, 'w') as f:
            json.dump(linear_model_info, f, indent=2)
        print(f"📋 Linear model info saved as '{linear_info_path}'")
        
        print(f"\n📈 Linear Regression deployment files saved:")
        print(f"   • best_linear_model.keras - The trained linear model")
        print(f"   • best_linear_model_info.json - Linear model configuration and performance")
        print(f"   Final Linear Test R²: {linear_test_r2:.4f}")
        
    else:
        print("❌ No successful linear model found to save!")
        
    if not best_combo:
        print("❌ No successful model found to save!")

    print("\nFinal Results Summary:")
    for arch_name, arch_results in all_results.items():
        print(f"\nArchitecture: {arch_name}")
        for lr, result in arch_results.items():
            if result['status'] == 'Success':
                print(f"  LR={lr}: Test R²={result['test_r2']:.4f}, Status={result['status']}")
            else:
                print(f"  LR={lr}: Status={result['status']}")