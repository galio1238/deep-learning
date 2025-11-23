import numpy as np
from sklearn.linear_model import LinearRegression, SGDRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, mean_absolute_error
import pandas as pd


def get_data(data_path):
    # Load the dataset with encoding handling
    try:
        df = pd.read_csv(data_path)
    except UnicodeDecodeError:
        try:
            df = pd.read_csv(data_path, encoding='latin-1')
        except UnicodeDecodeError:
            df = pd.read_csv(data_path, encoding='cp1252')
    return df


def basic_preprocessing(df):
    """
    Basic preprocessing - drop categorical columns, handle missing values
    """
    print(f"Original dataset shape: {df.shape}")
    
    # Separate features and target
    X = df.drop('TARGET_deathRate', axis=1)
    y = df['TARGET_deathRate']
    
    # Drop categorical columns
    categorical_cols = X.select_dtypes(include=['object']).columns
    if len(categorical_cols) > 0:
        print(f"Dropping {len(categorical_cols)} categorical columns: {list(categorical_cols)}")
        X = X.drop(columns=categorical_cols)
    
    # Handle missing values with simple median imputation
    print("Handling missing values with median imputation...")
    if X.isnull().sum().sum() > 0:
        imputer = SimpleImputer(strategy='median')
        X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns, index=X.index)
    
    print(f"Final shape: {X.shape}")
    return X, y


def test_sgd_learning_rates(X_train, X_test, y_train, y_test):
    """
    Test SGD with different learning rates (no scaling)
    """
    print("\n" + "="*60)
    print("SGD LEARNING RATE COMPARISON (NO SCALING)")
    print("="*60)
    
    # Different learning rates to test
    learning_rates = [0.1, 0.01, 0.001, 0.0001]
    
    results = {}
    
    print(f"\n{'Learning Rate':<15} {'Train R²':<10} {'Test R²':<10} {'Iterations':<12}")
    print("-" * 50)
    
    for lr in learning_rates:
        # Create SGD model with specific learning rate
        model = SGDRegressor(
            learning_rate='constant',
            eta0=lr,
            random_state=42,
            max_iter=2000,
            tol=1e-6
        )
        
        # Train the model (no scaling)
        model.fit(X_train, y_train)
        
        # Calculate R² scores
        train_r2 = model.score(X_train, y_train)
        test_r2 = model.score(X_test, y_test)
        
        results[lr] = {
            'train_r2': train_r2,
            'test_r2': test_r2,
            'n_iter': model.n_iter_
        }
        
        print(f"{lr:<15} {train_r2:<10.4f} {test_r2:<10.4f} {model.n_iter_:<12}")
    
    return results


def compare_lr_vs_sgd(X_train, X_test, y_train, y_test):
    """
    Compare Linear Regression vs SGD with different learning rates (both without scaling)
    """
    print("\n" + "="*60)
    print("LINEAR REGRESSION vs SGD COMPARISON (NO SCALING)")
    print("="*60)
    
    # 1. Standard Linear Regression (no scaling)
    print("\nTraining Standard Linear Regression (no scaling)...")
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    lr_train_r2 = lr_model.score(X_train, y_train)
    lr_test_r2 = lr_model.score(X_test, y_test)
    
    print(f"Linear Regression - Train R²: {lr_train_r2:.4f}, Test R²: {lr_test_r2:.4f}")
    
    # 2. SGD with different learning rates (no scaling)
    sgd_results = test_sgd_learning_rates(X_train, X_test, y_train, y_test)
    
    # 3. Find best SGD learning rate
    best_lr = max(sgd_results.keys(), key=lambda x: sgd_results[x]['test_r2'])
    best_test_r2 = sgd_results[best_lr]['test_r2']
    
    print(f"\n🏆 Best SGD Learning Rate: {best_lr}")
    print(f"   Test R²: {best_test_r2:.4f}")
    
    print(f"\n📊 Comparison:")
    print(f"   Linear Regression Test R²: {lr_test_r2:.4f}")
    print(f"   Best SGD Test R²: {best_test_r2:.4f}")
    
    if best_test_r2 > lr_test_r2:
        print(f"   ✅ SGD performs better by {best_test_r2 - lr_test_r2:.4f}")
    else:
        print(f"   ⚠️ Linear Regression performs better by {lr_test_r2 - best_test_r2:.4f}")
    
    return sgd_results
def simple_train_test_split(X, y, test_size=0.2, random_state=42):
    """
    Simple train-test split (no validation set)
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    print(f"\nData split:")
    print(f"Training set: {X_train.shape[0]} samples ({(1-test_size)*100:.0f}%)")
    print(f"Test set: {X_test.shape[0]} samples ({test_size*100:.0f}%)")
    
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    # Load and prepare data
    import os
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(current_dir, "..", "data", "cancer_reg-1.csv")
    
    print("="*60)
    print("SGD LEARNING RATE ANALYSIS")
    print("="*60)
    
    # Load data
    print("Loading data...")
    df = get_data(data_path)
    print(f"Loaded dataset with shape: {df.shape}")
    
    # Basic preprocessing
    print("\nPreprocessing data...")
    X, y = basic_preprocessing(df)
    
    # Split data
    print("\nSplitting data...")
    X_train, X_test, y_train, y_test = simple_train_test_split(X, y)
    
    # Compare Linear Regression vs SGD with different learning rates
    sgd_results = compare_lr_vs_sgd(X_train, X_test, y_train, y_test)
    
    print("\n" + "="*60)
    print("DETAILED RESULTS")
    print("="*60)
    
    # Display results in requested format
    for lr in [0.1, 0.01, 0.001, 0.0001]:
        if lr in sgd_results:
            test_r2 = sgd_results[lr]['test_r2']
            print(f"LR: {lr:<6} (R²: {test_r2:.4f})")
    
    print("\n" + "="*60)
    print("ANALYSIS COMPLETE")
    print("="*60)