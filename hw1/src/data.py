import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import warnings
warnings.filterwarnings('ignore')

def analyze_dataset(data_path):
    """
    Comprehensive analysis of the cancer regression dataset
    """
    print("=" * 80)
    print("CANCER REGRESSION DATASET ANALYSIS")
    print("=" * 80)
    
    # Load the dataset with encoding handling
    try:
        df = pd.read_csv(data_path)
    except UnicodeDecodeError:
        try:
            df = pd.read_csv(data_path, encoding='latin-1')
        except UnicodeDecodeError:
            df = pd.read_csv(data_path, encoding='cp1252')
    
    # Question 1: How many data samples are included in the dataset?
    print("\n1) Number of data samples in the dataset:")
    print(f"   Total samples: {len(df)}")
    print(f"   Shape: {df.shape} (rows x columns)")
    
    # Question 2: Which problem will this dataset try to address?
    print("\n2) Problem this dataset addresses:")
    print("   This is a REGRESSION problem for predicting cancer death rates.")
    print("   Target variable: 'TARGET_deathRate' - represents death rate due to cancer")
    print("   This appears to be a healthcare analytics problem for predicting")
    print("   cancer mortality rates based on demographic and socioeconomic factors.")
    
    # Question 3: What is the minimum and maximum value in the dataset?
    print("\n3) Minimum and maximum values in the dataset:")
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    print(f"   Overall minimum value: {df[numeric_cols].min().min():.4f}")
    print(f"   Overall maximum value: {df[numeric_cols].max().max():.4f}")
    print("\n   Target variable (TARGET_deathRate) range:")
    print(f"   Minimum death rate: {df['TARGET_deathRate'].min():.2f}")
    print(f"   Maximum death rate: {df['TARGET_deathRate'].max():.2f}")
    
    # Question 4: How many features in each data sample?
    print("\n4) Number of features in each data sample:")
    total_features = len(df.columns) - 1  # Excluding target variable
    print(f"   Total columns: {len(df.columns)}")
    print(f"   Features (excluding target): {total_features}")
    print(f"   Target variable: 1 (TARGET_deathRate)")
    
    print(f"\n   Feature breakdown:")
    categorical_features = df.select_dtypes(include=['object']).columns
    numerical_features = df.select_dtypes(include=[np.number]).columns
    numerical_features = [col for col in numerical_features if col != 'TARGET_deathRate']
    
    print(f"   - Numerical features: {len(numerical_features)}")
    print(f"   - Categorical features: {len(categorical_features)}")
    
    # Question 5: Does the dataset have any missing information?
    print("\n5) Missing information analysis:")
    missing_info = df.isnull().sum()
    total_missing = missing_info.sum()
    
    if total_missing > 0:
        print(f"   Yes, dataset has missing values!")
        print(f"   Total missing values: {total_missing}")
        print(f"   Percentage of missing data: {(total_missing / (len(df) * len(df.columns))) * 100:.2f}%")
        print("\n   Missing values by column:")
        for col, missing_count in missing_info[missing_info > 0].items():
            percentage = (missing_count / len(df)) * 100
            print(f"   - {col}: {missing_count} ({percentage:.2f}%)")
    else:
        print("   No missing values found in the dataset!")
    
    # Question 6: What is the label of this dataset?
    print("\n6) Label (target variable) of this dataset:")
    print("   Label: 'TARGET_deathRate'")
    print("   Description: Death rate due to cancer per 100,000 population")
    print("   Type: Continuous numerical variable (regression target)")
    print(f"   Statistics:")
    print(f"   - Mean: {df['TARGET_deathRate'].mean():.2f}")
    print(f"   - Median: {df['TARGET_deathRate'].median():.2f}")
    print(f"   - Standard deviation: {df['TARGET_deathRate'].std():.2f}")
    
    # Question 7: Data split percentages
    print("\n7) Data split for training, validation, and testing:")
    print("   Recommended split:")
    print("   - Training: 70% (for model learning)")
    print("   - Validation: 15% (for hyperparameter tuning)")
    print("   - Testing: 15% (for final evaluation)")
    print(f"\n   With {len(df)} samples:")
    print(f"   - Training: {int(len(df) * 0.7)} samples")
    print(f"   - Validation: {int(len(df) * 0.15)} samples")
    print(f"   - Testing: {int(len(df) * 0.15)} samples")
    
    # Question 8: Data preprocessing recommendations
    print("\n8) Recommended data preprocessing steps:")
    print("   a) Handle missing values:")
    if total_missing > 0:
        print("      - Impute missing numerical values with median/mean")
        print("      - Impute missing categorical values with mode")
    else:
        print("      - No missing values to handle")
    
    print("   b) Feature scaling:")
    print("      - Standardization (StandardScaler) for numerical features")
    print("      - Features have different scales (income vs percentages)")
    
    print("   c) Categorical encoding:")
    if len(categorical_features) > 0:
        print("      - One-hot encoding for categorical variables")
        print(f"      - Categorical columns: {list(categorical_features)}")
    
    print("   d) Feature selection:")
    print("      - Remove highly correlated features (correlation > 0.95)")
    print("      - Consider feature importance analysis")
    
    print("   e) Outlier detection:")
    print("      - Check for outliers using IQR method or Z-score")
    print("      - Consider robust scaling if outliers are present")
    
    # Additional analysis
    print("\n" + "=" * 80)
    print("ADDITIONAL DATASET INSIGHTS")
    print("=" * 80)
    
    # Display basic statistics
    print("\nBasic statistics of numerical features:")
    print(df[numerical_features + ['TARGET_deathRate']].describe())
    
    # Check for highly correlated features
    print("\nCorrelation analysis with target variable:")
    correlations = df[numerical_features].corrwith(df['TARGET_deathRate']).abs().sort_values(ascending=False)
    print("Top 10 most correlated features with TARGET_deathRate:")
    for i, (feature, corr) in enumerate(correlations.head(10).items(), 1):
        print(f"{i:2d}. {feature:<25}: {corr:.4f}")
    
    return df

def demonstrate_preprocessing(df):
    """
    Demonstrate the preprocessing steps
    """
    print("\n" + "=" * 80)
    print("PREPROCESSING DEMONSTRATION")
    print("=" * 80)
    
    # Separate features and target
    X = df.drop('TARGET_deathRate', axis=1)
    y = df['TARGET_deathRate']
    
    # Handle categorical variables
    categorical_cols = X.select_dtypes(include=['object']).columns
    numerical_cols = X.select_dtypes(include=[np.number]).columns
    
    print(f"\nOriginal shape: {X.shape}")
    print(f"All column names: {list(X.columns)}")
    print(f"categorical columns: {list(categorical_cols)}")
    print(f"numerical columns: {list(numerical_cols)}")
    print(f"example categorical values: {X[categorical_cols].iloc[0].to_dict() if len(categorical_cols) > 0 else 'N/A'}")
    
    # Show unique categories for each categorical column
    if len(categorical_cols) > 0:
        print(f"\nUnique categories analysis:")
        for col in categorical_cols:
            unique_count = X[col].nunique()
            unique_values = X[col].unique()
            print(f"   {col}: {unique_count} unique categories")
            print(f"      Sample values: {list(unique_values[:5])}")  # Show first 5 values
            if unique_count <= 10:  # Show all if few categories
                print(f"      All values: {list(unique_values)}")
            print()
    
    # Encode categorical variables if any
    X_encoded = X.copy()  # Initialize X_encoded first
    if len(categorical_cols) > 0:
        print(f"Encoding {len(categorical_cols)} categorical columns...")
        for col in categorical_cols:
            # Target encoding to avoid dimension explosion
            # Create a temporary dataframe with categorical column and target
            temp_df = pd.concat([X[col], y], axis=1)
            category_means = temp_df.groupby(col)[y.name].mean()
            X_encoded[col] = X[col].map(category_means).fillna(y.mean())
        X_encoded = X_encoded.astype('float32')
        print(f"Shape after encoding: {X_encoded.shape}")
    else:
        print("No categorical variables to encode")
    
    # Split the data
    X_train, X_temp, y_train, y_temp = train_test_split(
        X_encoded, y, test_size=0.3, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42
    )
    
    print(f"\nData split completed:")
    print(f"Training set: {X_train.shape[0]} samples ({X_train.shape[0]/len(df)*100:.1f}%)")
    print(f"Validation set: {X_val.shape[0]} samples ({X_val.shape[0]/len(df)*100:.1f}%)")
    print(f"Test set: {X_test.shape[0]} samples ({X_test.shape[0]/len(df)*100:.1f}%)")
    
    # Scale the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"\nFeature scaling completed using StandardScaler")
    print(f"Scaled training set shape: {X_train_scaled.shape}")
    
    return X_train_scaled, X_val_scaled, X_test_scaled, y_train, y_val, y_test

if __name__ == "__main__":
    # Path to the dataset
    import os
    # Get the absolute path to ensure it works regardless of working directory
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(current_dir, "..", "data", "cancer_reg-1.csv")
    
    try:
        # Perform comprehensive analysis
        df = analyze_dataset(data_path)
        
        # Demonstrate preprocessing
        X_train, X_val, X_test, y_train, y_val, y_test = demonstrate_preprocessing(df)
        
        print("\n" + "=" * 80)
        print("ANALYSIS COMPLETED SUCCESSFULLY!")
        print("=" * 80)
        print("The dataset is now ready for model training!")
        
    except FileNotFoundError:
        print(f"Error: Could not find the dataset file at {data_path}")
        print("Please check the file path and try again.")
    except Exception as e:
        print(f"An error occurred during analysis: {str(e)}")