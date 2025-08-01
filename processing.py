import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import warnings
from pathlib import Path

def load_data(file_path):
    """Load data from CSV file with enhanced error handling"""
    if not Path(file_path).exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    
    try:
        # Try multiple common encodings
        encodings = ['utf-8', 'utf-8-sig', 'latin1', 'iso-8859-1', 'cp1252']
        for encoding in encodings:
            try:
                df = pd.read_csv(file_path, encoding=encoding)
                print(f"Successfully read with {encoding} encoding")
                return df
            except UnicodeDecodeError:
                continue
        raise ValueError("Failed to read file with all attempted encodings")
    except Exception as e:
        raise ValueError(f"Error loading data: {str(e)}")

def clean_data(df, custom_na_values=None):
    """Perform comprehensive data cleaning"""
    df = df.copy()
    
    # Remove duplicate rows
    initial_rows = len(df)
    df = df.drop_duplicates()
    removed_rows = initial_rows - len(df)
    if removed_rows > 0:
        print(f"Removed {removed_rows} duplicate rows")
    
    # Define standard missing value representations
    standard_na_values = ['nan', 'NaN', 'N/A', 'NA', 'null', 'None', '', 'NULL']
    if custom_na_values:
        standard_na_values.extend(custom_na_values)
    
    # Convert various missing value representations to NaN
    df.replace(standard_na_values, np.nan, inplace=True)
    
    # Handle infinite values
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    
    # Clean string columns
    str_cols = df.select_dtypes(include=['object']).columns
    for col in str_cols:
        if df[col].notna().any():
            # Only apply string operations to non-null values
            mask = df[col].notna()
            df.loc[mask, col] = df.loc[mask, col].astype(str).str.strip()
    
    # Replace empty strings and whitespace-only strings with NaN
    df.replace(r'^\s*$', np.nan, regex=True, inplace=True)
    
    return df

def handle_missing_values(df, numeric_strategy='median', custom_replacements=None):
    """Handle missing values with configurable strategies"""
    df = df.copy()
    
    print("\nMissing values before handling:")
    missing_summary = df.isna().sum()
    print(missing_summary[missing_summary > 0])
    
    # Columns that should remain empty when missing (don't impute)
    no_impute_columns = ['ADDRESSLINE2', 'ADDRESSLINE3', 'STATE', 'POSTALCODE']
    
    # Default custom replacements
    if custom_replacements is None:
        custom_replacements = {
            'TERRITORY': 'Unknown Region',
            'STATUS': 'No Feedback Given',
        }
    
    # Apply custom replacements first
    for col, replacement in custom_replacements.items():
        if col in df.columns and df[col].isna().any():
            missing_count = df[col].isna().sum()
            print(f"Replacing {missing_count} missing values in '{col}' with '{replacement}'")
            df[col].fillna(replacement, inplace=True)
    
    # Handle numeric columns
    numeric_cols = df.select_dtypes(include=['number']).columns
    for col in numeric_cols:
        if df[col].isna().any():
            if numeric_strategy == 'mean':
                fill_value = df[col].mean()
            elif numeric_strategy == 'median':
                fill_value = df[col].median()
            elif numeric_strategy == 'mode':
                fill_value = df[col].mode()[0] if not df[col].mode().empty else 0
            else:
                fill_value = 0
            
            missing_count = df[col].isna().sum()
            print(f"Imputing {missing_count} missing values in '{col}' with {numeric_strategy}: {fill_value:.2f}")
            df[col].fillna(fill_value, inplace=True)
    
    # Handle remaining categorical columns (excluding no-impute columns)
    categorical_cols = df.select_dtypes(exclude=['number']).columns
    remaining_cols = [col for col in categorical_cols 
                     if col not in custom_replacements and col not in no_impute_columns]
    
    for col in remaining_cols:
        if df[col].isna().any():
            mode_values = df[col].mode()
            fill_value = mode_values[0] if not mode_values.empty else 'Unknown'
            missing_count = df[col].isna().sum()
            print(f"Imputing {missing_count} missing values in '{col}' with mode: '{fill_value}'")
            df[col].fillna(fill_value, inplace=True)
    
    # Handle no-impute columns (fill with empty string or keep as NaN)
    for col in no_impute_columns:
        if col in df.columns and df[col].isna().any():
            missing_count = df[col].isna().sum()
            print(f"Keeping {missing_count} missing values in '{col}' as empty (optional field)")
            df[col].fillna('', inplace=True)  # Fill with empty string instead of imputing
    
    print("\nMissing values after handling:")
    remaining_missing = df.isna().sum()
    if remaining_missing.sum() == 0:
        print("No missing values remaining!")
    else:
        print(remaining_missing[remaining_missing > 0])
    
    return df

def create_preprocessor(df, numeric_strategy='median'):
    """Create preprocessing pipeline"""
    # Identify feature types
    numeric_features = df.select_dtypes(include=['number']).columns.tolist()
    categorical_features = df.select_dtypes(exclude=['number']).columns.tolist()
    
    print(f"\nFeature Analysis:")
    print(f"Numeric features ({len(numeric_features)}): {numeric_features}")
    print(f"Categorical features ({len(categorical_features)}): {categorical_features}")
    
    # Create transformers
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy=numeric_strategy)),
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    # Combine transformers
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ],
        remainder='drop'  # Drop any remaining columns
    )
    
    return preprocessor

def save_processed_data(df, output_path, include_index=False):
    """Save processed data to CSV file"""
    try:
        df.to_csv(output_path, index=include_index, encoding='utf-8')
        print(f"Data successfully saved to: {output_path}")
        print(f"Saved {len(df)} rows and {len(df.columns)} columns")
    except Exception as e:
        print(f"Error saving data: {str(e)}")

def process_data(file_path, output_path=None, numeric_strategy='median', custom_na_values=None, custom_replacements=None, no_impute_cols=None):
    """Main data processing pipeline"""
    try:
        # Load data
        print(f"Loading data from: {file_path}")
        df = load_data(file_path)
        
        # Initial exploration
        print(f"\nInitial Data Shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        
        # Data cleaning
        print("\n" + "="*50)
        print("CLEANING DATA")
        print("="*50)
        df_cleaned = clean_data(df, custom_na_values)
        
        # Handle missing values
        print("\n" + "="*50)
        print("HANDLING MISSING VALUES")
        print("="*50)
        df_processed = handle_missing_values(df_cleaned, numeric_strategy, custom_replacements)
        
        # Create preprocessor
        print("\n" + "="*50)
        print("CREATING PREPROCESSOR")
        print("="*50)
        preprocessor = create_preprocessor(df_processed, numeric_strategy)
        
        # Final summary
        print(f"\nFinal Data Shape: {df_processed.shape}")
        
        # Save processed data if output path provided
        if output_path:
            print("\n" + "="*50)
            print("SAVING PROCESSED DATA")
            print("="*50)
            save_processed_data(df_processed, output_path)
        
        print("Data processing completed successfully!")
        
        return df_processed, preprocessor
        
    except Exception as e:
        print(f"\nError during processing: {str(e)}")
        return None, None

def main():
    """Main function with configurable parameters"""
    warnings.filterwarnings('ignore')
    
    # Configuration
    file_path = 'sales_data_sample.csv'  # Input file
    output_path = 'sales_data_cleaned.csv'  # Output file (set to None to skip saving)
    numeric_strategy = 'median'  # 'mean', 'median', 'mode'
    
    # Custom missing value representations (optional)
    custom_na_values = ['missing', 'not available']
    
    # Custom replacements for specific columns (optional)
    custom_replacements = {
        'TERRITORY': 'Unknown Region',
        'STATUS': 'No Feedback Given',
    }
    
    # Process data
    df, preprocessor = process_data(
        file_path=file_path,
        output_path=output_path,  # Add output path
        numeric_strategy=numeric_strategy,
        custom_na_values=custom_na_values,
        custom_replacements=custom_replacements
    )
    
    return df, preprocessor

if __name__ == "__main__":
    cleaned_data, preprocessor = main()

    