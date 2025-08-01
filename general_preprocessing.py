import pandas as pd
import re
import string

def basic_doc_preprocessing(df, text_columns=None, clean_text=True, normalize_case=True, 
                           remove_special_chars=True, preserve_null=True):
    """
    Basic preprocessing for document analysis datasets
    
    Parameters:
    - df: Input DataFrame
    - text_columns: List of columns containing text (None = auto-detect)
    - clean_text: Whether to clean text columns
    - normalize_case: Convert text to lowercase
    - remove_special_chars: Remove special characters (keeps basic punctuation)
    - preserve_null: Keep null/empty values (just clean them)
    
    Returns:
    - Cleaned DataFrame
    """
    
    # Create a copy to avoid modifying original
    df_clean = df.copy()
    
    # Auto-detect text columns if not specified
    if text_columns is None:
        text_columns = df_clean.select_dtypes(include=['object', 'string']).columns.tolist()
    
    if clean_text and len(text_columns) > 0:
        for col in text_columns:
            if col in df_clean.columns:
                # Convert to string type (preserving NaN)
                df_clean[col] = df_clean[col].astype('string')
                
                if preserve_null:
                    # Only process non-null values
                    mask = df_clean[col].notna()
                    df_clean.loc[mask, col] = df_clean.loc[mask, col].apply(
                        lambda x: _clean_single_text(
                            x, normalize_case, remove_special_chars
                        )
                    )
                else:
                    # Process all values
                    df_clean[col] = df_clean[col].apply(
                        lambda x: _clean_single_text(
                            x, normalize_case, remove_special_chars
                        )
                    )
    
    # Basic cleaning for all columns (non-text)
    # Remove leading/trailing whitespace from string columns
    str_cols = df_clean.select_dtypes(include=['object', 'string']).columns
    for col in str_cols:
        df_clean[col] = df_clean[col].str.strip()
    
    return df_clean

def _clean_single_text(text, normalize_case, remove_special_chars):
    """Helper function to clean a single text string"""
    if pd.isna(text):
        return text
    
    # Normalize whitespace
    text = ' '.join(str(text).split())
    
    # Case normalization
    if normalize_case:
        text = text.lower()
    
    # Remove special characters (but keep basic punctuation)
    if remove_special_chars:
        # Keep letters, numbers, and basic punctuation
        text = re.sub(r'[^\w\s.,;:!?\'"-]', '', text)
    
    return text.strip()

def main(df, **kwargs):
    """
    Main function to run preprocessing on a DataFrame.
    
    Parameters:
    - df: Input DataFrame
    - kwargs: Additional arguments to pass to basic_doc_preprocessing
    
    Returns:
    - Cleaned DataFrame
    """
    return basic_doc_preprocessing(df, **kwargs)

# Example usage when running this script directly
if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        print("Usage: python preprocessing.py <input_file.csv>")
        sys.exit(1)
    
    input_file = sys.argv[1]
    try:
        df = pd.read_csv(input_file)
        cleaned_df = main(df)
        cleaned_df.to_csv("cleaned_output.csv", index=False)
        print("Preprocessing completed. Output saved to cleaned_output.csv")
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)