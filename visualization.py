import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

def analyze_and_visualize(df):
    """
    Main function that performs automated data analysis and visualization
    
    Parameters:
    - df: Input DataFrame
    
    Returns:
    - None (renders visualizations directly in Streamlit)
    """
    # Basic column classification
    numeric_cols = df.select_dtypes(include='number').columns.tolist()
    categorical_cols = df.select_dtypes(include='object').columns.tolist()
    datetime_cols = df.select_dtypes(include='datetime').columns.tolist()

    # Try to convert date columns if any suspected
    for col in df.columns:
        if 'date' in col.lower() or 'time' in col.lower():
            try:
                df[col] = pd.to_datetime(df[col])
                datetime_cols.append(col)
            except:
                pass

    # Display basic insights
    st.markdown("### 🔍 Basic Column Insights")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Numerical Columns", len(numeric_cols))
    with col2:
        st.metric("Categorical Columns", len(categorical_cols))
    with col3:
        st.metric("Datetime Columns", len(datetime_cols))

    st.write("**Numerical Columns:**", numeric_cols)
    st.write("**Categorical Columns:**", categorical_cols)
    st.write("**Datetime Columns:**", datetime_cols)

    # Visualizations
    _render_numeric_distributions(df, numeric_cols)
    _render_categorical_distributions(df, categorical_cols)
    _render_time_series(df, datetime_cols, numeric_cols)

def _render_numeric_distributions(df, numeric_cols):
    """Helper function to render numeric distributions"""
    if not numeric_cols:
        return
        
    st.subheader("📌 Distribution of Numeric Columns")
    tabs = st.tabs([f"✦ {col}" for col in numeric_cols])
    
    for tab, col in zip(tabs, numeric_cols):
        with tab:
            fig, ax = plt.subplots()
            sns.histplot(df[col].dropna(), kde=True, ax=ax)
            st.pyplot(fig)
            
            # Add summary statistics
            st.write("**Summary Statistics**")
            st.table(df[col].describe())

def _render_categorical_distributions(df, categorical_cols):
    """Helper function to render categorical distributions"""
    if not categorical_cols:
        return
        
    st.subheader("🏷️ Top Categories in Categorical Columns")
    cols_per_row = 2
    rows = [st.container() for _ in range((len(categorical_cols) + cols_per_row - 1) // cols_per_row)]
    
    for idx, col in enumerate(categorical_cols):
        with rows[idx // cols_per_row]:
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f"**{col}**")
                top_vals = df[col].value_counts().nlargest(10)
                st.bar_chart(top_vals)
            with col2:
                st.write("**Value Counts**")
                st.dataframe(df[col].value_counts().head(10))

def _render_time_series(df, datetime_cols, numeric_cols):
    """Helper function to render time series visualizations"""
    if not datetime_cols or not numeric_cols:
        return
        
    st.subheader("⏲ Time Series Trends")
    time_col = st.selectbox("Select time column", datetime_cols)
    num_col = st.selectbox("Select numeric column", numeric_cols)
    
    df_sorted = df.sort_values(by=time_col)
    trend_data = df_sorted[[time_col, num_col]].dropna()
    
    # Group by time if needed
    if len(trend_data) > 100:  # Too many points for smooth rendering
        trend_data = trend_data.set_index(time_col).resample('D').mean().reset_index()
    
    st.line_chart(trend_data.set_index(time_col))
    
    # Add raw data preview
    with st.expander("Show raw time series data"):
        st.dataframe(trend_data)

def main():
    """Standalone function to run the visualization module directly"""
    st.title(" 〽 Generalized Automated Data Dashboard")
    
    uploaded_file = st.file_uploader("🗁 Upload your CSV file", type=["csv"])
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.write("✔ **Preview of your dataset:**")
        st.dataframe(df.head())
        
        analyze_and_visualize(df)
        st.success("✔ Charts generated based on your data!")

if __name__ == "__main__":
    main()