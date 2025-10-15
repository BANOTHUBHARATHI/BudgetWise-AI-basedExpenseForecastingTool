# scripts/preprocess.py
import pandas as pd

def load_and_preprocess(path_or_buffer):
    """
    Load a CSV file or uploaded buffer, clean it, and return both raw and monthly aggregated data.
    
    Args:
        path_or_buffer: str or file-like object (uploaded CSV)
        
    Returns:
        df_raw: Original cleaned DataFrame
        monthly: Monthly aggregated DataFrame with 'date' and 'total_amount'
    """
    # Read CSV
    df = pd.read_csv(path_or_buffer)

    # Ensure 'date' column exists
    if 'date' not in df.columns:
        raise ValueError("CSV must contain a 'date' column")

    # Convert 'date' column to datetime (coerce invalid values to NaT)
    df['date'] = pd.to_datetime(df['date'], errors='coerce')

    # Drop rows where 'date' or 'amount' is missing
    df = df.dropna(subset=['date', 'amount'])

    # Ensure 'amount' is numeric
    df['amount'] = pd.to_numeric(df['amount'], errors='coerce').fillna(0)

    # Aggregate to monthly totals
    df['year_month'] = df['date'].dt.to_period('M').dt.to_timestamp()
    monthly = df.groupby('year_month').agg(total_amount=('amount', 'sum')).reset_index()
    monthly = monthly.rename(columns={'year_month': 'date'})
    monthly = monthly.sort_values('date')

    return df, monthly

# Optional: quick test
if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else 'data/sample_expenses.csv'
    df_raw, monthly = load_and_preprocess(path)
    print("Raw data:")
    print(df_raw.head())
    print("\nMonthly aggregated data:")
    print(monthly.head())
