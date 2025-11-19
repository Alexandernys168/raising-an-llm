import pandas as pd
import argparse

def main():
    parser = argparse.ArgumentParser(description="Filter out samples with token length ≤ 8")
    parser.add_argument("--csv", type=str, required=True, help="Path to CSV file")
    args = parser.parse_args()

    # Load CSV
    df = pd.read_csv(args.csv)

    # Ensure token_len_model is numeric
    df['token_len_model'] = pd.to_numeric(df['token_len_model'], errors='coerce')

    # Drop rows where token_len_model is NaN or <= 8
    df_filtered = df[(df['token_len_model'].notna()) & (df['token_len_model'] > 8)]

    # Overwrite the same CSV file with filtered data
    df_filtered.to_csv(args.csv, index=False)
    print(f"Filtered data saved back to {args.csv}. Rows remaining: {len(df_filtered)}")

if __name__ == "__main__":
    main()
