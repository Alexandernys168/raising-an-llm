import pandas as pd
import argparse

def main():
    parser = argparse.ArgumentParser(description="Create medium bucket filtered by length and PPL")
    parser.add_argument("--csv", type=str, required=True, help="Path to full CSV file (with all samples)")
    parser.add_argument("--easy_csv", type=str, required=True, help="Path to easy bucket CSV (to exclude)")
    parser.add_argument("--output", type=str, default="filtered_medium.csv", help="Output CSV file path")
    args = parser.parse_args()

    # Load full dataset
    df = pd.read_csv(args.csv)
    df['ppl'] = pd.to_numeric(df['ppl'], errors='coerce')
    df['token_len_model'] = pd.to_numeric(df['token_len_model'], errors='coerce')
    df = df.dropna(subset=['ppl', 'token_len_model'])

    total_rows = len(df)

    # Load easy bucket and get excluded indices
    df_easy = pd.read_csv(args.easy_csv)
    excluded_idxs = set(df_easy['idx'].astype(int))

    # Filter token length < 1024 AND not already in easy bucket
    df_filtered = df[
        (df['token_len_model'] < 1024) &
        (~df['idx'].astype(int).isin(excluded_idxs))
    ]

    # Sort by lowest PPL
    df_filtered_sorted = df_filtered.sort_values(by='ppl', ascending=True)

    # Max size = 1/3 of total dataset
    max_size = total_rows // 3

    # Trim to size
    df_result = df_filtered_sorted.iloc[:max_size]

    # Save to file
    df_result.to_csv(args.output, index=False)
    print(f"Medium bucket saved to {args.output}. Rows: {len(df_result)} (max allowed: {max_size})")

if __name__ == "__main__":
    main()
