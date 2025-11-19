import pandas as pd
import argparse

def main():
    parser = argparse.ArgumentParser(description="Create rest bucket by removing easy and medium buckets")
    parser.add_argument("--csv", type=str, required=True, help="Path to full CSV file (all samples)")
    parser.add_argument("--easy_csv", type=str, required=True, help="Path to easy bucket CSV")
    parser.add_argument("--medium_csv", type=str, required=True, help="Path to medium bucket CSV")
    parser.add_argument("--output", type=str, default="rest_bucket.csv", help="Output CSV file path")
    args = parser.parse_args()

    # Load full dataset
    df = pd.read_csv(args.csv)
    df['idx'] = pd.to_numeric(df['idx'], errors='coerce')
    df = df.dropna(subset=['idx'])

    # Load easy and medium buckets
    df_easy = pd.read_csv(args.easy_csv)
    df_medium = pd.read_csv(args.medium_csv)

    # Combine indices to exclude
    excluded_idxs = set(pd.concat([df_easy['idx'], df_medium['idx']]).astype(int))

    # Keep only rows NOT in easy or medium
    df_rest = df[~df['idx'].astype(int).isin(excluded_idxs)]

    # Save rest to output
    df_rest.to_csv(args.output, index=False)
    print(f"Rest bucket saved to {args.output}. Rows: {len(df_rest)}")

if __name__ == "__main__":
    main()
