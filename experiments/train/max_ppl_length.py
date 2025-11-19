import pandas as pd
import argparse

def main():
    parser = argparse.ArgumentParser(description="Filter dataset by PPL and token length ranges")
    parser.add_argument("--csv", type=str, required=True, help="Path to CSV file")
    parser.add_argument("--min_ppl", type=float, default=None, help="Minimum PPL (inclusive)")
    parser.add_argument("--max_ppl", type=float, default=None, help="Maximum PPL (inclusive)")
    parser.add_argument("--min_token_len", type=float, default=None, help="Minimum token length (inclusive)")
    parser.add_argument("--max_token_len", type=float, default=None, help="Maximum token length (inclusive)")

    args = parser.parse_args()

    # Load CSV
    df = pd.read_csv(args.csv)

    # Parse numeric columns
    df['ppl'] = pd.to_numeric(df['ppl'], errors='coerce')
    df['token_len_model'] = pd.to_numeric(df['token_len_model'], errors='coerce')
    df = df.dropna(subset=['ppl', 'token_len_model'])
    
    # Apply filters
    if args.min_ppl is not None:
        df = df[df['ppl'] >= args.min_ppl]
    if args.max_ppl is not None:
        df = df[df['ppl'] <= args.max_ppl]
    if args.min_token_len is not None:
        df = df[df['token_len_model'] >= args.min_token_len]
    if args.max_token_len is not None:
        df = df[df['token_len_model'] <= args.max_token_len]

    if df.empty:
        print("No rows found matching criteria.")
        return

    df = df.sort_values(by="ppl", ascending=True)
    # Print matching rows
    for _, row in df.iterrows():
        print("\n-------------------------------")
        print(f"Index: {row.get('idx', 'N/A')}")
        print(f"Source: {row.get('source', '-')}")
        print(f"Token Length: {row['token_len_model']}")
        print(f"PPL: {row['ppl']}")
        print(f"Text (first 500 chars):\n{row['text']}")

if __name__ == "__main__":
    main()
