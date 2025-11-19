import pandas as pd
import argparse

def main():
    parser = argparse.ArgumentParser(description="Check for duplicate texts in combined bucket CSV")
    parser.add_argument("--csv", type=str, required=True, help="Path to combined CSV file")
    parser.add_argument("--output_duplicates", type=str, default=None, help="Optional: Save duplicate rows to this file")
    args = parser.parse_args()

    # Load data
    df = pd.read_csv(args.csv)

    total_rows = len(df)
    
    # Drop NA in text just in case
    df = df.dropna(subset=["text"])

    # Find duplicates by 'text'
    df_duplicates = df[df.duplicated(subset=["text"], keep=False)]  # Keep all copies of duplicates
    num_duplicates = len(df_duplicates)

    # Unique duplicated texts
    num_unique_dupe_texts = df_duplicates["text"].nunique()

    print(f"✅ Total rows: {total_rows}")
    print(f"⚠️  Duplicate rows (by text): {num_duplicates}")
    print(f"🔁 Unique duplicated texts: {num_unique_dupe_texts}")

    # Optionally save duplicates
    if args.output_duplicates:
        df_duplicates.to_csv(args.output_duplicates, index=False)
        print(f"📝 Duplicate rows saved to: {args.output_duplicates}")

if __name__ == "__main__":
    main()
