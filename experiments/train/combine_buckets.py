import pandas as pd
import argparse

def main():
    parser = argparse.ArgumentParser(description="Combine Easy, Medium, Hard buckets into one CSV with a 'bucket' column.")
    parser.add_argument("--easy_csv", type=str, required=True, help="Path to Easy bucket CSV")
    parser.add_argument("--medium_csv", type=str, required=True, help="Path to Medium bucket CSV")
    parser.add_argument("--hard_csv", type=str, required=True, help="Path to Hard/Rest bucket CSV")
    parser.add_argument("--output", type=str, default="combined_buckets.csv", help="Path to output combined CSV")
    args = parser.parse_args()

    # Load each bucket and tag with its bucket name
    df_easy = pd.read_csv(args.easy_csv)
    df_easy["bucket"] = "Easy"

    df_medium = pd.read_csv(args.medium_csv)
    df_medium["bucket"] = "Medium"

    df_hard = pd.read_csv(args.hard_csv)
    df_hard["bucket"] = "Hard"

    # Combine all
    df_combined = pd.concat([df_easy, df_medium, df_hard], ignore_index=True)

    # Optional: sort by idx if you want consistent ordering
    df_combined = df_combined.sort_values(by="idx").reset_index(drop=True)

    # Save to output
    df_combined.to_csv(args.output, index=False)
    print(f"Combined CSV saved to {args.output}. Total rows: {len(df_combined)}")

if __name__ == "__main__":
    main()
