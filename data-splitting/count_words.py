# save as count_words.py
import sys
import pandas as pd

if len(sys.argv) < 2:
    print("Usage: python count_words.py <file.csv>")
    sys.exit(1)

csv_path = sys.argv[1]
df = pd.read_csv(csv_path)

if "text" not in df.columns:
    raise ValueError("The CSV must contain a 'text' column.")

# Count words per row (handles NaNs) and sum
total_words = (
    df["text"]
    .astype(str)
    .str.split()
    .str.len()
    .sum()
)

print(f"Total words in 'text' column: {int(total_words)}")
