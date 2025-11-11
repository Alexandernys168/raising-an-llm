
import csv
import sys
import json
from pathlib import Path

csv.field_size_limit(sys.maxsize)

INPUT_DIR = Path("C:/Users/alice/Desktop/HT2025/AI projekt TDDE19/Git-projekt/raising-an-llm/data-splitting/data")  # Ändra vid behov
OUTPUT_DIR = Path("C:/Users/alice/Desktop/HT2025/AI projekt TDDE19/Git-projekt/raising-an-llm/converted_data")
OUTPUT_DIR.mkdir(exist_ok=True)

def make_sentence_bad(text):
    # Enkel "felaktig" version: reversera orden
    words = text.split()
    if len(words) > 1:
        return " ".join(reversed(words))
    else:
        return "BAD: " + text

def convert_csv_to_blimp(input_path, output_path):
    with open(input_path, newline='', encoding='utf-8') as csvfile, open(output_path, 'w', encoding='utf-8') as outfile:
        # Try comma first
        try:
            reader = csv.DictReader(csvfile)
            first_row = next(reader)
        except Exception:
            # If failed, try semicolon
            csvfile.seek(0)
            reader = csv.DictReader(csvfile, delimiter=';')
            try:
                first_row = next(reader)
            except Exception as e:
                print(f"Could not read {input_path}: {e}")
                return
        # Now process the first row and the rest
        def process_row(row):
            text = row.get('text', '').strip()
            if not text:
                return None
            return {
                "sentence_good": text,
                "sentence_bad": make_sentence_bad(text),
                "label": 0,
                "UID": row.get('idx', row.get('source', 'csv_example'))
            }
        blimp_obj = process_row(first_row)
        if blimp_obj:
            json.dump(blimp_obj, outfile, ensure_ascii=False)
            outfile.write("\n")
        for row in reader:
            blimp_obj = process_row(row)
            if blimp_obj:
                json.dump(blimp_obj, outfile, ensure_ascii=False)
                outfile.write("\n")

def main():
    for file in INPUT_DIR.glob("*.csv"):
        output_file = OUTPUT_DIR / (file.stem + ".jsonl")
        print(f"Konverterar {file} -> {output_file}")
        convert_csv_to_blimp(file, output_file)
    print("Konvertering klar!")

if __name__ == "__main__":
    main()
