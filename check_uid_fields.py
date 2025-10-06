import json
from pathlib import Path


DATA_DIR = Path("evaluation_data/full_eval")

missing_uid_files = []

for file in DATA_DIR.rglob("*.jsonl"):
    with open(file, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                if "UID" not in obj:
                    print(f"Missing UID in {file} (line {i+1})")
                    missing_uid_files.append(str(file))
                    break
            except Exception as e:
                print(f"Error reading {file} (line {i+1}): {e}")
                missing_uid_files.append(str(file))
                break

if not missing_uid_files:
    print("All files have UID fields!")
else:
    print("Files with missing UID:")
    for f in missing_uid_files:
        print(f)
