import re
import argparse
import json

def main():
    ap = argparse.ArgumentParser(description="Convert wandb logs to json. To be used for custom plotting scripts")
    ap.add_argument("--in-file", required=True, type=str, help="Wandb log file to convert")
    ap.add_argument("--out-file", required=True, type=str, help="Output json file")
    args = ap.parse_args()

    pattern = re.compile("iteration: (\\d+) / \\d+")
    result = []

    with open(args.in_file, "r") as f:
        lines = f.readlines()
        for l in lines:
            m = pattern.search(l)
            if m:
                iteration = m[1]
                obj = {"iteration": int(iteration)}
                fields = l.split("|")[1:]
                fields = [f.strip() for f in fields]
                for f in fields:
                    parts = [it.strip() for it in f.split(":")]
                    key = parts[0]
                    value = parts[1]
                    obj[key] = value
                result.append(obj)

    with open(args.out_file, "w") as f:
        f.write(json.dumps(result))

if __name__ == "__main__":
    main()
