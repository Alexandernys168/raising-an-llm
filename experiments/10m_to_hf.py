import argparse
import os
import re

from datasets import Dataset


def validate_dir_exists(path):
    if not os.path.isdir(path):
        raise RuntimeError(f"Output directory {path} does not exist")


def validate_file_exists(path):
    if not os.path.isfile(path):
        raise RuntimeError(f"Training file {path} does not exist")


def strip_whitespaces_from_train_file(path):
    validate_file_exists(path)
    with open(path, "r") as f:
        lines = f.readlines()
        lines = [l.strip() for l in lines]
        lines = [l for l in lines if len(l) > 0]
        return lines


def parse_simple_wiki(path):
    lines = strip_whitespaces_from_train_file(path)
    # Ignore headers like "= = = Nashua, New Hampshire = = ="
    lines = [l for l in lines if not l.startswith("= = =")]
    return lines


def parse_bnc_spoken(path):
    return strip_whitespaces_from_train_file(path)


def parse_gutenberg(path):
    return strip_whitespaces_from_train_file(path)


def parse_open_subtitles(path):
    lines = strip_whitespaces_from_train_file(path)
    # Ignore descriptive lines like "[ Crowd cheers ]"
    lines = [l for l in lines if not l.startswith("[")]
    return lines


def parse_switchboard(path):
    lines = strip_whitespaces_from_train_file(path)
    # Ignore line headers
    lines = [l.removeprefix("A:").removeprefix("B:").strip() for l in lines]
    return lines


def parse_childes(path):
    lines = strip_whitespaces_from_train_file(path)
    # Ignore headers like "= = = Nashua, New Hampshire = = ="
    lines = [l for l in lines if not l.startswith("= = =")]
    # Ignore descriptive lines like "[looking in Fraser's briefcase]"
    lines = [l for l in lines if not l.startswith("[")]
    # Ignore lines starting with %, suspect it's metadata
    lines = [l for l in lines if not l.startswith("%")]
    # Ignore other cruft
    lines = [l for l in lines if not l == "*MOT:"]

    # Ignore line headers
    pattern = re.compile("^\\*\\w+:\\s*(.+)$")
    for i in range(len(lines)):
        l = lines[i]
        m = pattern.match(l)
        if not m:
            raise RuntimeError(f"Unexpected parsing error in childes data in line \"{l}\"")
        l = m.group(1)
        lines[i] = l

    return lines


def main():
    parser = argparse.ArgumentParser(description=("Quick and dirty script to convert the 10m"
                                                  " dataset to something importable in nanotron."
                                                  " Performs only basic data cleaning."))
    parser.add_argument("--in", dest="input_directory", required=True, help="Path to directory containing the train_10M data")
    parser.add_argument("--out", dest="output_directory", required=True, help="Path to output directory")

    args = parser.parse_args()

    input_dir = args.input_directory
    output_dir = args.output_directory
    validate_dir_exists(output_dir)

    simple_wiki_path = input_dir + "/simple_wiki.train"
    simple_wiki_data = parse_simple_wiki(simple_wiki_path)

    bnc_spoken_path = input_dir + "/bnc_spoken.train"
    bnc_spoken_data = parse_bnc_spoken(bnc_spoken_path)

    gutenberg_path = input_dir + "/gutenberg.train"
    gutenberg_data = parse_gutenberg(gutenberg_path)

    open_subtitles_path = input_dir + "/open_subtitles.train"
    open_subtitles_data = parse_open_subtitles(open_subtitles_path)

    switchboard_path = input_dir + "/switchboard.train"
    switchboard_data = parse_switchboard(switchboard_path)

    childes_path = input_dir + "/childes.train"
    childes_data = parse_childes(childes_path)

    d = Dataset.from_dict({"text": simple_wiki_data + bnc_spoken_data + gutenberg_data + open_subtitles_data + switchboard_data + childes_data})
    output_file = output_dir + "/train.jsonl"
    d.to_json(output_file)

    print(f"Created training data: {output_file}")


if __name__ == "__main__":
    main()
