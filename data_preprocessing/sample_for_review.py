# sample_for_review.py
import json, random, csv, argparse
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--input", default="datasets/hi_ta_pairs/train_hi_ta.jsonl")
parser.add_argument("--out", default="datasets/hi_ta_pairs/sample_review.csv")
parser.add_argument("--n", type=int, default=200)
args = parser.parse_args()

records = []
with open(args.input, encoding='utf-8') as fh:
    for line in fh:
        records.append(json.loads(line))
print("Total matched records:", len(records))
sample = random.sample(records, min(args.n, len(records)))

with open(args.out, "w", encoding='utf-8', newline='') as csvf:
    w = csv.writer(csvf)
    w.writerow(["idx","input","target"])
    for i,rec in enumerate(sample):
        w.writerow([i, rec["input"], rec["target"]])
print("Wrote", args.out)
