# data_preprocessing/build_hi_ta_pairs.py
import json, os, re, argparse
from collections import defaultdict
from tqdm import tqdm
import unicodedata

def normalize_text(s):
    if s is None:
        return ""
    s = s.strip().lower()
    s = unicodedata.normalize("NFKD", s)
    s = re.sub(r'\s+', ' ', s)
    s = re.sub(r'[^\w\s\-]', '', s)   # remove punctuation
    return s

def serialize_facts(facts):
    parts = []
    for f in facts:
        subj = f.get("subject","")
        pred = f.get("predicate","")
        obj = f.get("object","")
        # qualifiers
        qstr = []
        for q in f.get("qualifiers", []):
            qp = q.get("qualifier_predicate","")
            qo = q.get("qualifier_object","")
            if qp and qo:
                qstr.append(f"{qp}:{qo}")
        qpart = (" | " + " ; ".join(qstr)) if qstr else ""
        parts.append(f"{subj} :: {pred} :: {obj}{qpart}")
    return " || ".join(parts)

def load_jsonl(path):
    with open(path, 'r', encoding='utf-8') as fh:
        for line in fh:
            if line.strip():
                try:
                    yield json.loads(line)
                except:
                    continue

def main(args):
    base = args.data_dir
    hi_train = os.path.join(base, "hi", "train.jsonl")
    hi_val   = os.path.join(base, "hi", "val.jsonl")
    hi_test  = os.path.join(base, "hi", "test.jsonl")
    ta_train = os.path.join(base, "ta", "train.jsonl")
    ta_val   = os.path.join(base, "ta", "val.jsonl")
    ta_test  = os.path.join(base, "ta", "test.jsonl")

    # Build TA index by normalized subject -> list of sentences
    ta_index = defaultdict(list)
    for p in [ta_train, ta_val, ta_test]:
        if not os.path.isfile(p): continue
        for rec in load_jsonl(p):
            subj = ""
            facts = rec.get("facts", [])
            if facts:
                subj = facts[0].get("subject", "")  # assume central entity first
            subj_norm = normalize_text(subj)
            ta_index[subj_norm].append(rec.get("sentence",""))

    print(f"Built TA index for {len(ta_index)} subjects")

    # Helper that tries to find a TA sentence by subject
    def find_ta_sentence(subject):
        return ta_index.get(subject, []) or ta_index.get(normalize_text(subject), [])

    # Process HI files and produce pairs
    def process_split(hi_path, out_path):
        matched = 0; total = 0
        with open(out_path, 'w', encoding='utf-8') as outfh:
            if not os.path.isfile(hi_path):
                print("missing", hi_path); return 0,0
            for rec in load_jsonl(hi_path):
                total += 1
                facts = rec.get("facts", [])
                if not facts:
                    continue
                # use subject from first fact
                subj = facts[0].get("subject","")
                subj_norm = normalize_text(subj)
                ta_sents = find_ta_sentence(subj_norm)
                if not ta_sents:
                    continue
                ta_sent = ta_sents[0]  # pick first match (could be improved)
                input_str = serialize_facts(facts)
                # small safety: limit input length
                if len(input_str) > 1000:
                    input_str = input_str[:1000]
                outrec = {"input": input_str, "target": ta_sent}
                outfh.write(json.dumps(outrec, ensure_ascii=False) + "\n")
                matched += 1
        return matched, total

    os.makedirs(args.out_dir, exist_ok=True)
    for split, hi_p in [("train", hi_train), ("val", hi_val), ("test", hi_test)]:
        outp = os.path.join(args.out_dir, f"{split}_hi_ta.jsonl")
        m,t = process_split(hi_p, outp)
        print(f"{split}: matched {m}/{t} ({(m/t*100) if t>0 else 0:.2f}%)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="datasets/v1.0", type=str)
    parser.add_argument("--out_dir", default="datasets/hi_ta_pairs", type=str)
    args = parser.parse_args()
    main(args)
