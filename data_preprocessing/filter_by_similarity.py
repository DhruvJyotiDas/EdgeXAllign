# filter_by_similarity.py
from sentence_transformers import SentenceTransformer, util
import json, argparse
import torch

parser = argparse.ArgumentParser()
parser.add_argument("--input", default="datasets/hi_ta_pairs/train_hi_ta.jsonl")
parser.add_argument("--out", default="datasets/hi_ta_pairs/train_hi_ta_sim0.5.jsonl")
parser.add_argument("--model", default="sentence-transformers/paraphrase-multilingual-mpnet-base-v2")
parser.add_argument("--threshold", type=float, default=0.50)
args = parser.parse_args()

model = SentenceTransformer(args.model)
in_f = open(args.input, encoding='utf-8')
out_f = open(args.out, 'w', encoding='utf-8')

batch = []
recs = []
for line in in_f:
    rec = json.loads(line)
    # we will embed the serialized input and the target
    batch.append(rec["input"])
    recs.append(rec)
    if len(batch)>=64:
        emb_in = model.encode(batch, convert_to_tensor=True)
        emb_tgt = model.encode([r["target"] for r in recs], convert_to_tensor=True)
        sims = util.pytorch_cos_sim(emb_in, emb_tgt).diagonal()
        for r,s in zip(recs, sims):
            if float(s) >= args.threshold:
                out_f.write(json.dumps(r, ensure_ascii=False)+"\n")
        batch=[]; recs=[]
# flush remainder
if batch:
    emb_in = model.encode(batch, convert_to_tensor=True)
    emb_tgt = model.encode([r["target"] for r in recs], convert_to_tensor=True)
    sims = util.pytorch_cos_sim(emb_in, emb_tgt).diagonal()
    for r,s in zip(recs, sims):
        if float(s) >= args.threshold:
            out_f.write(json.dumps(r, ensure_ascii=False)+"\n")

in_f.close(); out_f.close()
print("Done filtering by similarity.")
