import csv, json, re
from pathlib import Path
import torch
from torch.utils.data import Dataset

SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>"]
RX_RE = re.compile(r"^<RX_(10|[1-9])>")

def split_product(s):
    s = str(s).strip()
    m = RX_RE.match(s)
    if not m:
        raise ValueError("product must begin with a reaction token <RX_1> ... <RX_10>")
    return ["<RX_" + m.group(1) + ">"] + tokenize_target(s[m.end():])

def tokenize_target(s):
    # DeepSMILES molecular syntax is character-based; preserve common multi-character atoms.
    s = str(s).strip()
    return re.findall(r"Cl|Br|Si|Se|Na|Li|Ca|Al|Mg|Zn|Fe|Cu|Sn|Ag|<[^>]+>|.", s)

def read_pairs(path):
    pairs = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    if not rows:
        return pairs
    # Skip a header only when its first two cells look like column names.
    start = 1 if len(rows[0]) >= 2 and any(x.strip().lower() in
        {"product","products","reactant","reactants","target","source","input","output"}
        for x in rows[0][:2]) else 0
    for line_no, row in enumerate(rows[start:], start + 1):
        if len(row) < 2:
            continue
        src, tgt = row[0].strip(), row[1].strip()
        if src and tgt:
            pairs.append((src, tgt, line_no))
    return pairs

def build_vocab(pair_lists, min_freq=1):
    from collections import Counter
    counts = Counter()
    for pairs in pair_lists:
        for src, tgt, _ in pairs:
            counts.update(split_product(src))
            counts.update(tokenize_target(tgt))
    tokens = SPECIALS[:]
    for tok, count in counts.most_common():
        if count >= min_freq and tok not in tokens:
            tokens.append(tok)
    return {t:i for i,t in enumerate(tokens)}

def encode(tokens, vocab, max_length):
    ids = [vocab.get(t, vocab["<unk>"]) for t in tokens[:max_length-1]]
    return [vocab["<bos>"]] + ids + [vocab["<eos>"]]

class ReactionDataset(Dataset):
    def __init__(self, pairs, vocab, max_length=256):
        self.items = []
        for src, tgt, line in pairs:
            x = encode(split_product(src), vocab, max_length)
            y = encode(tokenize_target(tgt), vocab, max_length)
            self.items.append((x, y, src, tgt, line))
    def __len__(self): return len(self.items)
    def __getitem__(self, i): return self.items[i]

def collate(batch, pad_id=0):
    xs, ys = [], []
    for x,y,*_ in batch:
        xs.append(torch.tensor(x, dtype=torch.long))
        ys.append(torch.tensor(y, dtype=torch.long))
    def pad(seqs):
        out = torch.full((len(seqs), max(map(len, seqs))), pad_id, dtype=torch.long)
        for i,s in enumerate(seqs): out[i,:len(s)] = s
        return out
    return pad(xs), pad(ys), batch

def save_vocab(vocab, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path,"w",encoding="utf-8") as f: json.dump(vocab,f,ensure_ascii=False,indent=2)

def load_vocab(path):
    with open(path,encoding="utf-8") as f: return json.load(f)
