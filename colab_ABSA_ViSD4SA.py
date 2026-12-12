# ==============================================================================
#  ABSA — Aspect-Based Sentiment Analysis
#  Dataset : UIT Mobile Reviews (data/mobile/)
#  Format  : {"text":..., "labels": [[start, end, "ASPECT#SENTIMENT"], ...]}
#  Model   : Word Embedding + Char CNN + BiLSTM + CRF
#  Platform: Google Colab
#
#  Cấu trúc thư mục thực tế:
#    data/mobile/{train,dev,test}.jsonl   ← raw (UPPERCASE labels, mixed case)
#    bio/mobile/{train,dev,test}.jsonl    ← đã BIO-tagged (lowercase, có offsets)
#    outputs/mobile/best.pt              ← checkpoint đã train
#
#  Paste mỗi CELL vào một cell riêng trong Colab, chạy từ trên xuống.
# ==============================================================================


# ╔══════════════════════════════════════════════════════════════════════════════
# ║  CELL 1 — UPLOAD DATA LÊN COLAB
# ╚══════════════════════════════════════════════════════════════════════════════
"""
Cách 1 — Google Drive (khuyến nghị):
--------------------------------------
from google.colab import drive
drive.mount('/content/drive')

# Copy data vào working dir
import shutil, os
SRC = '/content/drive/MyDrive/ABSA_Span'   # ← thay đường dẫn Google Drive của bạn
shutil.copytree(SRC, '/content/ABSA_Span')
os.chdir('/content/ABSA_Span')


Cách 2 — Upload thẳng (zip):
-------------------------------
from google.colab import files
import zipfile, os

uploaded = files.upload()                         # chọn file ABSA_Span.zip
zipfile.ZipFile(list(uploaded.keys())[0]).extractall('/content')
os.chdir('/content/ABSA_Span')


Kiểm tra:
----------
!ls data/mobile/
!ls bio/mobile/
"""


# ╔══════════════════════════════════════════════════════════════════════════════
# ║  CELL 2 — CÀI ĐẶT & IMPORT
# ╚══════════════════════════════════════════════════════════════════════════════
# !pip install -q torch  # thường đã có sẵn trên Colab

import json
import re
import random
import unicodedata
from pathlib import Path
from collections import Counter, defaultdict

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

# ── Config ────────────────────────────────────────────────────────────────────
RAW_DIR    = Path("data/mobile")          # raw JSONL — labels UPPERCASE
BIO_DIR    = Path("bio/mobile")           # BIO-tagged — lowercase, có offsets
OUTPUT_DIR = Path("outputs/mobile")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE   = "cuda" if torch.cuda.is_available() else "cpu"
SEED     = 42
MAX_CHAR = 20
BATCH    = 32
TOKEN_RE = re.compile(r"\w+|[^\w\s]")

ASPECTS    = ["general", "performance", "battery", "features", "camera",
              "ser&acc", "design", "price", "screen", "storage"]
SENTIMENTS = ["positive", "negative", "neutral"]

random.seed(SEED); torch.manual_seed(SEED)
if DEVICE == "cuda":
    torch.cuda.manual_seed_all(SEED)

print(f"Device  : {DEVICE}")
print(f"RAW_DIR : {RAW_DIR}  exists={RAW_DIR.exists()}")
print(f"BIO_DIR : {BIO_DIR}  exists={BIO_DIR.exists()}")


# ╔══════════════════════════════════════════════════════════════════════════════
# ║  CELL 3 — LOAD RAW DATA + EDA
# ╚══════════════════════════════════════════════════════════════════════════════
def read_raw(path):
    """
    Raw format: {"text": "...", "labels": [[start, end, "ASPECT#SENTIMENT"], ...]}
    Labels UPPERCASE: "BATTERY#POSITIVE", "CAMERA#NEGATIVE", ...
    """
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj  = json.loads(line)
            text = obj["text"].lower()          # lowercase để khớp với BIO pipeline
            aspects = []
            for lab in obj.get("labels", []):
                if not (isinstance(lab, list) and len(lab) == 3):
                    continue
                s, e, tag = lab
                tag = str(tag).lower()          # "BATTERY#POSITIVE" → "battery#positive"
                if "#" not in tag:
                    continue
                asp, sent = tag.split("#", 1)
                aspects.append({"start": int(s), "end": int(e),
                                "aspect": asp, "sentiment": sent})
            records.append({"text": text, "aspects": aspects})
    return records


print("=" * 55)
print("CELL 3 — LOAD RAW DATA & EDA")
print("=" * 55)

train_raw = read_raw(RAW_DIR / "train.jsonl")
dev_raw   = read_raw(RAW_DIR / "dev.jsonl")
test_raw  = read_raw(RAW_DIR / "test.jsonl")

print(f"\n  train : {len(train_raw):,} samples")
print(f"  dev   : {len(dev_raw):,} samples")
print(f"  test  : {len(test_raw):,} samples")

all_asp  = [a for r in train_raw for a in r["aspects"]]
asp_cnt  = Counter(a["aspect"]    for a in all_asp)
sent_cnt = Counter(a["sentiment"] for a in all_asp)

print(f"\n  Train aspects total : {len(all_asp):,}")
print(f"  Avg aspects/sample  : {len(all_asp)/len(train_raw):.2f}")
print(f"\n  Sentiment:")
for s, c in sent_cnt.most_common():
    print(f"    {s:<10}: {c:5d}  ({c/len(all_asp)*100:.1f}%)")
print(f"\n  Aspect:")
for a, c in asp_cnt.most_common():
    print(f"    {a:<14}: {c:5d}  ({c/len(all_asp)*100:.1f}%)")

# Span validity check nhanh
n_err = sum(
    1 for r in train_raw for a in r["aspects"]
    if a["end"] > len(r["text"]) or a["start"] >= a["end"]
)
print(f"\n  Span errors (train) : {n_err}")


# ╔══════════════════════════════════════════════════════════════════════════════
# ║  CELL 4 — LOAD BIO DATA (hoặc tự build nếu chưa có)
# ╚══════════════════════════════════════════════════════════════════════════════
def read_bio(path):
    """
    BIO format: {"text":..., "tokens":[...], "offsets":[[s,e],...], "bio":[...]}
    offsets là list of [start,end] (JSON array → convert to tuple)
    """
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            offsets = [tuple(o) for o in obj["offsets"]]  # list→tuple
            records.append({
                "text":    obj["text"],
                "tokens":  obj["tokens"],
                "offsets": offsets,
                "bio":     obj["bio"],
            })
    return records


def normalize_aspects(text, aspects):
    """Fix range errors + strip space boundaries."""
    n = len(text); clean = []
    for a in aspects:
        s = max(0, a["start"]); e = min(n, a["end"])
        if s >= e: continue
        raw = text[s:e]; stripped = raw.strip()
        if not stripped: continue
        ns = s + len(raw) - len(raw.lstrip())
        ne = e - len(raw) + len(raw.rstrip())
        clean.append({**a, "start": ns, "end": ne})
    return clean


def build_bio_from_raw(raw_records):
    """Xây BIO từ raw nếu bio/ chưa có."""
    records = []
    for item in raw_records:
        text    = item["text"]
        aspects = normalize_aspects(text, item["aspects"])
        toks, offs = [], []
        for m in TOKEN_RE.finditer(text):
            toks.append(m.group()); offs.append((m.start(), m.end()))
        if not toks: continue
        bio   = ["O"] * len(toks)
        taken = [False] * len(toks)
        for a in sorted(aspects, key=lambda x: (x["start"], -(x["end"] - x["start"]))):
            cs, ce = a["start"], a["end"]
            tag    = f"{a['aspect']}#{a['sentiment']}"
            overlap = [i for i, (ts, te) in enumerate(offs) if not (te <= cs or ts >= ce)]
            if not overlap or any(taken[i] for i in overlap): continue
            bio[overlap[0]] = f"B-{tag}"
            for i in overlap[1:]: bio[i] = f"I-{tag}"
            for i in overlap: taken[i] = True
        records.append({"text": text, "tokens": toks, "offsets": offs, "bio": bio})
    return records


print("=" * 55)
print("CELL 4 — LOAD BIO DATA")
print("=" * 55)

if BIO_DIR.exists() and (BIO_DIR / "train.jsonl").exists():
    print("  bio/ exists → load trực tiếp")
    train_bio = read_bio(BIO_DIR / "train.jsonl")
    dev_bio   = read_bio(BIO_DIR / "dev.jsonl")
    test_bio  = read_bio(BIO_DIR / "test.jsonl")
else:
    print("  bio/ không có → build từ raw...")
    train_bio = build_bio_from_raw(train_raw)
    dev_bio   = build_bio_from_raw(dev_raw)
    test_bio  = build_bio_from_raw(test_raw)

print(f"  train_bio : {len(train_bio):,}")
print(f"  dev_bio   : {len(dev_bio):,}")
print(f"  test_bio  : {len(test_bio):,}")

bio_cnt = Counter(t for r in train_bio for t in r["bio"])
print(f"\n  O        : {bio_cnt['O']:,}")
print(f"  B-* tags : {sum(v for k,v in bio_cnt.items() if k.startswith('B-')):,}")
print(f"  I-* tags : {sum(v for k,v in bio_cnt.items() if k.startswith('I-')):,}")
print(f"  Unique tags : {len({t for r in train_bio for t in r['bio']})}")


# ╔══════════════════════════════════════════════════════════════════════════════
# ║  CELL 5 — VOCAB & DATASET
# ╚══════════════════════════════════════════════════════════════════════════════
print("=" * 55)
print("CELL 5 — BUILD VOCAB")
print("=" * 55)

word_freq = Counter(tok for r in train_bio for tok in r["tokens"])
char_freq = Counter(ch  for r in train_bio for tok in r["tokens"] for ch in tok)
tag_set   = sorted({tag for r in train_bio for tag in r["bio"]})

w2i = {"<PAD>": 0, "<UNK>": 1}
for w in word_freq: w2i[w] = len(w2i)

c2i = {"<PAD>": 0, "<UNK>": 1}
for ch in char_freq: c2i[ch] = len(c2i)

tag2id = {t: i for i, t in enumerate(tag_set)}
id2tag = {v: k for k, v in tag2id.items()}

print(f"  Word vocab : {len(w2i):,}")
print(f"  Char vocab : {len(c2i):,}")
print(f"  Tags       : {len(tag2id)}  (expected ~61)")


class ABSADataset(Dataset):
    def __init__(self, records, w2i, c2i, tag2id, max_char=20):
        self.records = records
        self.w2i = w2i; self.c2i = c2i; self.tag2id = tag2id
        self.max_char = max_char

    def __len__(self): return len(self.records)

    def _enc_word(self, tok):
        ids = [self.c2i.get(ch, 1) for ch in tok[:self.max_char]]
        return ids + [0] * (self.max_char - len(ids))

    def __getitem__(self, idx):
        r = self.records[idx]
        tok_ids  = torch.tensor([self.w2i.get(t, 1)  for t in r["tokens"]], dtype=torch.long)
        char_ids = torch.tensor([self._enc_word(t)    for t in r["tokens"]], dtype=torch.long)
        tag_ids  = torch.tensor([self.tag2id[t]        for t in r["bio"]],   dtype=torch.long)
        return tok_ids, char_ids, tag_ids


def collate_fn(batch):
    toks, chars, tags = zip(*batch)
    lengths  = torch.tensor([len(t) for t in toks])
    tok_pad  = pad_sequence(toks, batch_first=True, padding_value=0)
    tag_pad  = pad_sequence(tags, batch_first=True, padding_value=0)
    B, T     = tok_pad.shape
    char_pad = torch.zeros(B, T, chars[0].shape[-1], dtype=torch.long)
    for i, c in enumerate(chars): char_pad[i, :len(c)] = c
    mask = torch.arange(T).unsqueeze(0) < lengths.unsqueeze(1)
    return tok_pad, char_pad, tag_pad, mask


train_dl = DataLoader(ABSADataset(train_bio, w2i, c2i, tag2id, MAX_CHAR),
                      BATCH, shuffle=True,  collate_fn=collate_fn)
dev_dl   = DataLoader(ABSADataset(dev_bio,   w2i, c2i, tag2id, MAX_CHAR),
                      BATCH, shuffle=False, collate_fn=collate_fn)
test_dl  = DataLoader(ABSADataset(test_bio,  w2i, c2i, tag2id, MAX_CHAR),
                      BATCH, shuffle=False, collate_fn=collate_fn)
print(f"  Train batches : {len(train_dl)}")


# ╔══════════════════════════════════════════════════════════════════════════════
# ║  CELL 6 — MODEL
# ╚══════════════════════════════════════════════════════════════════════════════
def _lse(x, dim=-1):
    m, _ = x.max(dim)
    return m + torch.log(torch.sum(torch.exp(x - m.unsqueeze(dim)), dim))

def _partition(emit, mask, T):
    sc = emit[:, 0]
    for t in range(1, emit.size(1)):
        s_t = _lse(sc.unsqueeze(2) + T.unsqueeze(0) + emit[:, t].unsqueeze(1), 1)
        sc  = torch.where(mask[:, t].unsqueeze(1), s_t, sc)
    return _lse(sc)

def _gold_score(emit, tags, mask, T):
    sc = emit[:, 0].gather(1, tags[:, 0:1]).squeeze(1)
    for t in range(1, emit.size(1)):
        e  = emit[:, t].gather(1, tags[:, t:t+1]).squeeze(1)
        tr = T[tags[:, t-1], tags[:, t]]
        sc = torch.where(mask[:, t], sc + tr + e, sc)
    return sc

class CRF(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.T = nn.Parameter(torch.empty(n, n))
        nn.init.uniform_(self.T, -0.1, 0.1)

    def forward(self, emit, tags, mask):
        return -(_gold_score(emit, tags, mask, self.T) - _partition(emit, mask, self.T)).mean()

    @torch.no_grad()
    def decode(self, emit, mask):
        B, S, C = emit.shape; sc = emit[:, 0]; bps = []
        for t in range(1, S):
            s_t, idx = (sc.unsqueeze(2) + self.T.unsqueeze(0)).max(1)
            s_t = s_t + emit[:, t]
            sc  = torch.where(mask[:, t].unsqueeze(1), s_t, sc)
            bps.append(idx)
        _, best = sc.max(1); paths = []
        for b in range(B):
            L = int(mask[b].sum()); last = best[b].item(); p = [last]
            for bp in reversed(bps[:L-1]):
                last = bp[b][last].item(); p.append(last)
            p.reverse(); p += [0] * (S - L); paths.append(p)
        return torch.tensor(paths, dtype=torch.long, device=emit.device)

class CharCNN(nn.Module):
    def __init__(self, c_vocab, c_emb=50, c_out=50, kernels=(3,4,5), drop=0.3):
        super().__init__()
        self.emb   = nn.Embedding(c_vocab, c_emb, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(c_emb, c_out, k, padding=k//2) for k in kernels])
        self.drop  = nn.Dropout(drop)
        self.out_dim = c_out * len(kernels)
    def forward(self, char_ids):
        B, T, C = char_ids.shape
        x = self.drop(self.emb(char_ids.view(B*T, C))).transpose(1, 2)
        return torch.cat([torch.relu(conv(x)).max(2).values for conv in self.convs], 1).view(B, T, -1)

class CharBiLSTMCRF(nn.Module):
    def __init__(self, w_vocab, c_vocab, n_tags,
                 emb=200, c_emb=50, c_out=50, kernels=(3,4,5),
                 hidden=256, layers=2, drop=0.4):
        super().__init__()
        self.word_emb = nn.Embedding(w_vocab, emb, padding_idx=0)
        self.char_cnn = CharCNN(c_vocab, c_emb, c_out, kernels, drop)
        self.drop     = nn.Dropout(drop)
        self.lstm     = nn.LSTM(emb + self.char_cnn.out_dim, hidden, layers,
                                batch_first=True, bidirectional=True,
                                dropout=drop if layers > 1 else 0.0)
        self.proj     = nn.Linear(2*hidden, n_tags)
        self.crf      = CRF(n_tags)
    def _emit(self, tok, char, mask):
        x = torch.cat([self.drop(self.word_emb(tok)), self.drop(self.char_cnn(char))], -1)
        out, _ = self.lstm(self.drop(x))
        return self.proj(self.drop(out))
    def forward(self, tok, char, tags, mask):
        return self.crf(self._emit(tok, char, mask), tags, mask)
    @torch.no_grad()
    def decode(self, tok, char, mask):
        return self.crf.decode(self._emit(tok, char, mask), mask)


MODEL_CFG = dict(emb=200, c_emb=50, c_out=50, kernels=(3,4,5), hidden=256, layers=2, drop=0.4)
model = CharBiLSTMCRF(w_vocab=len(w2i), c_vocab=len(c2i), n_tags=len(tag2id), **MODEL_CFG).to(DEVICE)
print(f"Model params : {sum(p.numel() for p in model.parameters()):,}")


# ╔══════════════════════════════════════════════════════════════════════════════
# ║  CELL 7 — SPAN-LEVEL F1 HELPER
# ╚══════════════════════════════════════════════════════════════════════════════
def bio_to_spans(bio, offsets):
    """offsets: list of (start, end) tuples."""
    spans = []; active = s = e = None
    for i, tag in enumerate(bio):
        if tag.startswith("B-"):
            if active: spans.append((offsets[s][0], offsets[e][1], active))
            active = tag[2:]; s = e = i
        elif tag.startswith("I-") and active == tag[2:]:
            e = i
        else:
            if active: spans.append((offsets[s][0], offsets[e][1], active))
            active = None
            if tag.startswith("I-"):
                active = tag[2:]; s = e = i
    if active: spans.append((offsets[s][0], offsets[e][1], active))
    return spans


def eval_f1(model, bio_records, batch_size=64):
    model.eval()
    tp = fp = fn = 0
    ds     = ABSADataset(bio_records, w2i, c2i, tag2id, MAX_CHAR)
    loader = DataLoader(ds, batch_size, shuffle=False, collate_fn=collate_fn)
    all_pred, all_gold, all_offs = [], [], [r["offsets"] for r in bio_records]
    with torch.no_grad():
        for tok, char, tags, mask in loader:
            tok, char, tags, mask = tok.to(DEVICE), char.to(DEVICE), tags.to(DEVICE), mask.to(DEVICE)
            pred_ids = model.decode(tok, char, mask)
            for b in range(tok.size(0)):
                L = int(mask[b].sum())
                all_pred.append([id2tag[pred_ids[b][j].item()] for j in range(L)])
                all_gold.append([id2tag[tags[b][j].item()]     for j in range(L)])
    for pb, gb, offs in zip(all_pred, all_gold, all_offs):
        ps = set(bio_to_spans(pb, offs)); gs = set(bio_to_spans(gb, offs))
        tp += len(ps & gs); fp += len(ps - gs); fn += len(gs - ps)
    p  = tp/(tp+fp) if (tp+fp) > 0 else 0
    r  = tp/(tp+fn) if (tp+fn) > 0 else 0
    f1 = 2*p*r/(p+r) if (p+r) > 0 else 0
    return p, r, f1


# ╔══════════════════════════════════════════════════════════════════════════════
# ║  CELL 8 — TRAINING
# ╚══════════════════════════════════════════════════════════════════════════════
EPOCHS   = 30
LR       = 1e-3
PATIENCE = 4
CKPT     = OUTPUT_DIR / "best.pt"

optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="max", factor=0.5, patience=2, verbose=True)

best_f1 = 0.0; best_ep = 0; no_improve = 0

print("=" * 55)
print("CELL 8 — TRAINING")
print("=" * 55)
print(f"  Epochs={EPOCHS}  LR={LR}  Patience={PATIENCE}  Batch={BATCH}")
print()

for ep in range(1, EPOCHS + 1):
    model.train(); total_loss = 0
    for tok, char, tags, mask in train_dl:
        tok, char, tags, mask = tok.to(DEVICE), char.to(DEVICE), tags.to(DEVICE), mask.to(DEVICE)
        optimizer.zero_grad()
        loss = model(tok, char, tags, mask)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        total_loss += loss.item()

    p, r, f1 = eval_f1(model, dev_bio)
    scheduler.step(f1)
    flag = ""
    if f1 > best_f1:
        best_f1 = f1; best_ep = ep; no_improve = 0; flag = "  ← best"
        torch.save({"epoch": ep, "model_state": model.state_dict(),
                    "word_w2i": w2i, "char_c2i": c2i, "tag2id": tag2id,
                    "cfg": {**MODEL_CFG, "max_char_len": MAX_CHAR}}, CKPT)
    else:
        no_improve += 1

    print(f"  Ep {ep:02d}  loss={total_loss/len(train_dl):.4f}  "
          f"dev P={p:.4f} R={r:.4f} F1={f1:.4f}{flag}")
    if no_improve >= PATIENCE:
        print(f"\n  Early stop ep {ep}  (best ep {best_ep})")
        break

print(f"\n  Best Dev F1 : {best_f1:.4f}  (epoch {best_ep})")


# ╔══════════════════════════════════════════════════════════════════════════════
# ║  CELL 9 — EVALUATE TEST SET
# ╚══════════════════════════════════════════════════════════════════════════════
print("=" * 55)
print("CELL 9 — TEST EVALUATION")
print("=" * 55)

ckpt = torch.load(CKPT, map_location=DEVICE, weights_only=False)
model.load_state_dict(ckpt["model_state"]); model.eval()

p, r, f1 = eval_f1(model, test_bio)
print(f"\n  Test  P={p:.4f}  R={r:.4f}  F1={f1:.4f}")

# Per-aspect
asp_tp = defaultdict(int); asp_fp = defaultdict(int); asp_fn = defaultdict(int)
ds = ABSADataset(test_bio, w2i, c2i, tag2id, MAX_CHAR)
loader = DataLoader(ds, BATCH, shuffle=False, collate_fn=collate_fn)
all_pred, all_gold = [], []
with torch.no_grad():
    for tok, char, tags, mask in loader:
        tok, char, tags, mask = tok.to(DEVICE), char.to(DEVICE), tags.to(DEVICE), mask.to(DEVICE)
        pred_ids = model.decode(tok, char, mask)
        for b in range(tok.size(0)):
            L = int(mask[b].sum())
            all_pred.append([id2tag[pred_ids[b][j].item()] for j in range(L)])
            all_gold.append([id2tag[tags[b][j].item()]     for j in range(L)])

for pb, gb, rec in zip(all_pred, all_gold, test_bio):
    offs = rec["offsets"]
    ps = set(bio_to_spans(pb, offs)); gs = set(bio_to_spans(gb, offs))
    for s, e, lab in ps:
        asp = lab.split("#")[0]
        (asp_tp if (s,e,lab) in gs else asp_fp)[asp] += 1
    for s, e, lab in gs:
        if (s,e,lab) not in ps: asp_fn[lab.split("#")[0]] += 1

print(f"\n  {'Aspect':<14} {'P':>6} {'R':>6} {'F1':>6}")
print("  " + "-"*36)
for asp in ASPECTS:
    tp = asp_tp[asp]; fp_ = asp_fp[asp]; fn_ = asp_fn[asp]
    pp = tp/(tp+fp_) if (tp+fp_)>0 else 0
    rr = tp/(tp+fn_) if (tp+fn_)>0 else 0
    ff = 2*pp*rr/(pp+rr) if (pp+rr)>0 else 0
    print(f"  {asp:<14} {pp:>6.3f} {rr:>6.3f} {ff:>6.3f}")


# ╔══════════════════════════════════════════════════════════════════════════════
# ║  CELL 10 — INFERENCE DEMO
# ╚══════════════════════════════════════════════════════════════════════════════
def predict(text):
    model.eval()
    text = unicodedata.normalize("NFC", text.lower())
    toks, offs = [], []
    for m in TOKEN_RE.finditer(text):
        toks.append(m.group()); offs.append((m.start(), m.end()))
    if not toks: return []
    tok_ids  = torch.tensor([[w2i.get(t, 1) for t in toks]], dtype=torch.long,  device=DEVICE)
    char_ids = torch.tensor([[[c2i.get(ch,1) for ch in t[:MAX_CHAR]] + [0]*(MAX_CHAR-len(t[:MAX_CHAR]))
                               for t in toks]], dtype=torch.long, device=DEVICE)
    mask     = torch.ones(1, len(toks), dtype=torch.bool, device=DEVICE)
    with torch.no_grad():
        pred_ids = model.decode(tok_ids, char_ids, mask)[0].cpu().tolist()
    bio = [id2tag[pred_ids[j]] for j in range(len(toks))]
    results = []
    for s, e, lab in bio_to_spans(bio, offs):
        raw = text[s:e]; stripped = raw.strip()
        if not stripped: continue
        ns = s + len(raw) - len(raw.lstrip())
        ne = e - len(raw) + len(raw.rstrip())
        asp, sent = lab.split("#", 1)
        results.append({"span": text[ns:ne], "start": ns, "end": ne,
                        "aspect": asp, "sentiment": sent})
    return results


print("=" * 55)
print("CELL 10 — INFERENCE DEMO")
print("=" * 55)

ICON = {"positive": "(+)", "negative": "(−)", "neutral": "(~)"}
demos = [
    "Pin trâu nhưng camera không nét lắm",
    "Màn hình đẹp, thiết kế sang trọng, giá hơi cao",
    "Hiệu năng mạnh, chạy mượt mà, pin tốt",
    "Dịch vụ hậu mãi kém, bộ nhớ trong ít",
    "Máy bình thường, không có gì đặc biệt",
]
for text in demos:
    preds = predict(text)
    print(f"\n  Input: {text}")
    if not preds: print("  → (no aspects detected)")
    for p in preds:
        print(f"  → [{p['span']}]  {p['aspect']}  {ICON.get(p['sentiment'],'?')} {p['sentiment']}")
