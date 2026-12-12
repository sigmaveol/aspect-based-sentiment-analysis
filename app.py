import json
import re
import unicodedata
from pathlib import Path

import streamlit as st
import torch
import torch.nn as nn

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ABSA — Aspect Sentiment",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&display=swap');

  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

  /* Background */
  .stApp { background: #f8f9fa; }

  /* Hide streamlit branding */
  #MainMenu, footer, header { visibility: hidden; }

  /* ── Header ── */
  .app-header {
    background: #ffffff;
    border-bottom: 1px solid #e9ecef;
    padding: 1.2rem 2rem;
    margin: -1rem -1rem 1.5rem -1rem;
    display: flex;
    align-items: center;
    gap: 0.75rem;
  }
  .app-header h1 {
    font-size: 1.35rem;
    font-weight: 600;
    color: #1a1a2e;
    margin: 0;
  }
  .app-header span { font-size: 1.5rem; }
  .badge {
    background: #f0f4ff;
    color: #4361ee;
    font-size: 0.72rem;
    font-weight: 500;
    padding: 0.2rem 0.6rem;
    border-radius: 20px;
    letter-spacing: 0.02em;
  }

  /* ── Card ── */
  .card {
    background: #ffffff;
    border: 1px solid #e9ecef;
    border-radius: 12px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1rem;
    box-shadow: 0 1px 3px rgba(0,0,0,.04);
  }
  .card-title {
    font-size: 0.8rem;
    font-weight: 600;
    color: #6c757d;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 0.75rem;
  }

  /* ── Sentiment chips ── */
  .chip {
    display: inline-block;
    padding: 0.22rem 0.65rem;
    border-radius: 20px;
    font-size: 0.78rem;
    font-weight: 500;
    margin-right: 0.3rem;
  }
  .chip-pos  { background: #d1fae5; color: #065f46; }
  .chip-neg  { background: #fee2e2; color: #991b1b; }
  .chip-neu  { background: #f3f4f6; color: #374151; }

  /* ── Aspect tag ── */
  .asp-tag {
    display: inline-block;
    padding: 0.18rem 0.55rem;
    background: #f0f4ff;
    color: #3451b2;
    border-radius: 6px;
    font-size: 0.78rem;
    font-weight: 500;
    margin-right: 0.4rem;
  }

  /* ── Result row ── */
  .result-row {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    padding: 0.65rem 0;
    border-bottom: 1px solid #f1f3f5;
  }
  .result-row:last-child { border-bottom: none; }
  .result-span {
    font-size: 0.95rem;
    font-weight: 500;
    color: #1a1a2e;
    flex: 1;
  }
  .result-idx {
    font-size: 0.75rem;
    color: #adb5bd;
    font-family: monospace;
    white-space: nowrap;
  }

  /* ── Highlighted text ── */
  .highlight-box {
    background: #ffffff;
    border: 1px solid #e9ecef;
    border-radius: 12px;
    padding: 1rem 1.25rem;
    font-size: 1rem;
    line-height: 1.9;
    color: #212529;
  }
  .hl-pos  { background: #d1fae5; border-radius: 4px; padding: 1px 4px; }
  .hl-neg  { background: #fee2e2; border-radius: 4px; padding: 1px 4px; }
  .hl-neu  { background: #fef9c3; border-radius: 4px; padding: 1px 4px; }

  /* ── Sidebar ── */
  section[data-testid="stSidebar"] {
    background: #ffffff;
    border-right: 1px solid #e9ecef;
  }
  .sidebar-section {
    margin-bottom: 1.25rem;
  }
  .sidebar-label {
    font-size: 0.72rem;
    font-weight: 600;
    color: #9ca3af;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 0.4rem;
  }
  .sidebar-value {
    font-size: 0.88rem;
    color: #374151;
    font-weight: 400;
  }
  .metric-row {
    display: flex;
    justify-content: space-between;
    padding: 0.3rem 0;
    border-bottom: 1px solid #f3f4f6;
    font-size: 0.85rem;
  }
  .metric-row:last-child { border-bottom: none; }
  .metric-key { color: #6b7280; }
  .metric-val { font-weight: 500; color: #111827; }

  /* ── Empty state ── */
  .empty-state {
    text-align: center;
    padding: 3rem 1rem;
    color: #9ca3af;
    font-size: 0.92rem;
  }
  .empty-state .icon { font-size: 2.5rem; margin-bottom: 0.5rem; }

  /* Streamlit button override */
  .stButton > button {
    background: #4361ee;
    color: white;
    border: none;
    border-radius: 8px;
    padding: 0.5rem 1.5rem;
    font-weight: 500;
    font-size: 0.9rem;
    transition: background 0.15s;
  }
  .stButton > button:hover { background: #3451b2; color: white; }
  .stTextArea textarea {
    border-radius: 10px;
    border: 1px solid #dee2e6;
    font-size: 0.95rem;
  }
</style>
""", unsafe_allow_html=True)

# ── Model loading ─────────────────────────────────────────────────────────────
CKPT     = Path("outputs/mobile/best.pt")
DEVICE   = "cuda" if torch.cuda.is_available() else "cpu"
TOKEN_RE = re.compile(r"\w+|[^\w\s]")

SENTIMENT_COLOR = {"positive": "pos", "negative": "neg", "neutral": "neu"}
SENTIMENT_LABEL = {"positive": "(+)", "negative": "(−)", "neutral": "(~)"}
ASPECTS = ["general", "performance", "battery", "features", "camera",
           "ser&acc", "design", "price", "screen", "storage"]

# ── Architecture (minimal copy) ───────────────────────────────────────────────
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
    def forward(self, emit, tags, mask):
        return -(_gold_score(emit, tags, mask, self.T) - _partition(emit, mask, self.T)).mean()
    @torch.no_grad()
    def decode(self, emit, mask):
        B, S, C = emit.shape
        sc = emit[:, 0]; bps = []
        for t in range(1, S):
            s_t, idx = (sc.unsqueeze(2) + self.T.unsqueeze(0)).max(1)
            s_t = s_t + emit[:, t]
            sc  = torch.where(mask[:, t].unsqueeze(1), s_t, sc)
            bps.append(idx)
        _, best = sc.max(1)
        paths = []
        for b in range(B):
            L = int(mask[b].sum()); last = best[b].item(); p = [last]
            for bp in reversed(bps[:L-1]):
                last = bp[b][last].item(); p.append(last)
            p.reverse(); p += [0] * (S - L)
            paths.append(p)
        return torch.tensor(paths, dtype=torch.long, device=emit.device)

class CharCNN(nn.Module):
    def __init__(self, vocab, emb, out, kernels, drop=0.3):
        super().__init__()
        self.emb   = nn.Embedding(vocab, emb, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(emb, out, k, padding=k//2) for k in kernels])
        self.drop  = nn.Dropout(drop)
        self.out_dim = out * len(kernels)
    def forward(self, char_ids):
        B, T, C = char_ids.shape
        x = self.drop(self.emb(char_ids.view(B*T, C))).transpose(1, 2)
        return torch.cat([torch.relu(conv(x)).max(2).values for conv in self.convs], 1).view(B, T, -1)

class CharBiLSTMCRF(nn.Module):
    def __init__(self, w_vocab, c_vocab, n_tags, emb, c_emb, c_out, kernels, hidden, layers, drop, **kw):
        super().__init__()
        self.word_emb = nn.Embedding(w_vocab, emb, padding_idx=0)
        self.char_cnn = CharCNN(c_vocab, c_emb, c_out, kernels, drop)
        self.drop     = nn.Dropout(drop)
        self.lstm     = nn.LSTM(emb + self.char_cnn.out_dim, hidden, layers,
                                batch_first=True, bidirectional=True,
                                dropout=drop if layers > 1 else 0.0)
        self.proj     = nn.Linear(2 * hidden, n_tags)
        self.crf      = CRF(n_tags)
    def _emit(self, tok, char, mask):
        x = torch.cat([self.drop(self.word_emb(tok)), self.drop(self.char_cnn(char))], -1)
        out, _ = self.lstm(self.drop(x))
        return self.proj(self.drop(out))
    @torch.no_grad()
    def decode(self, tok, char, mask):
        return self.crf.decode(self._emit(tok, char, mask), mask)

# ── Load model (cached) ───────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Đang tải mô hình...")
def load_model():
    ckpt   = torch.load(CKPT, map_location=DEVICE, weights_only=False)
    w2i    = ckpt["word_w2i"]
    c2i    = ckpt["char_c2i"]
    tag2id = ckpt["tag2id"]
    id2tag = {v: k for k, v in tag2id.items()}
    cfg    = ckpt["cfg"]
    m = CharBiLSTMCRF(w_vocab=len(w2i), c_vocab=len(c2i), n_tags=len(tag2id), **cfg).to(DEVICE)
    m.load_state_dict(ckpt["model_state"])
    m.eval()
    return m, w2i, c2i, id2tag, cfg, ckpt["epoch"]

# ── Inference helpers ─────────────────────────────────────────────────────────
def tokenize(text, max_char):
    toks, offs = [], []
    for match in TOKEN_RE.finditer(text):
        toks.append(match.group()); offs.append((match.start(), match.end()))
    return toks, offs

def encode_word(tok, c2i, max_char):
    ids = [c2i.get(ch, 1) for ch in tok[:max_char]]
    return ids + [0] * (max_char - len(ids))

def bio_to_spans(bio, offsets):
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

def predict(text, model, w2i, c2i, id2tag, max_char):
    text = unicodedata.normalize("NFC", text.lower())
    toks, offs = tokenize(text, max_char)
    if not toks: return []
    tok_ids  = torch.tensor([[w2i.get(t, 1) for t in toks]], dtype=torch.long,  device=DEVICE)
    char_ids = torch.tensor([[encode_word(t, c2i, max_char) for t in toks]], dtype=torch.long, device=DEVICE)
    mask     = torch.ones(1, len(toks), dtype=torch.bool, device=DEVICE)
    pred_ids = model.decode(tok_ids, char_ids, mask)[0].cpu().tolist()
    bio      = [id2tag[pred_ids[j]] for j in range(len(toks))]
    results  = []
    for s, e, lab in bio_to_spans(bio, offs):
        raw = text[s:e]; stripped = raw.strip()
        if not stripped: continue
        ns = s + len(raw) - len(raw.lstrip())
        ne = e - len(raw) + len(raw.rstrip())
        asp, sent = lab.split("#", 1)
        results.append({"span": text[ns:ne], "start": ns, "end": ne,
                        "aspect": asp, "sentiment": sent})
    return results

def highlight_text(text, preds):
    """Wrap predicted spans with colored HTML marks."""
    events = []
    for p in preds:
        cls = f"hl-{SENTIMENT_COLOR[p['sentiment']]}"
        events.append((p["start"], "open",  cls, p))
        events.append((p["end"],   "close", cls, p))
    events.sort(key=lambda x: (x[0], 0 if x[1] == "close" else 1))
    html = ""
    prev = 0
    for pos, kind, cls, p in events:
        chunk = text[prev:pos]
        html += chunk.replace("<", "&lt;").replace(">", "&gt;")
        if kind == "open":
            title = f'{p["aspect"]} · {p["sentiment"]}'
            html += f'<mark class="{cls}" title="{title}">'
        else:
            html += "</mark>"
        prev = pos
    html += text[prev:].replace("<", "&lt;").replace(">", "&gt;")
    return html

# ── Layout ────────────────────────────────────────────────────────────────────

# Header
st.markdown("""
<div class="app-header">
  <span>🔍</span>
  <h1>Aspect-Based Sentiment Analysis</h1>
  <span class="badge">Vietnamese Mobile Reviews</span>
</div>
""", unsafe_allow_html=True)

# Load model
if not CKPT.exists():
    st.error("Không tìm thấy checkpoint `outputs/mobile/best.pt`. Hãy train model trước (STEP 3–4).")
    st.stop()

model, w2i, c2i, id2tag, cfg, best_epoch = load_model()
max_char = cfg["max_char_len"]

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### Thông tin mô hình")

    st.markdown(f"""
    <div class="sidebar-section">
      <div class="sidebar-label">Architecture</div>
      <div class="sidebar-value">Word Emb + Char CNN + BiLSTM + CRF</div>
    </div>
    <div class="sidebar-section">
      <div class="metric-row"><span class="metric-key">Best epoch</span><span class="metric-val">{best_epoch}</span></div>
      <div class="metric-row"><span class="metric-key">Word vocab</span><span class="metric-val">{len(w2i):,}</span></div>
      <div class="metric-row"><span class="metric-key">Char vocab</span><span class="metric-val">{len(c2i):,}</span></div>
      <div class="metric-row"><span class="metric-key">Tags</span><span class="metric-val">{len(id2tag)}</span></div>
      <div class="metric-row"><span class="metric-key">Device</span><span class="metric-val">{DEVICE.upper()}</span></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### Kết quả Test set")
    st.markdown("""
    <div class="metric-row"><span class="metric-key">Precision</span><span class="metric-val">0.5979</span></div>
    <div class="metric-row"><span class="metric-key">Recall</span><span class="metric-val">0.5727</span></div>
    <div class="metric-row"><span class="metric-key">F1-score</span><span class="metric-val" style="color:#4361ee">0.5850</span></div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### Aspect categories")
    for asp in ASPECTS:
        st.markdown(f'<span class="asp-tag">{asp}</span>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### Câu ví dụ")
    examples = [
        "Pin trâu nhưng camera không nét lắm",
        "Màn hình đẹp, thiết kế sang trọng, giá hơi cao",
        "Hiệu năng mạnh, chạy mượt mà, pin tốt",
        "Dịch vụ hậu mãi kém, bộ nhớ trong ít",
    ]
    for ex in examples:
        if st.button(ex, key=f"ex_{ex[:20]}", use_container_width=True):
            st.session_state["input_text"] = ex

# ── Main content ──────────────────────────────────────────────────────────────
col_in, col_out = st.columns([1, 1], gap="large")

with col_in:
    st.markdown('<div class="card-title">Nhập văn bản</div>', unsafe_allow_html=True)
    text_input = st.text_area(
        label="",
        value=st.session_state.get("input_text", ""),
        placeholder="Nhập câu đánh giá sản phẩm bằng tiếng Việt...",
        height=160,
        key="text_area",
        label_visibility="collapsed",
    )
    run_btn = st.button("Phân tích", use_container_width=True)

with col_out:
    st.markdown('<div class="card-title">Kết quả dự đoán</div>', unsafe_allow_html=True)

    if run_btn and text_input.strip():
        preds = predict(text_input.strip(), model, w2i, c2i, id2tag, max_char)

        if not preds:
            st.markdown("""
            <div class="empty-state">
              <div class="icon">🤷</div>
              Không phát hiện aspect nào trong văn bản này.
            </div>""", unsafe_allow_html=True)
        else:
            # Highlighted text
            hl = highlight_text(text_input.strip().lower(), preds)
            st.markdown(f'<div class="highlight-box">{hl}</div>', unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)

            # Result rows
            rows_html = ""
            for p in preds:
                cls   = SENTIMENT_COLOR[p["sentiment"]]
                label = SENTIMENT_LABEL[p["sentiment"]]
                rows_html += f"""
                <div class="result-row">
                  <span class="result-span">{p['span']}</span>
                  <span class="asp-tag">{p['aspect']}</span>
                  <span class="chip chip-{cls}">{label} {p['sentiment']}</span>
                  <span class="result-idx">({p['start']},{p['end']})</span>
                </div>"""
            st.markdown(f'<div class="card">{rows_html}</div>', unsafe_allow_html=True)

    elif run_btn:
        st.warning("Vui lòng nhập văn bản trước khi phân tích.")
    else:
        st.markdown("""
        <div class="empty-state">
          <div class="icon">✍️</div>
          Nhập câu đánh giá và nhấn <strong>Phân tích</strong><br>để xem kết quả.
        </div>""", unsafe_allow_html=True)
