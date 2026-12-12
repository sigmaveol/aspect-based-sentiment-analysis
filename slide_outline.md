# SLIDE OUTLINE — ABSA Span Extraction (Midterm Report)
# UIT Mobile Reviews | Word Emb + Char CNN + BiLSTM + CRF

---

## SLIDE 1 — TRANG BÌA
- Tiêu đề: **Aspect-Based Sentiment Analysis trên tập dữ liệu UIT Mobile Reviews**
- Tên nhóm / MSSV
- Môn học: Natural Language Processing (504045)
- Ngày báo cáo

---

## SLIDE 2 — NỘI DUNG BÁO CÁO (Agenda)
1. Giới thiệu bài toán
2. Dataset & EDA
3. Pipeline tổng quan
4. Kiến trúc mô hình
5. Kết quả thực nghiệm
6. Phân tích lỗi
7. Demo ứng dụng
8. Kết luận & Hướng phát triển

---

## SLIDE 3 — GIỚI THIỆU BÀI TOÁN
**Aspect-Based Sentiment Analysis (ABSA) — Span Extraction**

- INPUT  : Câu đánh giá sản phẩm tiếng Việt
- OUTPUT : Danh sách (aspect_span, aspect_category, sentiment)

Ví dụ:
```
Input : "Pin trâu nhưng màn hình xấu"
Output:
  → [Pin]       battery   (+) positive
  → [màn hình]  screen    (−) negative
```

- Khác ABSA thông thường: trích xuất cả **vị trí span** (start, end)
- Khó hơn vì: span dài, đa nghĩa, imbalance

---

## SLIDE 4 — DATASET: UIT MOBILE REVIEWS

| Tập   | Số câu | Số aspects |
|-------|--------|------------|
| Train | 7,785  | ~24,750    |
| Dev   | 1,112  | ~3,540     |
| Test  | 2,225  | ~7,080     |

- **10 aspect categories**: general, performance, battery, features, camera, ser&acc, design, price, screen, storage
- **3 sentiments**: positive (61.4%), negative (32.3%), neutral (6.3%)
- Format: `{"text": "...", "labels": [[start, end, "ASPECT#SENTIMENT"], ...]}`

---

## SLIDE 5 — EDA: PHÂN BỐ DỮ LIỆU

**[Biểu đồ 1 — Sentiment distribution]**
- Bar chart: positive >> negative >> neutral
- Nhận xét: Label imbalance nghiêm trọng

**[Biểu đồ 2 — Aspect distribution]**
- general (22.8%) → storage (0.4%)
- Nhận xét: Long-tail distribution

**[Biểu đồ 3 — Span length]**
- Avg 31.5 chars/span | min 1 | max >100
- 281 spans ≤ 4 chars, 816 spans > 100 chars

---

## SLIDE 6 — DATA ISSUES & XỬ LÝ

| Vấn đề | Số lượng | Xử lý |
|--------|----------|-------|
| Range errors (end > len) | 122 | clip end = min(end, len) |
| Leading space spans | 802 (3.2%) | strip() + remap index |
| Trailing space spans | 131 (0.5%) | strip() + remap index |
| Duplicate texts | 4 | remove 2 có conflict |

**Nguyên tắc bắt buộc**: Không sửa text → chỉ remap span index

---

## SLIDE 7 — PIPELINE TỔNG QUAN

```
Raw Data (data/mobile/)
    ↓  STEP 1: EDA + thống kê
    ↓  STEP 2: BIO Tagging Pipeline
    ↓          Tokenize → char span → BIO label
    ↓  (bio/mobile/)
    ↓  STEP 3+4: Modeling + Training
    ↓            Word Emb + Char CNN + BiLSTM + CRF
    ↓  (outputs/mobile/best.pt)
    ↓  STEP 5: Span Validation
    ↓  STEP 6: Error Analysis
    ↓  STEP 7: Final Output + Demo App
```

---

## SLIDE 8 — BIO TAGGING

**Chuyển span → sequence label:**

```
Text   : "Pin trâu nhưng màn hình xấu"
Tokens : [Pin] [trâu] [nhưng] [màn] [hình] [xấu]
BIO    : [B-battery#positive]
         [I-battery#positive]
         [O]
         [B-screen#negative]
         [I-screen#negative]
         [O]
```

- **61 tags tổng** = 10 aspects × 3 sentiments × 2 (B/I) + 1 (O)
- Tokenizer: `r'\w+|[^\w\s]'` — giữ Unicode tiếng Việt
- Overlap handling: span dài hơn / bắt đầu sớm hơn được ưu tiên

---

## SLIDE 9 — KIẾN TRÚC MÔ HÌNH

```
         [Char CNN]        [Word Embedding]
              ↓                   ↓
         [char features]   [word features]
              └──────────┬──────────┘
                    [Concat]
                         ↓
                    [BiLSTM]
                    (2 layers, 512 hidden)
                         ↓
                  [Linear Layer]
                         ↓
                     [CRF Layer]
                         ↓
                   BIO sequence
```

**Char CNN**: Embedding(50) + Conv1d kernels [3,4,5] → 150d
**Word Emb**: 200d (trained from scratch)
**BiLSTM**: hidden=256 × 2 directions = 512
**Total params**: 2,756,548

---

## SLIDE 10 — TRAINING

| Hyperparameter | Giá trị |
|----------------|---------|
| Optimizer | AdamW (lr=1e-3, wd=1e-4) |
| Scheduler | ReduceLROnPlateau (factor=0.5) |
| Batch size | 32 |
| Early stopping | patience=3 |
| Best epoch | 20 (stopped ep 23) |
| Loss | CRF Negative Log-Likelihood |

**[Biểu đồ training curve]**
- Trục X: Epoch | Trục Y: Dev F1
- Highlight: best epoch 20, early stop ep 23

---

## SLIDE 11 — KẾT QUẢ (Span-level F1)

**Metric: Exact match (start, end, aspect, sentiment)**

| Split | Precision | Recall | F1 |
|-------|-----------|--------|----|
| Dev   | 0.5922 | 0.5597 | **0.5755** |
| Test  | 0.5979 | 0.5727 | **0.5850** |

**Per-aspect Test F1:**

| Top | F1 | | Bottom | F1 |
|-----|----|-|--------|-----|
| camera | 0.655 | | features | 0.522 |
| battery | 0.646 | | storage | 0.453 |
| general | 0.618 | | price | **0.350** |

---

## SLIDE 12 — PHÂN TÍCH LỖI

**Phân loại lỗi (so sánh pred ↔ gold bằng IoU ≥ 0.5):**

| Loại lỗi | Mô tả | Nguyên nhân |
|----------|-------|-------------|
| BOUNDARY_ERROR | Đúng aspect+sent, sai boundary | BiLSTM chưa capture ranh giới B/I rõ |
| SENTIMENT_ERROR | Đúng span+aspect, sai sentiment | Negation ("không", "chưa") khó capture |
| MISSING (FN) | Gold span không được predict | Rare aspects ít data |
| SPURIOUS (FP) | Predict thừa | Over-predict majority class |

**Ví dụ lỗi:**
```
Gold: [màn hình đẹp sắc nét]  screen#positive
Pred: [màn hình đẹp]          screen#positive  ← boundary error
```

---

## SLIDE 13 — DEMO ỨNG DỤNG

**[Screenshot app.py — Streamlit UI]**

- Framework: Streamlit (Python)
- Load model từ checkpoint `outputs/mobile/best.pt`
- Input: câu tiếng Việt bất kỳ
- Output: highlight span + aspect card + sentiment chip

```bash
streamlit run app.py
```

**[Demo live hoặc screenshot]**

---

## SLIDE 14 — KẾT LUẬN

**Đã thực hiện:**
- ✓ Pipeline hoàn chỉnh STEP 1–7
- ✓ Xử lý đúng span index (không phá vỡ char offset)
- ✓ BIO tagging 61 classes, tokenizer giữ Unicode Vietnamese
- ✓ Train CharBiLSTMCRF → Test F1 = **0.585**
- ✓ Span validation + Error analysis đầy đủ
- ✓ Streamlit demo app

**Hạn chế:**
- Label imbalance (neutral 6.3%, storage 0.4%)
- Boundary errors với multi-word span
- Không dùng pretrained embeddings

---

## SLIDE 15 — HƯỚNG PHÁT TRIỂN

| Ưu tiên | Cải tiến | Tác động dự kiến |
|---------|----------|-----------------|
| 🔴 Cao | Class-weighted loss (×3 neutral) | +2–3 F1 |
| 🔴 Cao | normalize_span() post-process | giảm boundary error |
| 🟡 TB | FastText vi pretrained (300d) | +3–5 F1 |
| 🟡 TB | Augment minority aspects | +F1 trên price/storage |
| 🟢 Thấp | PhoBERT encoder | F1 > 0.70 |
| 🟢 Thấp | Span classifier head | tránh BIO error cascade |

---

## SLIDE 16 — TÀI LIỆU THAM KHẢO

1. Nguyen et al. (2021). *UIT-ViSD4SA: A Vietnamese Dataset for Aspect-Based Sentiment Analysis*
2. Lample et al. (2016). *Neural Architectures for Named Entity Recognition* — BiLSTM-CRF
3. Ma & Hovy (2016). *End-to-end Sequence Labeling via Bi-directional LSTM-CNNs-CRF*
4. Dinh et al. (2021). *PhoBERT: Pre-trained language models for Vietnamese*
5. Pontiki et al. (2014). *SemEval-2014 Task 4: Aspect Based Sentiment Analysis*

---
# GỢI Ý THIẾT KẾ SLIDE
# - Font: Inter hoặc Roboto (sans-serif)
# - Màu chủ: #4361EE (xanh dương) + #F8F9FA (nền sáng)
# - Code blocks: nền tối #1a1a2e, font monospace
# - Tổng số slide: 16 (~20–25 phút báo cáo)
# - Mỗi slide: tối đa 5–6 bullet points
