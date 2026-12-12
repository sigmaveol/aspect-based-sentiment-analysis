# MODELING RULES (ABSA_SPAN - CNN + BiLSTM + CRF)

## 1. Core Principle

- Model = CNN (char) + BiLSTM (context) + CRF (decode)
- Bài toán phải chuyển về sequence labeling (BIO tagging)
- Data đúng > Model mạnh

---

## 2. Input Representation

### Bắt buộc dùng BIO tagging

- B-ASP: bắt đầu aspect
- I-ASP: bên trong aspect
- O: không phải aspect

Example:
"Pin trâu nhưng màn hình xấu"

→ [B-ASP, O, O, B-ASP, I-ASP, O]

---

## 3. Model Architecture

### Pipeline:

1. Word Embedding
2. Char-level CNN embedding
3. Concatenate (word + char)
4. BiLSTM (context)
5. Linear layer
6. CRF (decode)

---

## 4. Embedding Rules

- Word embedding:
  - Pretrained nếu có (FastText, Word2Vec)
  - Nếu không → train từ đầu

- Char embedding:
  - CNN để capture morphology
  - Kernel size: 2–5

---

## 5. Tokenization (CRITICAL)

MUST:
- Tokenize theo word (không phải character)
- Map:
  char index → token index
- Align span → BIO label

MUST NOT:
- Tokenize làm lệch span
- Bỏ qua mapping

---

## 6. Training Rules

- Loss:
  - Negative log-likelihood từ CRF

- Batch:
  - Padding + mask

- Luôn:
  - Shuffle data
  - Fix seed
  - Early stopping

---

## 7. Hyperparameters (recommended)

- Embedding dim: 100–300
- Char embedding: 30–50
- LSTM hidden size: 128–256
- Dropout: 0.3–0.5
- Batch size: 16–64

---

## 8. Evaluation

### Bắt buộc:

- Precision (span-level)
- Recall (span-level)
- F1-score (span-level)

### Không dùng:
- Accuracy token-level (không đủ)

---

## 9. Span Extraction

Sau khi predict BIO:

- Convert:
  BIO → span (start, end)

MUST:
- Merge B + I liên tiếp
- Handle lỗi:
  - I không có B
  - B liên tiếp

---

## 10. Common Errors

- Sai BIO labeling
- Tokenization mismatch
- CRF decode sai sequence
- Overfitting do data nhỏ

---

## 11. Debug Strategy

Nếu model kém:

1. Check BIO labels đúng chưa
2. Check token alignment
3. Check span conversion
4. Check imbalance
5. Sau đó mới tune model

---

## 12. MUST Rules

- Luôn convert span → BIO đúng
- Luôn validate alignment
- Luôn test span-level
- Luôn debug prediction output

---

## 13. MUST NOT Rules

- Không train trực tiếp trên raw span
- Không bỏ qua CRF decoding
- Không evaluate bằng accuracy đơn thuần
- Không ignore lỗi BIO