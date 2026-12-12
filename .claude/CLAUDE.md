# PROJECT: ABSA_SPAN (Aspect-Based Sentiment Analysis)

## 1. Objective
- Extract aspect spans from text
- Predict sentiment for each aspect
- Output: (aspect_span, sentiment)

Example:
Input: "Pin trâu nhưng màn hình xấu"
Output:
- ("Pin", positive)
- ("màn hình", negative)

---

## 2. Data Structure

Typical columns:
- text: raw input
- aspect_spans: list span (start, end)
- sentiment: positive / neutral / negative

IMPORTANT:
- Không suy đoán label
- Luôn check consistency giữa span và text

---

## 3. Tasks

Claude MUST support:
- EDA dataset
- Clean text
- Convert span format
- Build training data
- Debug model output
- Evaluate model

---

## 4. Common Problems

- Span lệch index (off-by-one)
- Text preprocessing làm sai span
- Label imbalance
- Overlapping spans

---

## 5. Processing Pipeline

1. Text cleaning (nhẹ, KHÔNG làm mất vị trí span)
2. Span validation
3. Tokenization
4. Convert sang BIO tagging hoặc span format
5. Model training
6. Evaluation

---

## 6. Rules (VERY IMPORTANT)

Claude MUST:
- Luôn kiểm tra span có nằm trong text không
- Khi xử lý text → không phá vỡ index
- Giải thích rõ logic mapping span

Claude MUST NOT:
- Tự tạo span nếu không có data
- Sửa text mà không update span
- Bỏ qua edge cases

---

## 7. Output Format

Luôn trả lời theo format:

1. Problem
2. Analysis
3. Solution
4. Example
5. Code (nếu cần)

---

## 8. Evaluation Metrics

- Precision
- Recall
- F1-score (span-level)

---

## 9. Tools

- Python
- Pandas
- Numpy
- Sklearn
- (Optional) Transformers

---

## 10. Debug Strategy

Nếu model sai:
- Check lại span
- Check label
- Check preprocessing
- Check token alignment