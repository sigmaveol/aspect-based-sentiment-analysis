# PROJECT:EDA (ABSA_SPAN)

## 1. Objective

Phân tích dataset để:
- Hiểu cấu trúc dữ liệu
- Phát hiện lỗi span / label
- Đánh giá chất lượng dữ liệu
- Chuẩn bị cho modeling

---

## 2. Input

Dataset gồm các cột (có thể thay đổi tùy dataset):

- text
- aspect_spans (start, end)
- sentiment

---

## 3. Tasks

### 3.1 Dataset Overview

- Số lượng samples
- Số lượng câu unique
- Số lượng aspect tổng
- Trung bình aspect / câu

---

### 3.2 Text Analysis

- Độ dài câu:
  - min / max / mean
- Phân phối độ dài
- Detect:
  - câu quá ngắn
  - câu quá dài

---

### 3.3 Span Analysis (CRITICAL)

- Tổng số span
- Span / câu (distribution)
- Độ dài span (số ký tự)

CHECK:
- % span hợp lệ:
  text[start:end] != NULL
- % span match substring
- % span lỗi (out of range)

---

### 3.4 Sentiment Distribution

- Count:
  - positive
  - neutral
  - negative

- Check imbalance:
  - Tỷ lệ giữa các class

---

### 3.5 Data Quality Checks (VERY IMPORTANT)

#### Check 1: Span validity
- start < end
- end <= len(text)

#### Check 2: Span match
- text[start:end] == aspect

#### Check 3: Duplicate data
- Duplicate text
- Duplicate (text, span)

#### Check 4: Conflict label
- Cùng span nhưng sentiment khác nhau

---

### 3.6 Noise Detection

- Text chứa:
  - emoji
  - ký tự đặc biệt
  - spam

- Span bất thường:
  - span quá dài
  - span không có nghĩa

---

### 3.7 Tokenization Impact

- Ước lượng:
  - Số token / câu
- Detect:
  - mismatch giữa word và char

---

## 4. Output Format

### 4.1 Summary

- Tổng samples
- Tổng span
- Avg span / câu
- Avg length text

---

### 4.2 Key Insights

- Dataset có imbalance không?
- Span có đáng tin không?
- Có nhiều noise không?

---

### 4.3 Issues (CRITICAL)

Liệt kê:

- % span lỗi
- % label conflict
- % duplicate

---

### 4.4 Recommendations

Đưa ra hành động cụ thể:

- Clean data gì?
- Fix span như thế nào?
- Có cần balance data không?

---

## 5. Visualization (nếu có)

- Histogram:
  - độ dài text
  - số span / câu

- Bar chart:
  - sentiment distribution

---

## 6. MUST Rules

- Không suy đoán dữ liệu
- Luôn đưa số liệu cụ thể (% hoặc count)
- Luôn kiểm tra span trước khi phân tích sâu

---

## 7. MUST NOT Rules

- Không chỉ mô tả chung chung
- Không bỏ qua kiểm tra span
- Không dùng toàn bộ dataset nếu có lỗi nghiêm trọng

---

## 8. Example Output

1. Summary:
- 10,000 samples
- 15,200 spans
- Avg: 1.52 span/câu

2. Insight:
- Negative chiếm 60% → imbalance
- 8% span lỗi → cần xử lý

3. Recommendation:
- Fix span trước khi train
- Apply class weighting