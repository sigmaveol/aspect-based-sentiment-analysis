# DATA PROCESSING RULES (ABSA_SPAN)

## 1. Core Principle
- Không được làm thay đổi vị trí ký tự nếu vẫn dùng span index cũ
- Nếu text thay đổi → bắt buộc remap lại span

---

## 2. text.lower()

- Được phép sử dụng
- Không làm thay đổi độ dài chuỗi trong đa số trường hợp
- Span index thường vẫn giữ nguyên

HOWEVER:
- Phải validate lại span sau khi apply

---

## 3. Forbidden Operations (nếu không remap span)

- Remove ký tự (punctuation, emoji, stopwords)
- Normalize unicode (NFC, NFD)
- Remove dấu tiếng Việt
- Replace text (regex)
- Tokenization làm thay đổi vị trí

---

## 4. Required Validation

Sau mọi bước preprocessing:

- text[start:end] == aspect_span
- start >= 0
- end <= len(text)
- span không rỗng

---

## 5. Safe Workflow

1. Giữ nguyên raw_text
2. Apply preprocessing (nếu cần)
3. Validate span
4. Nếu fail → remap span

---

## 6. Data Structure

Luôn giữ:

- raw_text
- processed_text
- span (based on raw_text hoặc processed_text, không trộn)

---

## 7. MUST Rules

- Luôn validate span sau preprocessing
- Luôn giữ bản text gốc
- Luôn đảm bảo consistency giữa text và span

---

## 8. MUST NOT Rules

- Không assume span luôn đúng
- Không preprocess text rồi bỏ qua span
- Không train model khi chưa validate data

---

## 9. Checklist trước khi train

- [ ] Span nằm trong text
- [ ] Span match đúng substring
- [ ] Không lệch index
- [ ] Không có span lỗi