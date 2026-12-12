# ABSA Span — Vietnamese Mobile Review Analysis

## 1. Giới thiệu

Dự án trích xuất **aspect span** và dự đoán **sentiment** cho từng aspect trong đánh giá sản phẩm tiếng Việt.

Ví dụ:

```text
Input:
"Pin trâu nhưng màn hình xấu"

Output:
- "Pin"        -> battery  -> positive
- "màn hình"   -> screen   -> negative
```

Mô hình sử dụng kiến trúc **Char CNN + BiLSTM + CRF** để thực hiện sequence labeling với nhãn BIO.

## 2. Tính năng

- EDA và trực quan hóa dữ liệu.
- Kiểm tra span theo chỉ mục ký tự.
- Chuẩn hóa dữ liệu bảo toàn vị trí span.
- Chuyển span thành nhãn `B-ASP`, `I-ASP`, `O`.
- Huấn luyện mô hình CNN chữ + BiLSTM + CRF.
- Đánh giá theo span-level Precision, Recall và F1.
- Phân tích lỗi theo boundary, sentiment, missing và spurious span.
- Demo dự đoán bằng Streamlit.

## 3. Dataset

Dự án sử dụng bộ dữ liệu UIT Mobile Reviews. Dữ liệu được chia thành ba tập:

| Tập | Số câu |
|---|---:|
| Train | 7,783 |
| Dev | 1,112 |
| Test | 2,225 |

Sau tiền xử lý, tập train/dev/test lần lượt có:

- 24,771 / 3,582 / 7,043 aspect span.
- 10 category:
  `general`, `performance`, `battery`, `features`, `camera`,
  `ser&acc`, `design`, `price`, `screen`, `storage`.
- 3 sentiment: `positive`, `negative`, `neutral`.

### Định dạng dữ liệu thô

```json
{"text":"Pin trâu nhưng màn hình xấu","labels":[[0,3,"BATTERY#POSITIVE"],[15,23,"SCREEN#NEGATIVE"]]}
```

Trong đó:

- `text`: văn bản gốc.
- `start`, `end`: chỉ mục ký tự theo quy ước nửa mở `[start, end)`.
- `ASPECT#SENTIMENT`: nhãn danh mục và cảm xúc.

Định dạng BIO:

```json
{
  "text": "pin trâu nhưng màn hình xấu",
  "tokens": ["pin", "trâu", "nhưng", "màn", "hình", "xấu"],
  "offsets": [[0,3],[4,8],[9,14],[15,18],[19,23],[24,27]],
  "bio": ["B-battery#positive","I-battery#positive","O","B-screen#negative","I-screen#negative","O"]
}
```

## 4. Cấu trúc thư mục

```text
ABSA_Span/
├── data/
│   └── mobile/                 # Dữ liệu raw JSONL
├── processed/
│   └── mobile/                 # Dữ liệu đã tiền xử lý
├── formatted/
│   └── mobile/                 # Dữ liệu đã định dạng
├── bio/
│   └── mobile/                 # Dữ liệu BIO tagging
├── outputs/
│   └── mobile/
│       └── best.pt             # Model checkpoint tốt nhất
├── images/                     # Biểu đồ và sơ đồ kiến trúc
├── STEP1_EDA.ipynb             # Phân tích dữ liệu
├── STEP2_BIO_Pipeline.ipynb    # Tokenization và BIO alignment
├── STEP3_Modeling.ipynb        # Huấn luyện và đánh giá
├── STEP5_SpanValidation.ipynb  # Kiểm tra span sau preprocessing
├── STEP6_ErrorAnalysis.ipynb   # Phân tích lỗi dự đoán
├── app.py                      # Demo Streamlit
├── colab_ABSA_ViSD4SA.py       # Phiên bản notebook dạng script cho Colab
├── format.ipynb
├── processing.ipynb
└── slide_outline.md
```

## 5. Cài đặt

Khuyến nghị Python 3.9+.

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install torch streamlit numpy pandas matplotlib pillow
```

Để chạy notebook, cũng có thể cài Jupyter:

```bash
pip install jupyter
jupyter notebook
```

Với NVIDIA GPU, cài PyTorch build tương ứng CUDA trên máy/Colab để mô hình chạy nhanh hơn.

## 6. Quy trình sử dụng

Chạy notebook theo thứ tự:

1. `STEP1_EDA.ipynb`
2. `processing.ipynb` hoặc `format.ipynb`
3. `STEP2_BIO_Pipeline.ipynb`
4. `STEP3_Modeling.ipynb`
5. `STEP5_SpanValidation.ipynb`
6. `STEP6_ErrorAnalysis.ipynb`

Các notebook `STEP` giả định chạy trong thư mục gốc của project để các đường dẫn tương đối hoạt động đúng.

Đối với Google Colab, có thể sử dụng `colab_ABSA_ViSD4SA.py` hoặc copy từng cell của notebook theo hướng dẫn trong file.

## 7. Pipeline tiền xử lý và nhãn

```text
Raw JSONL
  -> Span validation
  -> Text normalization nhẹ
  -> Word tokenizer với offsets
  -> Char span -> BIO span
  -> Padding/masking
  -> Char CNN + BiLSTM + CRF
  -> BIO decode
  -> (start, end, aspect, sentiment)
```

### Quy tắc giữ consistency span

- Text gốc được giữ lại trước tiền xử lý.
- Không remove ký tự, remove dấu hoặc replace text nếu chưa remap span.
- Sau xử lý phải kiểm tra `0 <= start < end <= len(text)`.
- Span sau xử lý phải thỏa `text[start:end] == span_text`.
- Vị trí được tính theo ký tự, không lấy index theo ký tự quốc tế khác.
- Text không được thay đổi sau khi tạo offsets.
- Overlapping span được xử lý theo thứ tự phù hợp trong BIO pipeline.

## 8. Kiến trúc mô hình

```text
Word Embedding ─┐
                ├─> Concatenate -> BiLSTM -> Linear -> CRF -> BIO sequence
Char CNN ───────┘
```

### Cấu hình chính

| Thành phần | Cấu hình |
|---|---|
| Word embedding | 200 chiều |
| Char embedding | 50 chiều |
| Char CNN kernels | 3, 4, 5 |
| Char CNN output | 50 channel/kernel |
| BiLSTM hidden size | 256 |
| BiLSTM layers | 1 |
| Dropout | 0.3 |
| Batch size | 32 |
| Optimizer | AdamW |
| Learning rate | 1e-3 |
| Max epochs | 30 |
| Early stopping patience | 3 |
| Loss | CRF negative log-likelihood |

## 9. Huấn luyện và đánh giá

Kết quả được đánh giá ở mức span thay vì accuracy từng token.

- Precision: tỷ lệ span dự đoán chính xác.
- Recall: tỷ lệ span gold được dự đoán.
- F1: trung bình điều hòa của Precision và Recall.
- Exact match yêu cầu trùng boundary, aspect category và sentiment.

Kết quả thực nghiệm trên checkpoint hiện tại:

| Split | Precision | Recall | F1 |
|---|---:|---:|---:|
| Dev | 0.5922 | 0.5597 | 0.5755 |
| Test | 0.5979 | 0.5727 | 0.5850 |

## 10. Chạy demo Streamlit

Checkpoint mô hình phải tồn tại tại:

```text
outputs/mobile/best.pt
```

Sau đó chạy:

```bash
streamlit run app.py
```

Mở URL Streamlit được terminal hiển thị, nhập câu đánh giá tiếng Việt và nhấn **Phân tích**.

Ứng dụng:

- Tách từ bằng regex với Unicode.
- Chuẩn hóa NFC và chuyển chữ thường.
- Decode chuỗi BIO bằng CRF.
- Trả về span, aspect và sentiment.
- Highlight từng aspect theo sentiment.

## 11. Phân tích lỗi

Các loại lỗi chính:

- `BOUNDARY_ERROR`: đúng aspect/sentiment nhưng sai boundary.
- `SENTIMENT_ERROR`: đúng span/aspect nhưng sai sentiment.
- `MISSING/FN`: không dự đoán được span có trong gold.
- `SPURIOUS/FP`: dự đoán thêm span không có trong gold.

Ưu tiên debug theo thứ tự:

1. Span index và substring match.
2. Mapping char span sang token/BIO.
3. Tính đầy đủ của nhãn `B` và `I`.
4. Chất lượng decode CRF.
5. Label imbalance và rare aspects.
6. Huấn chỉnh mô hình.

## 12. Giới hạn

- Tập dữ liệu bị mất cân bằng sentiment/aspect.
- Sentinel `neutral` và một số aspect ít mẫu khó học.
- Span nhiều token có thể bị sai boundary.
- Embedding hiện được huấn luyện từ đầu, chưa sử dụng FastText/PhoBERT.
- Cấu hình checkpoint hiện tại nên được giữ đồng nhất với bước inference.

## 13. Hướng phát triển

- Sử dụng FastText hoặc PhoBERT pretrained.
- Thêm class weighting cho sentiment và aspect ít mẫu.
- Cải thiện post-processing cho boundary span.
- Tăng cường dữ liệu cho `price`, `storage` và `neutral`.
- Xử lý negation và cấu trúc câu phức tạp tốt hơn.
- Thử span classification thay vì BIO sequence labeling.

## 14. Tài liệu tham khảo

- UIT-ViSD4SA: Vietnamese Dataset for Aspect-Based Sentiment Analysis.
- Lample et al., 2016 — Neural Architectures for Named Entity Recognition.
- Ma and Hovy, 2016 — End-to-end Sequence Labeling via Bi-directional LSTM-CNNs-CRF.
- PhoBERT: Pre-trained language models for Vietnamese.
