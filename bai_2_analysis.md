# Phân tích & Tính toán — Cơ chế Tokenization & Context Window

Tài liệu này phân tích chi tiết về cơ chế Tokenization, đặc thù xử lý Tiếng Việt của LLMs, hiện tượng tràn ngữ cảnh khi tóm tắt tài liệu lớn trên mô hình Local Qwen, và đề xuất các giải pháp kỹ thuật khắc phục.

---

## 1. Cơ chế Tokenization và Đặc thù Tiếng Việt

### Tokenization là gì?
**Tokenization** (mã hóa mã thông báo) là quá trình tiền xử lý văn bản, chia nhỏ một chuỗi ký tự (văn bản thô) thành các đơn vị nhỏ hơn gọi là **tokens** (mã thông báo). Các tokens này sau đó được chuyển đổi thành các ID số tương ứng dựa trên một từ điển (vocabulary) có sẵn để mô hình LLM có thể hiểu và tính toán toán học. 
Token có thể là một từ nguyên vẹn, một phần của từ (subword), một ký tự đơn lẻ hoặc thậm chí là các byte thô (trong trường hợp ký tự không nằm trong từ điển).

### Vì sao Tiếng Việt tiêu tốn nhiều Token hơn Tiếng Anh?
Hầu hết các bộ Tokenizer phổ biến của các mô hình LLM hiện nay (như Llama, Qwen, GPT) đều được phát triển dựa trên thuật toán **BPE (Byte Pair Encoding)** hoặc **WordPiece**, được huấn luyện chủ yếu trên tập dữ liệu đa số là **Tiếng Anh**. Điều này dẫn đến sự chênh lệch token do 3 nguyên nhân cốt lõi:

1. **Đặc thù âm tiết Tiếng Việt (Monosyllabic & Space-separated):**
   Tiếng Việt là ngôn ngữ đơn tiết, các từ phức được ghép từ các tiếng (âm tiết) đơn lẻ và được ngăn cách bởi khoảng trắng. Ví dụ: từ `"học sinh"` gồm hai âm tiết `"học"` và `"sinh"`. Tokenizer của LLM thường sẽ nhận diện và tách thành 2 tokens độc lập (hoặc nhiều hơn), trong khi trong Tiếng Anh, từ tương đương `"student"` thường chỉ tốn **1 token** duy nhất vì nó là một từ liền mạch nằm sẵn trong từ điển tần suất cao.

2. **Sự hiện diện của các nguyên âm có dấu thanh (Diacritics & Unicode Byte-level Fallback):**
   Tiếng Việt sử dụng hệ thống chữ viết Latinh nhưng có rất nhiều dấu phụ (như `ă, â, đ, ê, ô, ơ, ư`) kết hợp với các dấu thanh (`sắc, huyền, hỏi, ngã, nặng`).
   * Các ký tự đặc biệt này thường có tần suất xuất hiện rất thấp trong tập dữ liệu huấn luyện Tokenizer của các LLM quốc tế.
   * Khi gặp một từ có dấu như `"hướng"`, thay vì gộp thành 1 token duy nhất như tiếng Anh, Tokenizer sẽ không tìm thấy từ này trong từ điển và bắt buộc phải dùng cơ chế dự phòng **Byte-level BPE** — chia nhỏ từ đó thành các byte hoặc các ký tự đơn lẻ (ví dụ: chia thành `h` + `ư` + `ớ` + `ng` hoặc các mảnh byte UTF-8). Do đó, một từ Tiếng Việt có dấu phức tạp có thể tiêu tốn từ **2 đến 4 tokens**, trong khi một từ Tiếng Anh cùng độ dài chỉ tốn **1 token**.

---

## 2. Hiện tượng tràn Context Window (Context Window Overflow)

### Bối cảnh bài toán:
*   Độ dài tài liệu đầu vào: **12,000 tokens**.
*   Giới hạn Context Window của Qwen2.5-Coder chạy qua Ollama: **8,192 tokens** (đã bao gồm cả Input và Output mong muốn).

### Hiện tượng xảy ra:
Khi gửi request này, hệ thống sẽ gặp hiện tượng **Tràn ngữ cảnh (Context Window Overflow)**. 

### Nguyên nhân và Hậu quả cụ thể:
1. **Cơ chế cắt tỉa (Context Truncation):** 
   Khi kích thước Input (12,000 tokens) vượt quá giới hạn cấu hình của Ollama (8,192 tokens), Ollama (hoặc engine `llama.cpp` bên dưới) sẽ thực hiện cắt bỏ (truncate) phần văn bản thừa. Thông thường, hệ thống sẽ cắt bỏ phần đuôi hoặc phần đầu của tài liệu đầu vào để nhét vừa vào khung 8,192 tokens (thực tế còn phải chừa lại khoảng 1,000 - 2,000 tokens trống để mô hình tạo ra câu trả lời/tóm tắt).
2. **Mất mát thông tin nghiêm trọng:** 
   Khoảng **4,000 - 5,000 tokens** cuối cùng của tài liệu hướng dẫn kỹ thuật sẽ hoàn toàn bị loại bỏ trước khi đưa vào mô hình. LLM sẽ không hề biết đến sự tồn tại của nửa sau tài liệu.
3. **Ảnh hưởng đến chất lượng tóm tắt:**
   * Bản tóm tắt tạo ra sẽ **thiếu hụt thông tin quan trọng** ở nửa sau tài liệu.
   * Nếu cấu trúc Prompt chỉ dẫn nằm ở cuối file bị cắt mất, mô hình có thể hiểu sai yêu cầu, sinh ra nội dung lặp đi lặp lại hoặc phản hồi không đúng định dạng mong muốn.

---

## 3. Các giải pháp kỹ thuật khắc phục

Để giải quyết bài toán tóm tắt tài liệu 12,000 tokens trên hệ thống local mà vẫn đảm bảo chất lượng, học viên có thể áp dụng 2 giải pháp dưới đây:

### Giải pháp 1: Kỹ thuật Chunking & MapReduce (Chia nhỏ & Hợp nhất)
Đây là giải pháp phần mềm tối ưu nhất, không yêu cầu nâng cấp phần cứng.

* **Bước 1 (Map Phase):** 
  Chia nhỏ tài liệu 12,000 tokens thành các đoạn nhỏ hơn (chunks), ví dụ chia thành 3 phần, mỗi phần khoảng **4,000 tokens**. Nên sử dụng kỹ thuật cắt có gối đầu (overlap) khoảng 200-300 tokens giữa các phần để tránh mất ngữ cảnh ở các điểm cắt.
* **Bước 2 (Execute Sub-summaries):** 
  Gửi từng phần độc lập kèm Prompt tóm tắt con đến Ollama để nhận về 3 bản tóm tắt ngắn tương ứng ($S_1, S_2, S_3$). Mỗi bản tóm tắt con này thường chỉ dài khoảng 300 - 500 tokens.
* **Bước 3 (Reduce Phase):** 
  Gộp 3 bản tóm tắt con lại thành một chuỗi duy nhất ($S_1 + S_2 + S_3 \approx 1,500$ tokens) và gửi một request cuối cùng đến LLM với Prompt: *"Dưới đây là tóm tắt các phần của tài liệu kỹ thuật. Hãy tổng hợp chúng thành một bản tóm tắt toàn diện nhất..."*
  
**Ưu điểm:** Hoàn toàn vượt qua giới hạn Context Window, giữ được đầy đủ thông tin từ đầu đến cuối tài liệu mà không tốn thêm VRAM phần cứng.

---

### Giải pháp 2: Cấu hình tăng Context Window (`num_ctx`) trong Ollama Modelfile
Về mặt kiến trúc, dòng mô hình Qwen2.5-Coder hỗ trợ ngữ cảnh lên tới 32,768 tokens (thậm chí 128,000 tokens ở các bản nâng cao). Giới hạn 8,192 chỉ là cấu hình mặc định của Ollama để tiết kiệm tài nguyên. Ta có thể tùy chỉnh tham số này.

* **Bước 1:** Tạo một file cấu hình tên là `Modelfile` tại thư mục làm việc với nội dung sau:
  ```dockerfile
  FROM qwen2.5-coder:7b
  
  # Tăng kích thước cửa sổ ngữ cảnh lên 16,384 tokens (đủ chứa 12,000 tokens input + output)
  PARAMETER num_ctx 16384
  ```
* **Bước 2:** Thực hiện build lại mô hình tùy chỉnh trong terminal:
  ```bash
  ollama create qwen2.5-coder-16k -f ./Modelfile
  ```
* **Bước 3:** Thay đổi API call từ code ứng dụng để gọi mô hình mới `qwen2.5-coder-16k`.

> [!IMPORTANT]
> **Lưu ý về phần cứng:** Tăng `num_ctx` từ 8,192 lên 16,384 đòi hỏi lượng VRAM của GPU tăng lên rất nhiều (do cơ chế Attention tính toán theo cấp số nhân với độ dài ngữ cảnh). Giải pháp này chỉ khả thi nếu máy chạy local có GPU mạnh (tối thiểu 12GB - 16GB VRAM như RTX 4070/4080 hoặc chip Apple Silicon M-series với RAM từ 16GB trở lên). Nếu thiếu RAM/VRAM, Ollama sẽ đẩy bớt phần tính toán sang CPU khiến tốc độ sinh chữ cực kỳ chậm hoặc gây crash hệ thống.
