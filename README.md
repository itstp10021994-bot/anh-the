# Ảnh thẻ tự động

Script `anh_the.py` xử lý hàng loạt ảnh chân dung thành ảnh thẻ:

1. **Tách nền** người (rembg / U2Net) và **ghép nền trắng**.
2. **Nhận diện khuôn mặt** (MediaPipe Face Landmarker, 478 điểm): cằm, mắt, tâm mặt.
   Tự **xoay thẳng đầu** nếu bị nghiêng.
3. **Tìm đỉnh đầu (gồm tóc)** từ mặt nạ tách nền.
4. **Nhận diện vai** (MediaPipe Pose) để kiểm tra khung có đủ vai.
5. **Cắt đúng kích thước** sao cho chiều cao đầu (đỉnh tóc → cằm) chiếm đúng tỉ lệ ảnh,
   mặt nằm chính giữa, chừa khoảng trống phía trên đầu. Xuất JPEG 300 DPI.

| Cỡ | Pixel (300 DPI) | Đầu / chiều cao ảnh | Trống trên đầu |
|---|---|---|---|
| 2x3 | 236 × 354 | 58% | 9% |
| 3x4 | 354 × 472 | 58% | 9% |
| 4x6 | 472 × 709 | 55% | 10% |
| 3.5x4.5 (hộ chiếu) | 413 × 531 | 74% | 7% |
| 5x5 (visa Mỹ) | 600 × 600 | 60% | 10% |

## Cài đặt

```bash
pip install -r requirements.txt
```

Trên Linux không có giao diện, MediaPipe cần thêm `libegl1 libgles2` (`apt-get install libegl1 libgles2`).
Lần chạy đầu tự tải model (~180 MB rembg vào `~/.u2net`, ~10 MB MediaPipe vào `models/`).

## Sử dụng

Xử lý cả thư mục, xuất cả 3x4 và 4x6 (mặc định):

```bash
python anh_the.py anh_goc/ -o ket_qua/
```

Ảnh xuất ra **giữ nguyên tên ảnh gốc**, chia theo thư mục cỡ ảnh: `ket_qua/3x4/Nguyễn Văn A.jpg`,
`ket_qua/4x6/Nguyễn Văn A.jpg`, trang in ở `trang_in_3x4/`… Bản web, Kaggle và Hugging Face cũng xếp như vậy.

Chỉ 4x6, kèm trang in 10x15 cm xếp nhiều ảnh và ảnh debug đánh dấu mặt/vai:

```bash
python anh_the.py anh_goc/ -s 4x6 --sheet --debug
```

Tuỳ chọn chính:

| Tuỳ chọn | Ý nghĩa |
|---|---|
| `-s 3x4 4x6 ...` | Các cỡ cần xuất |
| `--head-ratio 0.6` | Đầu to/nhỏ hơn trong khung (ghi đè mặc định) |
| `--top-ratio 0.08` | Khoảng trống trên đỉnh đầu |
| `--bg 1E90FF` | Màu nền khác (vd nền xanh) |
| `--model birefnet-portrait` | Tách nền đẹp hơn ở viền tóc (chậm, model lớn) |
| `--alpha-matting` | Tinh chỉnh viền tóc |
| `--no-straighten` | Không tự xoay thẳng |
| `--sheet` | Xuất trang in 10x15 cm |
| `--png` | Lưu ảnh tách nền trong suốt |
| `--debug` | Lưu ảnh đánh dấu: đỏ = đỉnh đầu, xanh dương = cằm, vàng = mắt, tím = trục giữa mặt, cam = vai |

## Cảnh báo script có thể in ra

- **không tìm thấy khuôn mặt**: ảnh bị bỏ qua (mặt quá nhỏ, che mặt, quay nghiêng nhiều).
- **ảnh gốc chụp sát, thiếu phần ngực/vai**: script tự tăng khoảng trên đầu / phóng to đầu
  để không bị trống phía dưới; nên chụp lại rộng hơn.
- **độ phân giải gốc thấp**: ảnh bị phóng to, in có thể mờ.

Ảnh gốc tốt nhất: chụp thẳng mặt, thấy rõ hai vai và một phần ngực, đầu không đội mũ.

## Bản web (cho người dùng không cài Python)

Thư mục `web/` là bản chạy hoàn toàn trên trình duyệt (MediaPipe Face Landmarker + Selfie Multiclass
để tách nền), ảnh không rời máy người dùng. Bản claude.ai dùng model dạng base64 (`*.b64.txt`, tạo bằng `base64 -w0 file > file.b64.txt`, không commit) vì máy chủ
artifact phục vụ được. Cần trình duyệt có WebGL (Chrome, Edge, Safari, Firefox bản mới).

## Bản Hugging Face Spaces (app Gradio)

Thư mục `hf-space/` là app Gradio (dùng `anh_the.py`): tải lên nhiều ảnh hoặc một tệp .zip, nhận về
.zip ảnh thẻ + `bao_cao.csv`. Workflow `.github/workflows/hf-space.yml` tự đẩy lên Space mỗi khi
`anh_the.py` hoặc `hf-space/` thay đổi, khi repo có secret `HF_TOKEN` (token Write) và biến
`HF_SPACE` (vd `ten-ban/anh-the`).

Dòng lệnh (bản Python đã có làm đẹp da, 600 DPI, giữ độ nét như bản web):

```bash
python anh_the.py anh_goc/ -o ket_qua/ -s 3x4 4x6 --dpi 600 --beauty 40 --bright 30
```

## Bản Kaggle Notebook (miễn phí, chạy nền, không cần mở trang)

Tệp `kaggle/anh_the_kaggle.ipynb`:

1. Tải ảnh lên Kaggle thành **Dataset → Private**. Có thể tải một tệp `.zip`.
2. Kaggle → **Create → New Notebook → File → Import Notebook**, chọn tệp `.ipynb` này.
3. **Add Input** → chọn dataset ảnh. Ở Settings bật **Internet on** (tài khoản cần xác minh số điện thoại).
4. **Save Version → Save & Run All (Commit)**. Sau đó có thể đóng trang.
5. Khi xong, tải `anh_the.zip` ở tab **Output**. Trong đó có `bao_cao.csv` ghi lỗi và cảnh báo từng ảnh.

Notebook tự tải `anh_the.py` mới nhất từ repo này.
