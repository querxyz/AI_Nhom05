# Hệ thống nhận diện và phân loại rác thải tái chế sử dụng YOLO11

Đồ án học phần **Trí tuệ nhân tạo (IT6094)** — Nhóm 5 — Trường Đại học Công nghiệp Hà Nội.

Mô hình nhận diện và phân loại 3 nhóm rác tái chế: `plastic` (nhựa), `metal` (kim loại), `paper_cardboard` (giấy/carton). Dự án gồm:

- Huấn luyện **6 lượt**: YOLO11n và YOLO11s × 3 seed (42, 43, 44), 100 epoch/lượt.
- Đánh giá trên tập val (6 lượt) và tập test (2 mô hình đại diện, chạy một lần).
- Ứng dụng video: đếm lượt vật qua vạch bằng `solutions.ObjectCounter` + ByteTrack, đo FPS toàn luồng trên GPU T4.

## Kết quả

**Tập val — trung bình ± độ lệch chuẩn trên 3 seed (lượt lấy epoch tốt nhất theo fitness):**

| Mô hình | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| YOLO11n | 0,803 ± 0,016 | 0,676 ± 0,013 | 0,723 ± 0,006 | 0,636 ± 0,003 |
| YOLO11s | 0,825 ± 0,048 | 0,669 ± 0,029 | 0,727 ± 0,007 | 0,638 ± 0,002 |

**Tập test — mô hình đại diện (chọn theo median mAP50-95 trên val):**

| Mô hình đại diện | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| `yolo11n_seed42` | 0,771 | 0,620 | 0,674 | 0,601 |
| `yolo11s_seed44` | 0,752 | 0,626 | 0,656 | 0,569 |

AP50 theo lớp trên test: `yolo11n_seed42` — plastic 0,490 / metal 0,781 / paper_cardboard 0,752; `yolo11s_seed44` — plastic 0,442 / metal 0,800 / paper_cardboard 0,725.

Số liệu chi tiết ở `results/` (`ket_qua_val_6_luot.csv`, `ket_qua_val_theo_lop.csv`).

## Dữ liệu

Bộ dữ liệu cuối gồm **1.249 ảnh / 1.641 khung nhãn**, chia sẵn:

| Tập | Ảnh | plastic | metal | paper_cardboard | Tổng khung |
|---|---:|---:|---:|---:|---:|
| train | 866 | 298 | 323 | 508 | 1.129 |
| val | 255 | 82 | 95 | 162 | 339 |
| test | 128 | 48 | 54 | 71 | 173 |

Quy trình tạo bộ dữ liệu:

1. Ba bộ Roboflow gốc: nhựa 388 ảnh, kim loại 420 ảnh, giấy/carton 504 ảnh (tổng 1.312 ảnh).
2. Gộp về 3 lớp chung bằng `src/merge_dataset.py` với `DEDUPE_MODE = "giu_1_ban"` — khử ảnh trùng gốc, xoá 53 ảnh → còn **1.259 ảnh**.
3. Bỏ 10 ảnh bị xoay/viền đen đã kiểm tra bằng mắt → còn **1.249 ảnh**.

## Cấu trúc thư mục

```text
AI_Nhom05/
├─ README.md
├─ requirements.txt
├─ .gitignore
├─ notebooks/00_YOLO11_rac_tai_che_Nhom5.ipynb   # sổ tay Colab: huấn luyện, val, test, video
├─ src/merge_dataset.py                          # gộp 3 dataset Roboflow, khử trùng
├─ src/audit_labels.py                           # rà nhãn nghi vấn trên val/test
├─ results/ket_qua_val_6_luot.csv                # kết quả 6 lượt trên val
├─ results/ket_qua_val_theo_lop.csv              # chỉ số theo lớp trên val
├─ figures/                                      # hình vẽ dùng trong báo cáo
└─ report/                                       # báo cáo cuối (.docx, .pdf)
```

## Dữ liệu và mô hình nặng (Google Drive)

Không đưa vào Git do dung lượng lớn (GitHub chặn file > 100 MB). Tất cả nằm trong thư mục Drive:

**https://drive.google.com/drive/folders/1cxwLRYgxSHN8-Au0oTzAM_lgE_AfKvCv**

Nội dung chính:

| Thư mục / file | Nội dung |
|---|---|
| `merged_final.zip` | Dataset cuối (1.249 ảnh, `Train/Valid/Test` + `data.yaml`) |
| `nhua.zip`, `metal.zip`, `cardboard.zip` | 3 dataset Roboflow gốc |
| `runs/yolo11{n,s}_seed{42,43,44}/` | Kết quả 6 lượt: `results.csv`, `args.yaml`, `weights/best.pt`, biểu đồ |
| `runs/yolo11{n_seed42,s_seed44}_test/` | Kết quả đánh giá trên test (biểu đồ) |
| `videos/` | `CLIP_XT.mp4`, `V01.mp4`, `V02.mp4`, `V03.mp4`, video demo, bản kẻ vạch |
| `videos_h264/`, `videos/log_thu_cong/` | Bản mã hoá lại và video kẻ vạch + đồng hồ giây để đếm tay |

## Cách chạy

1. Mở `notebooks/00_YOLO11_rac_tai_che_Nhom5.ipynb` trên Google Colab, chọn **Runtime → Change runtime type → T4 GPU**.
2. Tải `merged_final.zip` từ Drive vào thư mục `/content/drive/MyDrive/yolo_rac/` (giữ đúng tên thư mục `yolo_rac`).
3. Chạy lần lượt các ô từ trên xuống:
   - **Phần 0** — GPU, Drive, cài `ultralytics==8.4.236`.
   - **Phần 1–2** — giải nén dataset, kiểm tra số ảnh/khung, cấu hình chung.
   - **Phần 3** (tùy chọn) — rà nhãn bằng mô hình chạy thử.
   - **Phần 4** — huấn luyện 6 lượt (tự bỏ qua lượt đã có `DONE.txt`; nếu bị ngắt dùng ô 4.4 để chạy tiếp).
   - **Phần 5–6** — tổng hợp kết quả val, chạy test một lần cho 2 mô hình đại diện.
   - **Phần 8** — kiểm thử video: thông số 4 video, hiệu chỉnh `conf` trên `CLIP_XT.mp4`, chạy chính thức trên `V01`–`V03` (FPS + đếm lượt qua vạch + video demo).
   - **Phụ lục A** — dựng lại dataset từ 3 file nguồn Roboflow (chỉ khi cần).

## Môi trường

| Thành phần | Phiên bản |
|---|---|
| Python | 3.13.18 |
| PyTorch | 2.14.1+cu130 |
| Ultralytics | 8.4.236 |
| OpenCV | 4.14.0 |
| GPU | NVIDIA Tesla T4 (Colab) |

Cấu hình huấn luyện: 100 epoch, `imgsz=640`, `batch=8`, `patience=25`, `seed` 42/43/44, `deterministic`, AdamW, `lr0=0.001429`, `lrf=0.01`, warmup 3 epoch, `close_mosaic=10`.
