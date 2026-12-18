"""
Rà soát nhãn bằng mô hình chạy thử (pilot) - KHÔNG sửa gì tự động.

Ý tưởng: mô hình dự đoán chắc chắn (conf cao) mà không có nhãn chuẩn nào ở đó
    -> ảnh có thể bị thiếu nhãn (ví dụ có thêm một lon nhưng chỉ gán chai).
Mô hình dự đoán chắc chắn một lớp, nhưng nhãn chuẩn tại đó là lớp khác
    -> có thể gán sai lớp.
Kết quả là file CSV; nhóm chỉ xem lại các ảnh trong danh sách (vài chục ảnh).

Cách dùng trên Colab (sau khi huấn luyện chạy thử):
    !python audit_labels.py
"""
import csv
from pathlib import Path

# ============ CHỈ SỬA PHẦN NÀY ============
WEIGHTS = "/content/drive/MyDrive/yolo_rac/runs/pilot_n/weights/best.pt"
DATA_ROOT = Path("/content/merged")
SPLITS = ["val", "test"]      # nên rà val và test trước; train mô hình đã "học thuộc"
CONF = 0.5                    # chỉ xét dự đoán chắc chắn
IMGSZ = 640
OUT_CSV = Path("/content/audit.csv")
# ==========================================
CLASS_ORDER = ["plastic", "metal", "paper_cardboard"]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def iou(a, b):
    """IoU của hai khung (x1, y1, x2, y2) cùng hệ tọa độ chuẩn hóa."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def read_gt(label_path):
    """Đọc nhãn YOLO -> danh sách (lớp, (x1, y1, x2, y2)) chuẩn hóa."""
    gt = []
    if label_path.exists():
        for ln in label_path.read_text().splitlines():
            p = ln.split()
            if len(p) != 5:
                continue
            c, x, y, w, h = int(p[0]), *map(float, p[1:])
            gt.append((c, (x - w / 2, y - h / 2, x + w / 2, y + h / 2)))
    return gt


def find_issues(gt, preds, miss_iou=0.3, match_iou=0.5):
    """gt: [(lớp, box)], preds: [(lớp, conf, box)] -> danh sách vấn đề nghi ngờ."""
    issues = []
    for pc, conf, pbox in preds:
        best_iou, best_cls = 0.0, None
        for gc, gbox in gt:
            v = iou(pbox, gbox)
            if v > best_iou:
                best_iou, best_cls = v, gc
        if best_iou < miss_iou:
            issues.append(("NGHI THIEU NHAN", pc, conf, best_iou, best_cls))
        elif best_iou >= match_iou and best_cls != pc:
            issues.append(("NGHI SAI LOP", pc, conf, best_iou, best_cls))
    return issues


def main():
    from ultralytics import YOLO

    model = YOLO(WEIGHTS)
    rows = []
    for split in SPLITS:
        img_dir = DATA_ROOT / "images" / split
        lbl_dir = DATA_ROOT / "labels" / split
        for img in sorted(img_dir.iterdir()):
            if img.suffix.lower() not in IMG_EXT:
                continue
            res = model.predict(str(img), conf=CONF, imgsz=IMGSZ, verbose=False)[0]
            preds = [
                (int(c), float(cf), tuple(map(float, b)))
                for c, cf, b in zip(res.boxes.cls.tolist(), res.boxes.conf.tolist(), res.boxes.xyxyn.tolist())
            ]
            gt = read_gt(lbl_dir / (img.stem + ".txt"))
            for kind, pc, conf, best_iou, gcls in find_issues(gt, preds):
                rows.append({
                    "split": split, "image": img.name, "van_de": kind,
                    "mo_hinh_doan": CLASS_ORDER[pc], "conf": round(conf, 2),
                    "iou_nhan_gan_nhat": round(best_iou, 2),
                    "nhan_hien_co": CLASS_ORDER[gcls] if gcls is not None else "(khong co)",
                })
    rows.sort(key=lambda r: -r["conf"])
    with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["image"])
        w.writeheader()
        w.writerows(rows)
    n_img = len({(r["split"], r["image"]) for r in rows})
    print(f"Có {len(rows)} nghi vấn trên {n_img} ảnh. Đã lưu: {OUT_CSV}")
    for r in rows[:40]:
        print(r["split"], r["image"], r["van_de"], r["mo_hinh_doan"], r["conf"], "| nhãn hiện có:", r["nhan_hien_co"])


if __name__ == "__main__":
    main()
