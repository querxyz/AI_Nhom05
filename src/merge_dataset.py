"""
Gộp 3 dataset Roboflow thành 1 dataset YOLO 3 lớp.

- Mặc định (DEDUPE_MODE = "off"): GIỮ NGUYÊN cách chia train / valid / test của Roboflow.
- Đọc tên lớp trong data.yaml của từng dataset và đổi sang số lớp mới THEO TÊN:
      plastic = 0, metal = 1, paper_cardboard = 2
- Thêm tiền tố tên project vào tên file để 3 dataset không đè tên nhau.
- Tùy chọn xử lý ảnh trùng gốc (bản sao tăng cường/xoay/lật của cùng một ảnh): xem DEDUPE_MODE.
  Ảnh gốc được nhận biết bằng phần tên file trước ".rf." mà Roboflow thêm vào.
- In bảng thống kê và lưu ảnh xem trước để kiểm tra bằng mắt.

Cách dùng trên Colab:
    !pip install -q pyyaml opencv-python-headless
    !python merge_dataset.py
"""
import random
import shutil
from collections import Counter
from pathlib import Path

import yaml

# ============ CHỈ SỬA PHẦN NÀY NẾU ĐƯỜNG DẪN KHÁC ============
SOURCES = {
    # tên project : thư mục đã giải nén của dataset Roboflow (định dạng YOLO)
    "nhua": "/content/nhua",
    "metal": "/content/metal",
    "cardboard": "/content/cardboard",
}
OUT = Path("/content/merged")

# Cách xử lý ảnh trùng gốc. CHỈ đổi sau khi ô kiểm tra cho thấy có ảnh trùng.
#   "off"          : không đụng gì, giữ đúng cách chia của Roboflow (mặc định)
#   "giu_1_ban"    : mỗi ảnh gốc chỉ giữ 1 bản. Bản được giữ là bản SẠCH nhất (ít viền đen do xoay/nghiêng),
#                    đưa vào tập ưu tiên test > val > train (xóa các bản sao thừa, tập val/test giữ nguyên số ảnh)
#   "gom_ve_train" : nếu ảnh gốc có bản trong train thì đưa MỌI bản vào train (tập val/test bị nhỏ đi);
#                    nếu chỉ có ở val/test thì giữ 1 bản (ưu tiên val)
DEDUPE_MODE = "off"
# ==============================================================

CLASS_ORDER = ["plastic", "metal", "paper_cardboard"]  # id 0, 1, 2
MAIN_CLASS = {"nhua": "plastic", "metal": "metal", "cardboard": "paper_cardboard"}
SPLIT_MAP = {"train": "train", "valid": "val", "val": "val", "test": "test"}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_id_map(src, problems):
    """Đọc names trong data.yaml của dataset gốc -> {số lớp gốc: số lớp mới}."""
    y = yaml.safe_load((src / "data.yaml").read_text(encoding="utf-8"))
    names = y["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    id_map = {}
    for old_id, name in enumerate(names):
        if name in CLASS_ORDER:
            id_map[old_id] = CLASS_ORDER.index(name)
        else:
            problems.append(f"[tên lớp lạ, sẽ bỏ qua các khung này] {src.name}: id {old_id} = '{name}'")
    print(f"{src.name}: tên lớp gốc {names} -> đổi sang {[(i, CLASS_ORDER[n]) for i, n in id_map.items()]}")
    return id_map


def black_ratio(path):
    """Tỉ lệ điểm ảnh đen thuần (viền đen do xoay/nghiêng ảnh khi tăng cường). Ảnh gốc gần như bằng 0."""
    import cv2
    im = cv2.imread(str(path))
    if im is None:
        return 1.0
    im = cv2.resize(im, (64, 64))
    return float((im.max(axis=2) < 10).mean())


def plan_project(src, mode):
    """Trả về (kế hoạch, số ảnh đã đổi tập, số ảnh bị xóa, ví dụ nhóm trùng).
    kế hoạch = danh sách (tập_đích, tập_nguồn, đường_dẫn_ảnh)."""
    groups = {}  # tên gốc -> {tập_đích: [(tập_nguồn, đường_dẫn), ...]}
    for src_split, dst_split in SPLIT_MAP.items():
        img_dir = src / src_split / "images"
        if not img_dir.exists():
            continue
        for p in sorted(img_dir.iterdir()):
            if p.suffix.lower() in IMG_EXT:
                stem = p.name.split(".rf.")[0]
                groups.setdefault(stem, {}).setdefault(dst_split, []).append((src_split, p))
    plan, moved, dropped, examples = [], 0, 0, []
    for stem, by in groups.items():
        n_copies = sum(len(v) for v in by.values())
        if mode != "off" and n_copies > 1 and len(examples) < 3:
            examples.append((stem, {k: len(v) for k, v in by.items()}))
        if mode == "off" or n_copies == 1:
            for dst_split, items in by.items():
                for src_split, p in items:
                    plan.append((dst_split, src_split, p))
        elif mode == "giu_1_ban":
            # tập đích: ưu tiên test > val > train (tập đánh giá giữ nguyên số ảnh)
            target = next(t for t in ("test", "val", "train") if t in by)
            # ảnh được giữ: bản "sạch" nhất (ít viền đen nhất); hòa thì ưu tiên bản đang nằm ở tập đích
            copies = [(dst, s_, q) for dst, items in by.items() for s_, q in items]
            _, src_split, p = min(copies, key=lambda c: (int(black_ratio(c[2]) * 50), c[0] != target))
            plan.append((target, src_split, p))
            dropped += n_copies - 1
        elif mode == "gom_ve_train":
            if "train" in by:
                for dst_split, items in by.items():
                    for src_split, p in items:
                        plan.append(("train", src_split, p))
                        if dst_split != "train":
                            moved += 1
            else:
                target = "val" if "val" in by else "test"
                src_split, p = by[target][0]
                plan.append((target, src_split, p))
                dropped += n_copies - 1
        else:
            raise SystemExit(f"DEDUPE_MODE không hợp lệ: {mode}")
    return plan, moved, dropped, examples


def convert_label(label_path, id_map, problems, tag):
    """Đọc file nhãn, đổi số lớp theo id_map, trả về danh sách dòng hợp lệ."""
    out = []
    if not label_path.exists():
        problems.append(f"[thiếu file nhãn] {tag}")
        return out
    for ln in label_path.read_text().splitlines():
        ln = ln.strip()
        if not ln:
            continue
        p = ln.split()
        if len(p) != 5:
            problems.append(f"[không phải khung chữ nhật] {tag}: {ln[:40]}")
            continue
        try:
            old_id = int(p[0])
            vals = [float(x) for x in p[1:]]
        except ValueError:
            problems.append(f"[giá trị lỗi] {tag}: {ln[:40]}")
            continue
        if not all(0.0 <= v <= 1.0 for v in vals) or vals[2] <= 0 or vals[3] <= 0:
            problems.append(f"[tọa độ ngoài ảnh hoặc khung rỗng] {tag}: {ln[:40]}")
            continue
        if old_id not in id_map:
            problems.append(f"[số lớp gốc {old_id} không có trong data.yaml] {tag}")
            continue
        out.append(" ".join([str(id_map[old_id])] + p[1:]))
    return out


def merge():
    if OUT.exists():
        shutil.rmtree(OUT)
    n_img = Counter()    # (project, split) -> số ảnh
    n_box = Counter()    # (lớp mới, split) -> số khung
    n_empty = 0
    mixed = []           # ảnh có khung thuộc lớp khác lớp chính của project
    regroup = {}         # project -> (số ảnh đổi tập, số ảnh bị xóa)
    problems = []

    for proj, src in SOURCES.items():
        src = Path(src)
        if not src.exists():
            raise SystemExit(f"Không thấy thư mục: {src}")
        id_map = load_id_map(src, problems)
        main_cls = CLASS_ORDER.index(MAIN_CLASS[proj]) if proj in MAIN_CLASS else None
        plan, moved, dropped, examples = plan_project(src, DEDUPE_MODE)
        regroup[proj] = (moved, dropped)
        if DEDUPE_MODE != "off":
            print(f"{proj}: ví dụ nhóm ảnh trùng gốc (tên gốc, số bản theo tập): {examples}")
        for dst_split, src_split, img in plan:
            (OUT / "images" / dst_split).mkdir(parents=True, exist_ok=True)
            (OUT / "labels" / dst_split).mkdir(parents=True, exist_ok=True)
            new_name = f"{proj}__{img.name}"
            lines = convert_label(src / src_split / "labels" / (img.stem + ".txt"), id_map, problems,
                                  f"{proj}/{src_split}/{img.name}")
            shutil.copy2(img, OUT / "images" / dst_split / new_name)
            (OUT / "labels" / dst_split / (Path(new_name).stem + ".txt")).write_text(
                "\n".join(lines) + ("\n" if lines else ""))
            n_img[(proj, dst_split)] += 1
            for ln in lines:
                n_box[(int(ln.split()[0]), dst_split)] += 1
            if not lines:
                n_empty += 1
            if main_cls is not None and any(int(ln.split()[0]) != main_cls for ln in lines):
                mixed.append((dst_split, new_name))

    data = {
        "path": str(OUT), "train": "images/train", "val": "images/val", "test": "images/test",
        "names": {i: n for i, n in enumerate(CLASS_ORDER)},
    }
    (OUT / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))

    if DEDUPE_MODE != "off":
        print(f"\n=== XỬ LÝ ẢNH TRÙNG GỐC (chế độ: {DEDUPE_MODE}) ===")
        for proj, (moved, dropped) in regroup.items():
            print(f"{proj:12} đổi sang train: {moved:4} ảnh | bị xóa: {dropped:4} ảnh")
    else:
        print("\nChế độ ảnh trùng gốc: off (giữ nguyên cách chia của Roboflow).")

    print("\n=== SỐ ẢNH THEO PROJECT NGUỒN VÀ TẬP ===")
    print(f"{'project':12}{'train':>8}{'val':>8}{'test':>8}{'tổng':>8}")
    tot = Counter()
    for proj in SOURCES:
        vals = [n_img[(proj, s)] for s in ("train", "val", "test")]
        for s, v in zip(("train", "val", "test"), vals):
            tot[s] += v
        print(f"{proj:12}" + "".join(f"{v:>8}" for v in vals) + f"{sum(vals):>8}")
    print(f"{'CỘNG':12}" + "".join(f"{tot[s]:>8}" for s in ("train", "val", "test")) + f"{sum(tot.values()):>8}")

    print("\n=== SỐ KHUNG THEO LỚP SAU KHI ĐỔI LỚP (chép vào Bảng 3.1, 3.3 của báo cáo) ===")
    print(f"{'lớp':18}{'train':>8}{'val':>8}{'test':>8}{'tổng':>8}")
    for i, c in enumerate(CLASS_ORDER):
        vals = [n_box[(i, s)] for s in ("train", "val", "test")]
        print(f"{c:18}" + "".join(f"{v:>8}" for v in vals) + f"{sum(vals):>8}")

    print(f"\nẢnh không có khung nào: {n_empty}")
    print(f"Ảnh có khung thuộc lớp khác lớp chính của project (cần xem bằng mắt): {len(mixed)}")
    print(f"Số cảnh báo: {len(problems)}")
    for p in problems[:30]:
        print("  ", p)
    if len(problems) > 30:
        print(f"   ... và {len(problems) - 30} cảnh báo nữa")
    print(f"\ndata.yaml: {OUT / 'data.yaml'}")
    return mixed


def _draw(img_path, lbl_path, size=320):
    import cv2
    colors = {0: (0, 200, 0), 1: (0, 140, 255), 2: (255, 80, 80)}
    im = cv2.imread(str(img_path))
    if im is None:
        return None
    h, w = im.shape[:2]
    for ln in lbl_path.read_text().splitlines():
        cid, x, y, bw, bh = ln.split()
        cid = int(cid)
        x1, y1 = int((float(x) - float(bw) / 2) * w), int((float(y) - float(bh) / 2) * h)
        x2, y2 = int((float(x) + float(bw) / 2) * w), int((float(y) + float(bh) / 2) * h)
        cv2.rectangle(im, (x1, y1), (x2, y2), colors[cid], max(2, w // 200))
        cv2.putText(im, CLASS_ORDER[cid], (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.6, w / 1000), colors[cid], 2)
    return cv2.resize(im, (size, size))


def _montage(tiles, per_row, out_path):
    import cv2
    import numpy as np
    while len(tiles) % per_row:
        tiles.append(np.zeros((320, 320, 3), np.uint8))
    rows = [np.hstack(tiles[i:i + per_row]) for i in range(0, len(tiles), per_row)]
    cv2.imwrite(str(out_path), np.vstack(rows))


def preview(mixed, per_class=4, seed=0):
    """preview.jpg: mỗi hàng một project. preview_mixed.jpg: các ảnh có nhiều lớp."""
    random.seed(seed)
    tiles = []
    for proj in SOURCES:
        imgs = [p for p in (OUT / "images" / "train").glob(f"{proj}__*") if p.suffix.lower() in IMG_EXT]
        for img_path in random.sample(imgs, min(per_class, len(imgs))):
            t = _draw(img_path, OUT / "labels" / "train" / (img_path.stem + ".txt"))
            if t is not None:
                tiles.append(t)
    if tiles:
        _montage(tiles, per_class, OUT / "preview.jpg")
        print(f"Ảnh xem trước: {OUT / 'preview.jpg'}  (hàng 1: project nhua, hàng 2: metal, hàng 3: cardboard)")
    mt = []
    for split, name in mixed[:12]:
        t = _draw(OUT / "images" / split / name, OUT / "labels" / split / (Path(name).stem + ".txt"))
        if t is not None:
            mt.append(t)
    if mt:
        _montage(mt, 4, OUT / "preview_mixed.jpg")
        print(f"Ảnh nhiều lớp: {OUT / 'preview_mixed.jpg'}  (kiểm tra tên lớp trên từng khung có đúng vật không)")


if __name__ == "__main__":
    preview(merge())
