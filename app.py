"""Demo ảnh YOLO11 của Nhóm 5. Chạy python app.py [best.pt] hoặc run_demo.bat."""
import argparse
import os
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parent
LABELS = {"plastic": "Nhựa", "metal": "Kim loại", "paper_cardboard": "Giấy/carton"}


def weights_path(path=None):
    """Đường dẫn người dùng nhập tính từ thư mục hiện tại. Mặc định cạnh app.py."""
    value = path or os.getenv("MODEL_PATH")
    weights = Path(value).expanduser().resolve() if value else ROOT / "best.pt"
    if not weights.is_file() or weights.stat().st_size == 0:
        raise FileNotFoundError(
            f"Thiếu tệp trọng số hoặc tệp rỗng: {weights}\n"
            "Giải nén đầy đủ best.pt cạnh app.py hoặc chỉ định đường dẫn tới tệp .pt."
        )
    if weights.suffix.lower() != ".pt":
        raise ValueError("Hãy chọn tệp trọng số YOLO có đuôi .pt.")
    return weights


def load_model(path):
    from ultralytics import YOLO

    model = YOLO(str(path), task="detect")
    if model.task != "detect" or set(model.names.values()) != set(LABELS):
        raise ValueError(f"Trọng số không đúng mô hình phát hiện ba lớp. Nhãn đọc được: {model.names}")
    return model


def detect(model, image, confidence):
    if image is None:
        return None, "Hãy tải ảnh lên hoặc chụp ảnh bằng webcam trước khi nhận diện."
    from PIL import Image, ImageOps

    image = ImageOps.exif_transpose(image).convert("RGB")
    result = model.predict(source=image, conf=float(confidence), imgsz=640,
                           device="cpu", save=False, verbose=False)[0]
    # plot() trả về mảng BGR, trong khi PIL và trình duyệt sử dụng RGB.
    annotated = Image.fromarray(result.plot()[:, :, ::-1].copy())
    rows = []
    if result.boxes is not None:
        for cls, score in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist()):
            label = result.names[int(cls)]
            rows.append(f"{LABELS.get(label, label)} ({label}) — {score:.1%}")
    return annotated, "\n".join(rows) or "Không phát hiện vật nào ở ngưỡng này."


def make_demo(model):
    import gradio as gr

    def predict(image, confidence):
        try:
            return detect(model, image, confidence)
        except Exception as exc:
            traceback.print_exc()
            raise gr.Error("Không xử lý được ảnh. Xem chi tiết trong cửa sổ dòng lệnh.") from exc

    return gr.Interface(
        fn=predict,
        inputs=[
            gr.Image(type="pil", sources=["upload", "webcam"], label="Tải ảnh hoặc chụp bằng webcam"),
            gr.Slider(0.1, 0.9, value=0.4, step=0.01, label="Ngưỡng tin cậy"),
        ],
        outputs=[gr.Image(type="pil", format="png", label="Kết quả"),
                 gr.Textbox(label="Vật phát hiện được và độ tin cậy")],
        title="Nhận diện rác tái chế — Nhóm 5",
        description="Chọn ảnh có nhựa, kim loại hoặc giấy/carton, sau đó bấm Nhận diện.",
        submit_btn="Nhận diện", clear_btn="Xóa", flagging_mode="never",
        api_name="predict",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", nargs="?", help="Tệp .pt tin cậy, mặc định là best.pt cạnh app.py")
    parser.add_argument("--check", action="store_true", help="Kiểm tra mô hình mà không mở máy chủ")
    parser.add_argument("--no-browser", action="store_true", help="Không tự mở trình duyệt")
    args = parser.parse_args()
    path = weights_path(args.weights)
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    for key in ("NO_PROXY", "no_proxy"):
        old = os.environ.get(key) or os.environ.get("NO_PROXY", "")
        os.environ[key] = ",".join(dict.fromkeys(filter(None, [*old.split(","), "localhost", "127.0.0.1"])))
    print(f"Đang nạp {path}", flush=True)
    model = load_model(path)
    demo = make_demo(model)
    if args.check:
        from PIL import Image
        detect(model, Image.new("RGB", (640, 480)), 0.4)
        print(f"OK — YOLO11, Gradio và suy luận CPU hoạt động. Nhãn: {model.names}")
        return
    print("Mở địa chỉ Local URL bên dưới. Nhấn Ctrl+C để dừng.", flush=True)
    demo.launch(server_name="127.0.0.1", share=False, inbrowser=not args.no_browser)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (FileNotFoundError, ValueError) as exc:
        sys.exit(f"Lỗi: {exc}")
    except (ImportError, OSError, RuntimeError) as exc:
        traceback.print_exc()
        sys.exit(f"Không thể khởi động: {exc}\nKiểm tra best.pt và các thư viện trong requirements-demo.txt.")
