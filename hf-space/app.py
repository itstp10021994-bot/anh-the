"""App Gradio cho Hugging Face Spaces: làm ảnh thẻ hàng loạt bằng anh_the.py."""
from __future__ import annotations

import csv
import io
import os
import tempfile
import time
import zipfile
from pathlib import Path

import gradio as gr

from anh_the import IMAGE_EXTS, SPECS, Options, Processor

BGS = {"Trắng": (255, 255, 255), "Xanh": (64, 140, 220), "Xám nhạt": (236, 238, 240)}
MODELS = {"Chuẩn (U2Net, viền đẹp hơn)": "u2net_human_seg", "Nhanh (MediaPipe)": "mediapipe"}
_procs: dict[str, Processor] = {}


def get_proc(model: str) -> Processor:
    if model not in _procs:
        _procs[model] = Processor(model)
    return _procs[model]


def iter_inputs(files):
    """Trả về (tên gốc, bytes) cho từng ảnh, kể cả ảnh nằm trong tệp .zip."""
    for f in files or []:
        path = Path(f if isinstance(f, str) else f.name)
        if path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as z:
                names = sorted(n for n in z.namelist()
                               if Path(n).suffix.lower() in IMAGE_EXTS and not Path(n).name.startswith("."))
                for n in names:
                    yield n, z.read(n)
        elif path.suffix.lower() in IMAGE_EXTS:
            yield path.name, path.read_bytes()


def count_inputs(files) -> int:
    n = 0
    for f in files or []:
        path = Path(f if isinstance(f, str) else f.name)
        if path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as z:
                n += sum(1 for x in z.namelist() if Path(x).suffix.lower() in IMAGE_EXTS and not Path(x).name.startswith("."))
        elif path.suffix.lower() in IMAGE_EXTS:
            n += 1
    return n


def run(files, sizes, dpi, bg, head_adj, beauty, sharpen, sheet, model, progress=gr.Progress()):
    if not files:
        raise gr.Error("Hãy chọn ảnh hoặc tệp .zip trước.")
    if not sizes:
        raise gr.Error("Chọn ít nhất một kích thước.")
    total = count_inputs(files)
    if total == 0:
        raise gr.Error("Không tìm thấy ảnh nào (hỗ trợ jpg, png, webp, heic, bmp, tif hoặc .zip chứa ảnh).")
    progress(0, desc="Đang khởi động bộ nhận diện…")
    proc = get_proc(MODELS[model])
    opt = Options(sizes=list(sizes), dpi=int(dpi), bg=BGS[bg], head_adj=int(head_adj),
                  beauty=int(beauty), sharpen=bool(sharpen), sheet=bool(sheet))

    out_dir = Path(tempfile.mkdtemp(prefix="anh_the_"))
    zip_path = out_dir / "anh_the.zip"
    report = io.StringIO()
    rep = csv.writer(report)
    rep.writerow(["anh_goc", "ket_qua", "ghi_chu"])
    gallery, ok, bad, warned, used = [], 0, 0, 0, set()
    t0 = time.time()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as z:
        for i, (name, data) in enumerate(iter_inputs(files), 1):
            eta = (time.time() - t0) / (i - 1) * (total - i + 1) if i > 1 else 0
            progress((i - 1, total), desc=f"{i}/{total}: {Path(name).name}" + (f" · còn ~{eta/60:.0f} phút" if eta > 90 else ""))
            stem = Path(name).with_suffix("").as_posix().replace("/", "_")
            while stem in used:  # tránh trùng tên
                stem += "_"
            used.add(stem)
            try:
                outs, warns, preview = proc.process(data, stem, opt)
                for fname, b in outs:
                    z.writestr(fname, b)
                real = [w for w in warns if not w.startswith("đã xoay")]
                warned += bool(real)
                rep.writerow([name, "ok", "; ".join(warns)])
                if preview is not None and len(gallery) < 40:
                    p = out_dir / f"xem_{i}.jpg"
                    t = preview.copy()
                    t.thumbnail((400, 600))
                    t.save(p, quality=88)
                    gallery.append((str(p), Path(name).name + (" ⚠" if real else "")))
                ok += 1
            except Exception as e:  # noqa: BLE001
                bad += 1
                rep.writerow([name, "LỖI", str(e)])
        z.writestr("bao_cao.csv", "﻿" + report.getvalue())
    secs = time.time() - t0
    summary = (f"**Xong {ok}/{total} ảnh** trong {secs/60:.1f} phút"
               + (f" · **{bad} lỗi**" if bad else "") + (f" · {warned} ảnh có cảnh báo" if warned else "")
               + ". Chi tiết từng ảnh trong `bao_cao.csv` bên trong tệp zip.")
    return str(zip_path), gallery, summary


with gr.Blocks(title="Ảnh thẻ tự động") as demo:
    gr.Markdown("# Ảnh thẻ tự động\nTách nền, ghép nền trắng, căn **mặt và vai**, cắt đúng cỡ **3x4 · 4x6**, "
                "giữ độ nét, làm đẹp da. Tải lên nhiều ảnh hoặc **một tệp .zip** (phù hợp hàng trăm ảnh).")
    with gr.Row():
        with gr.Column(scale=1, min_width=300):
            files = gr.File(label="Ảnh chân dung hoặc tệp .zip", file_count="multiple",
                            file_types=["image", ".zip", ".heic", ".heif"])
            sizes = gr.CheckboxGroup(list(SPECS), value=["3x4", "4x6"], label="Kích thước (cm)")
            dpi = gr.Radio(["600", "300"], value="600", label="Độ phân giải (DPI)")
            bg = gr.Radio(list(BGS), value="Trắng", label="Màu nền")
            beauty = gr.Slider(0, 100, value=40, step=10, label="Làm đẹp da (%) — 0 là tắt")
            head = gr.Slider(-10, 10, value=0, step=1, label="Cỡ đầu (âm: thấy nhiều vai hơn, dương: đầu to hơn)")
            with gr.Row():
                sharpen = gr.Checkbox(value=True, label="Tăng nét nhẹ")
                sheet = gr.Checkbox(value=False, label="Thêm trang in 10x15 cm")
            model = gr.Radio(list(MODELS), value=list(MODELS)[0], label="Tách nền")
            go = gr.Button("Xử lý", variant="primary")
        with gr.Column(scale=2):
            summary = gr.Markdown()
            out_zip = gr.File(label="Tải kết quả (.zip)")
            gallery = gr.Gallery(label="Xem trước (tối đa 40 ảnh đầu)", columns=5, height="auto")
    go.click(run, [files, sizes, dpi, bg, head, beauty, sharpen, sheet, model], [out_zip, gallery, summary])

demo.queue(default_concurrency_limit=1)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
