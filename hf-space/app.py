"""App Gradio cho Hugging Face Spaces: làm ảnh thẻ hàng loạt bằng anh_the.py.

Chạy kiểu "gửi việc - quay lại lấy kết quả": ảnh tải lên được chép vào thư mục việc,
một luồng nền xử lý lần lượt từng việc, người dùng có thể đóng trang và mở lại bằng
link ?job=<mã> để xem tiến độ và tải tệp zip.
"""
from __future__ import annotations

import csv
import io
import json
import os
import queue
import secrets
import shutil
import threading
import time
import traceback
import zipfile
from pathlib import Path

import gradio as gr

from anh_the import IMAGE_EXTS, SPECS, Options, Processor, zip_name

BGS = {"Trắng": (255, 255, 255), "Xanh": (64, 140, 220), "Xám nhạt": (236, 238, 240)}
MODELS = {"Chuẩn (U2Net, viền đẹp hơn)": "u2net_human_seg", "Nhanh (MediaPipe)": "mediapipe"}
JOBS = Path(os.environ.get("ANH_THE_JOBS", "/tmp/anh_the_jobs"))
KEEP_DAYS = 3
JOBS.mkdir(parents=True, exist_ok=True)

_procs: dict[str, Processor] = {}
_q: "queue.Queue[str]" = queue.Queue()
_lock = threading.Lock()


# --------------------------------------------------------------------------- #
# Trạng thái việc (lưu ra đĩa để mở lại được sau khi đóng trang)
# --------------------------------------------------------------------------- #
def job_dir(jid: str) -> Path:
    return JOBS / jid


def read_status(jid: str) -> dict | None:
    p = job_dir(jid) / "status.json"
    try:
        return json.loads(p.read_text())
    except Exception:  # noqa: BLE001
        return None


def write_status(jid: str, **kw) -> None:
    with _lock:
        st = read_status(jid) or {}
        st.update(kw)
        tmp = job_dir(jid) / "status.tmp"
        tmp.write_text(json.dumps(st, ensure_ascii=False))
        tmp.replace(job_dir(jid) / "status.json")


def is_image(name: str) -> bool:
    p = Path(name)
    return p.suffix.lower() in IMAGE_EXTS and not p.name.startswith(".") and "__MACOSX" not in name


def iter_inputs(in_dir: Path):
    for f in sorted(in_dir.iterdir()):
        if f.suffix.lower() == ".zip":
            with zipfile.ZipFile(f) as z:
                for zi in sorted(z.infolist(), key=zip_name):
                    if is_image(zip_name(zi)):
                        yield zip_name(zi), z.read(zi)
        elif is_image(f.name):
            yield f.name, f.read_bytes()


def count_inputs(in_dir: Path) -> int:
    n = 0
    for f in in_dir.iterdir():
        if f.suffix.lower() == ".zip":
            with zipfile.ZipFile(f) as z:
                n += sum(1 for x in z.namelist() if is_image(x))
        elif is_image(f.name):
            n += 1
    return n


# --------------------------------------------------------------------------- #
# Luồng xử lý nền
# --------------------------------------------------------------------------- #
def process_job(jid: str) -> None:
    d = job_dir(jid)
    st = read_status(jid)
    o = st["options"]
    opt = Options(sizes=o["sizes"], dpi=o["dpi"], bg=tuple(o["bg"]), head_adj=o["head_adj"],
                  beauty=o["beauty"], bright=o.get("bright", 30), sharpen=o["sharpen"], sheet=o["sheet"])
    if o["model"] not in _procs:
        write_status(jid, state="loading")
        _procs[o["model"]] = Processor(o["model"])
    proc = _procs[o["model"]]
    total = st["total"]
    prev = d / "xem_truoc"
    prev.mkdir(exist_ok=True)
    report = io.StringIO()
    rep = csv.writer(report)
    rep.writerow(["anh_goc", "ket_qua", "ghi_chu"])
    ok = bad = warned = 0
    used: set[str] = set()
    t0 = time.time()
    write_status(jid, state="running", started=t0, done=0)
    part = d / "anh_the.zip.part"
    with zipfile.ZipFile(part, "w", zipfile.ZIP_STORED) as z:
        for i, (name, data) in enumerate(iter_inputs(d / "input"), 1):
            stem = Path(name).with_suffix("").as_posix()
            base, k = stem, 1
            while stem in used:
                k += 1
                stem = f"{base} ({k})"
            used.add(stem)
            try:
                outs, warns, preview = proc.process(data, stem, opt)
                for fname, b in outs:
                    z.writestr(fname, b)
                real = [w for w in warns if not w.startswith("đã xoay")]
                warned += bool(real)
                rep.writerow([name, "ok", "; ".join(warns)])
                if preview is not None and i <= 40:
                    t = preview.copy()
                    t.thumbnail((400, 600))
                    t.save(prev / f"{i:04d}_{'w' if real else 'o'}_{Path(stem).name[:60]}.jpg", quality=88)
                ok += 1
            except Exception as e:  # noqa: BLE001
                bad += 1
                rep.writerow([name, "LỖI", str(e)])
            if i % 3 == 0 or i == total:
                write_status(jid, done=i, ok=ok, bad=bad, warned=warned)
        z.writestr("bao_cao.csv", "﻿" + report.getvalue())
    part.replace(d / "anh_the.zip")
    shutil.rmtree(d / "input", ignore_errors=True)  # giải phóng dung lượng
    write_status(jid, state="done", done=total, ok=ok, bad=bad, warned=warned, finished=time.time(),
                 secs=time.time() - t0)


def worker() -> None:
    while True:
        jid = _q.get()
        try:
            process_job(jid)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            write_status(jid, state="error", error=str(e))
        finally:
            _q.task_done()


def cleanup() -> None:
    limit = time.time() - KEEP_DAYS * 86400
    for d in JOBS.iterdir():
        if d.is_dir() and d.stat().st_mtime < limit:
            shutil.rmtree(d, ignore_errors=True)


def resume_pending() -> None:
    """Sau khi Space khởi động lại: xếp lại các việc chưa xong vào hàng đợi."""
    for d in sorted(JOBS.iterdir(), key=lambda p: p.stat().st_mtime):
        st = read_status(d.name) if d.is_dir() else None
        if st and st.get("state") in ("queued", "loading", "running") and (d / "input").exists():
            write_status(d.name, state="queued")
            _q.put(d.name)


cleanup()
resume_pending()
threading.Thread(target=worker, daemon=True).start()


# --------------------------------------------------------------------------- #
# Giao diện
# --------------------------------------------------------------------------- #
def submit(files, sizes, dpi, bg, head_adj, beauty, bright, sharpen, sheet, model, request: gr.Request):
    if not files:
        raise gr.Error("Hãy chọn ảnh hoặc tệp .zip trước.")
    if not sizes:
        raise gr.Error("Chọn ít nhất một kích thước.")
    jid = secrets.token_urlsafe(6).replace("-", "x").replace("_", "y")
    d = job_dir(jid)
    (d / "input").mkdir(parents=True)
    for f in files:
        src = Path(f if isinstance(f, str) else f.name)
        shutil.copy(src, d / "input" / src.name)
    total = count_inputs(d / "input")
    if total == 0:
        shutil.rmtree(d, ignore_errors=True)
        raise gr.Error("Không tìm thấy ảnh nào (jpg, png, webp, heic, bmp, tif hoặc .zip chứa ảnh).")
    opts = {"sizes": list(sizes), "dpi": int(dpi), "bg": list(BGS[bg]), "head_adj": int(head_adj),
            "beauty": int(beauty), "bright": int(bright), "sharpen": bool(sharpen), "sheet": bool(sheet), "model": MODELS[model]}
    write_status(jid, state="queued", total=total, created=time.time(), options=opts)
    _q.put(jid)
    h = request.headers if request else {}
    host = h.get("x-forwarded-host") or h.get("host") or ""
    proto = h.get("x-forwarded-proto") or ("http" if host.startswith(("localhost", "127.")) else "https")
    base = f"{proto}://{host}" if host else ""
    link = f"{base}/?job={jid}"
    msg = (f"### Đã nhận {total} ảnh\n\n**Mã việc: `{jid}`**\n\nLink xem kết quả: [{link}]({link})\n\n"
           "Hãy lưu lại link này. **Bạn có thể đóng trang**, máy chủ vẫn xử lý tiếp. "
           f"Kết quả được giữ {KEEP_DAYS} ngày.")
    return msg, jid, gr.Tabs(selected="ket_qua")


def status_view(jid: str):
    jid = (jid or "").strip()
    if not jid:
        return "Nhập mã việc rồi bấm **Kiểm tra**.", None, []
    st = read_status(jid)
    if not st:
        return f"Không tìm thấy việc `{jid}`. Kết quả chỉ được giữ {KEEP_DAYS} ngày, hoặc máy chủ đã khởi động lại.", None, []
    total, done = st.get("total", 0), st.get("done", 0)
    state = st.get("state")
    prev = job_dir(jid) / "xem_truoc"
    gallery = []
    if prev.exists():
        for p in sorted(prev.iterdir())[:40]:
            parts = p.stem.split("_", 2)
            gallery.append((str(p), (parts[2] if len(parts) > 2 else p.stem) + (" ⚠" if parts[1] == "w" else "")))
    if state == "queued":
        ahead = sum(1 for d in JOBS.iterdir() if d.is_dir() and (s := read_status(d.name))
                    and s.get("state") in ("queued", "loading", "running") and s.get("created", 0) < st.get("created", 0))
        return f"⏳ Đang chờ đến lượt ({total} ảnh). Có {ahead} việc đang xử lý trước.", None, []
    if state == "loading":
        return "⏳ Đang khởi động bộ nhận diện…", None, []
    if state == "running":
        el = time.time() - st.get("started", time.time())
        eta = el / done * (total - done) if done else 0
        bar = "█" * int(20 * done / max(1, total)) + "░" * (20 - int(20 * done / max(1, total)))
        return (f"⚙️ Đang xử lý **{done}/{total}** ảnh `{bar}`"
                + (f" · còn khoảng **{eta/60:.0f} phút**" if eta > 60 else "")
                + f"\n\n{st.get('ok', 0)} xong · {st.get('bad', 0)} lỗi. Có thể đóng trang và quay lại sau."), None, gallery
    if state == "error":
        return f"❌ Lỗi khi xử lý: {st.get('error')}", None, gallery
    z = job_dir(jid) / "anh_the.zip"
    return (f"✅ **Xong {st.get('ok', 0)}/{total} ảnh** trong {st.get('secs', 0)/60:.1f} phút"
            + (f" · **{st['bad']} lỗi**" if st.get("bad") else "")
            + (f" · {st['warned']} ảnh có cảnh báo" if st.get("warned") else "")
            + ". Chi tiết từng ảnh trong `bao_cao.csv` bên trong tệp zip."), (str(z) if z.exists() else None), gallery


def on_load(request: gr.Request):
    jid = (request.query_params.get("job") if request else None) or ""
    if jid:
        s, z, g = status_view(jid)
        return jid, s, z, g, gr.Tabs(selected="ket_qua")
    return "", "Nhập mã việc rồi bấm **Kiểm tra**.", None, [], gr.Tabs(selected="gui")


with gr.Blocks(title="Ảnh thẻ tự động") as demo:
    gr.Markdown("# Ảnh thẻ tự động\nTách nền, ghép nền trắng, căn **mặt và vai**, cắt đúng cỡ **3x4 · 4x6**, "
                "giữ độ nét, làm đẹp da. Gửi ảnh xong **có thể đóng trang**, quay lại bằng link để tải kết quả.")
    with gr.Tabs() as tabs:
        with gr.Tab("1. Gửi ảnh", id="gui"):
            with gr.Row():
                with gr.Column(scale=1, min_width=300):
                    files = gr.File(label="Ảnh chân dung hoặc tệp .zip (nên nén thành .zip khi nhiều ảnh)",
                                    file_count="multiple", file_types=["image", ".zip", ".heic", ".heif"])
                    go = gr.Button("Gửi xử lý", variant="primary")
                with gr.Column(scale=1, min_width=300):
                    sizes = gr.CheckboxGroup(list(SPECS), value=["3x4", "4x6"], label="Kích thước (cm)")
                    dpi = gr.Radio(["600", "300"], value="600", label="Độ phân giải (DPI)")
                    bg = gr.Radio(list(BGS), value="Trắng", label="Màu nền")
                    beauty = gr.Slider(0, 100, value=40, step=10, label="Làm đẹp da (%) — 0 là tắt")
                    bright = gr.Slider(0, 100, value=30, step=10, label="Tăng sáng (%) — 0 là tắt")
                    head = gr.Slider(-10, 10, value=0, step=1, label="Cỡ đầu (âm: thấy nhiều vai hơn, dương: đầu to hơn)")
                    with gr.Row():
                        sharpen = gr.Checkbox(value=True, label="Tăng nét nhẹ")
                        sheet = gr.Checkbox(value=False, label="Thêm trang in 10x15 cm")
                    model = gr.Radio(list(MODELS), value=list(MODELS)[0], label="Tách nền")
        with gr.Tab("2. Lấy kết quả", id="ket_qua"):
            sent = gr.Markdown()
            with gr.Row():
                jid = gr.Textbox(label="Mã việc", placeholder="vd: aB3xY9kQ", scale=3)
                check = gr.Button("Kiểm tra", scale=1)
            status = gr.Markdown()
            out_zip = gr.File(label="Tải kết quả (.zip)")
            gallery = gr.Gallery(label="Xem trước (tối đa 40 ảnh đầu)", columns=5, height="auto")
            timer = gr.Timer(10)

    go.click(submit, [files, sizes, dpi, bg, head, beauty, bright, sharpen, sheet, model], [sent, jid, tabs]) \
      .then(status_view, jid, [status, out_zip, gallery])
    check.click(status_view, jid, [status, out_zip, gallery])
    jid.submit(status_view, jid, [status, out_zip, gallery])
    timer.tick(status_view, jid, [status, out_zip, gallery])
    demo.load(on_load, None, [jid, status, out_zip, gallery, tabs])

demo.queue(default_concurrency_limit=4)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)),
                allowed_paths=[str(JOBS)])
