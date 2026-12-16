#!/usr/bin/env python3
"""
anh_the.py - Tạo ảnh thẻ hàng loạt: tách nền, ghép nền trắng, căn mặt/vai,
cắt đúng kích thước (3x4, 4x6, ...), giữ độ nét, làm đẹp da.

Dùng được 2 cách:
  * Dòng lệnh:  python anh_the.py anh_goc/ -o ket_qua/ -s 3x4 4x6
  * Thư viện:   from anh_the import Processor, Options  (app Hugging Face dùng cách này)

Quy trình mỗi ảnh (giống bản web):
  1. Nhận diện khuôn mặt (MediaPipe Face Landmarker 478 điểm): cằm, mắt, tâm mặt, góc nghiêng.
  2. Cắt vùng đầu-vai đã xoay thẳng ở độ phân giải gốc (không phóng to).
  3. Tách nền vùng đó (rembg U2Net người, hoặc MediaPipe), tìm đỉnh tóc, vai.
  4. Tìm vùng da (MediaPipe Selfie Multiclass), chừa mắt/lông mày/môi.
  5. Cắt + đổi cỡ MỘT lần bằng bộ lọc chất lượng cao, ghép nền, làm đẹp da,
     tăng nét nhẹ, xuất JPEG 300/600 DPI.
"""
from __future__ import annotations

import argparse
import io
import math
import os
import sys
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

HERE = Path(__file__).resolve().parent
MODEL_DIR = Path(os.environ.get("ANH_THE_MODELS", HERE / "models"))
MP_BASE = "https://storage.googleapis.com/mediapipe-models/"
MODEL_URLS = {
    "face_landmarker.task": MP_BASE + "face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
    "selfie_multiclass_256x256.tflite": MP_BASE
    + "image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite",
}
def zip_name(info) -> str:
    """Tên tệp trong zip, sửa lỗi phông tiếng Việt khi zip không đánh dấu UTF-8 (zip từ Windows)."""
    n = info.filename
    if not info.flag_bits & 0x800:
        try:
            n = n.encode("cp437").decode("utf-8")
        except UnicodeError:
            pass
    return n


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif"}


# --------------------------------------------------------------------------- #
# Kích thước & tuỳ chọn
# --------------------------------------------------------------------------- #
@dataclass
class PhotoSpec:
    name: str
    width_mm: float
    height_mm: float
    head_ratio: float  # (đỉnh tóc -> cằm) / chiều cao ảnh
    top_ratio: float  # khoảng trống trên đỉnh đầu / chiều cao ảnh

    def size_px(self, dpi: int) -> tuple[int, int]:
        return round(self.width_mm / 25.4 * dpi), round(self.height_mm / 25.4 * dpi)


SPECS = {
    "2x3": PhotoSpec("2x3", 20, 30, 0.58, 0.09),
    "3x4": PhotoSpec("3x4", 30, 40, 0.58, 0.09),
    "4x6": PhotoSpec("4x6", 40, 60, 0.55, 0.10),
    "3.5x4.5": PhotoSpec("3.5x4.5", 35, 45, 0.74, 0.07),
    "5x5": PhotoSpec("5x5", 50.8, 50.8, 0.60, 0.10),
}


@dataclass
class Options:
    sizes: list[str] = field(default_factory=lambda: ["3x4", "4x6"])
    dpi: int = 600
    bg: tuple[int, int, int] = (255, 255, 255)
    head_adj: int = 0  # -10..10, mỗi bước 2% cỡ đầu
    beauty: int = 40  # 0..100
    sharpen: bool = True
    straighten: bool = True
    sheet: bool = False
    bright: int = 30  # 0..100, tăng sáng người (nền giữ nguyên)


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def ensure_model(name: str) -> Path:
    path = MODEL_DIR / name
    if not path.exists():
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        print(f"  Tải model {name} ...", flush=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URLS[name], tmp)
        tmp.rename(path)
    return path


# Chỉ số landmark MediaPipe Face Mesh
LM_CHIN, LM_FOREHEAD, LM_FACE_L, LM_FACE_R = 152, 10, 234, 454
LM_EYE_L = [33, 133, 159, 145]
LM_EYE_R = [362, 263, 386, 374]


class Detectors:
    def __init__(self, bg_model: str = "u2net_human_seg"):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self.mp = mp
        self.face = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(ensure_model("face_landmarker.task"))),
                num_faces=3,
                min_face_detection_confidence=0.4,
            )
        )
        self.seg = vision.ImageSegmenter.create_from_options(
            vision.ImageSegmenterOptions(
                base_options=BaseOptions(
                    model_asset_path=str(ensure_model("selfie_multiclass_256x256.tflite"))
                ),
                output_confidence_masks=True,
                output_category_mask=False,
            )
        )
        conn = vision.FaceLandmarksConnections
        self.features = [
            sorted({i for c in group for i in (c.start, c.end)})
            for group in (
                conn.FACE_LANDMARKS_LEFT_EYE, conn.FACE_LANDMARKS_RIGHT_EYE,
                conn.FACE_LANDMARKS_LEFT_EYEBROW, conn.FACE_LANDMARKS_RIGHT_EYEBROW,
                conn.FACE_LANDMARKS_LIPS,
            )
        ]
        self.bg_model = bg_model
        self.rembg = None
        if bg_model != "mediapipe":
            from rembg import new_session

            self.rembg = new_session(bg_model)

    def close(self):
        self.face.close()
        self.seg.close()

    def _img(self, rgb):
        return self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))

    def face_landmarks(self, rgb: np.ndarray) -> np.ndarray | None:
        h, w = rgb.shape[:2]
        sc = min(1.0, 1280 / max(h, w))
        small = cv2.resize(rgb, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA) if sc < 1 else rgb
        res = self.face.detect(self._img(small))
        best, best_a = None, -1.0
        for lms in res.face_landmarks or []:
            pts = np.array([[p.x * w, p.y * h] for p in lms], dtype=np.float64)
            a = np.ptp(pts[:, 0]) * np.ptp(pts[:, 1])
            if a > best_a:
                best, best_a = pts, a
        return best

    def segment(self, rgb: np.ndarray) -> list[np.ndarray]:
        """6 mặt nạ xác suất: nền, tóc, da người, da mặt, quần áo, khác."""
        res = self.seg.segment(self._img(rgb))
        return [m.numpy_view().copy().astype(np.float32) for m in res.confidence_masks]

    def alpha(self, rgb: np.ndarray) -> np.ndarray | None:
        if self.rembg is None:
            return None
        from rembg import remove

        out = remove(Image.fromarray(rgb), session=self.rembg, post_process_mask=False)
        return np.asarray(out)[:, :, 3].astype(np.float32) / 255.0


# --------------------------------------------------------------------------- #
# Bộ lọc
# --------------------------------------------------------------------------- #
def box(a: np.ndarray, r: int) -> np.ndarray:
    return cv2.boxFilter(a, -1, (2 * r + 1, 2 * r + 1), normalize=True, borderType=cv2.BORDER_REFLECT)


def guided(I: np.ndarray, p: np.ndarray, r: int, eps: float) -> np.ndarray:
    mI, mp_ = box(I, r), box(p, r)
    vI = box(I * I, r) - mI * mI
    cIp = box(I * p, r) - mI * mp_
    a = cIp / (vI + eps)
    b = mp_ - a * mI
    return box(a, r) * I + box(b, r)


def resize_hq(img: np.ndarray, w: int, h: int) -> np.ndarray:
    shrink = w < img.shape[1] or h < img.shape[0]
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LANCZOS4)


def crop_pad(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, fill=0) -> np.ndarray:
    """Cắt vùng [x0,x1)x[y0,y1), phần ra ngoài ảnh được lấp bằng fill."""
    h, w = img.shape[:2]
    out = np.full((y1 - y0, x1 - x0) + img.shape[2:], fill, dtype=img.dtype)
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return out


# --------------------------------------------------------------------------- #
# Phân tích một ảnh
# --------------------------------------------------------------------------- #
@dataclass
class Analysis:
    roi: np.ndarray  # RGB vùng đầu-vai đã xoay thẳng (uint8)
    alpha: np.ndarray  # mặt nạ người (float 0..1), cùng cỡ roi
    skin: np.ndarray  # mặt nạ da (float 0..1), cùng cỡ roi
    cx: float
    top: float
    chin: float
    src_bottom: int
    body_cut: bool
    shoulder_y: float | None
    rs: float  # điểm ảnh ROI trên mỗi điểm ảnh gốc
    roll_deg: float


def analyse(det: Detectors, rgb: np.ndarray, straighten: bool = True) -> Analysis:
    H, W = rgb.shape[:2]
    lms = det.face_landmarks(rgb)
    if lms is None:
        raise ValueError("không tìm thấy khuôn mặt")
    eL, eR = lms[LM_EYE_L].mean(0), lms[LM_EYE_R].mean(0)
    roll = math.atan2(eR[1] - eL[1], eR[0] - eL[0])
    deg = math.degrees(roll)
    if not straighten or abs(deg) < 0.5 or abs(deg) > 30:
        roll, deg = 0.0, 0.0
    c = (eL + eR) / 2
    cs, sn = math.cos(-roll), math.sin(-roll)
    R = np.array([[cs, -sn], [sn, cs]])
    P = (lms - c) @ R.T + c  # toạ độ đã xoay thẳng (trong hệ ảnh gốc)

    face_cx = (P[LM_FACE_L, 0] + P[LM_FACE_R, 0]) / 2
    face_w = abs(P[LM_FACE_R, 0] - P[LM_FACE_L, 0])
    chin, fore = P[LM_CHIN, 1], P[LM_FOREHEAD, 1]
    face_h = chin - fore
    head0 = chin - (fore - 0.45 * face_h)

    roi_w, roi_h = 2.3 * head0, 3.0 * head0
    rs = min(1.0, 2600 / roi_h)
    rx = round((face_cx - 1.15 * head0) * rs)
    ry = round((fore - 0.45 * face_h - 0.55 * head0) * rs)
    w, h = round(roi_w * rs), round(roi_h * rs)

    # Đưa ảnh gốc vào ROI: thu nhỏ một lần (INTER_AREA), xoay (Lanczos) nếu cần
    src = cv2.resize(rgb, (round(W * rs), round(H * rs)), interpolation=cv2.INTER_AREA) if rs < 0.999 else rgb
    ones = np.full(src.shape[:2], 255, np.uint8)
    # rembg cần thấy cả ảnh (ngữ cảnh) mới tách chuẩn: chạy trên toàn ảnh thu nhỏ
    full_alpha = None
    if det.rembg is not None:
        kk = min(1.0, 1024 / max(H, W))
        a_full = det.alpha(cv2.resize(rgb, (round(W * kk), round(H * kk)), interpolation=cv2.INTER_AREA))
        full_alpha = cv2.resize(a_full, (src.shape[1], src.shape[0]), interpolation=cv2.INTER_CUBIC).clip(0, 1)

    def place(img, interp, fill):
        if roll == 0.0:
            return crop_pad(img, rx, ry, rx + w, ry + h, fill)
        cc = c * rs
        M = cv2.getRotationMatrix2D((float(cc[0]), float(cc[1])), deg, 1.0)
        M[:, 2] -= (rx, ry)
        bv = (fill,) * 3 if img.ndim == 3 else fill
        return cv2.warpAffine(img, M, (w, h), flags=interp, borderValue=bv)

    roi = place(src, cv2.INTER_LANCZOS4, 128)
    valid = place(ones, cv2.INTER_LINEAR, 0).astype(np.float32) / 255.0

    # Mặt nạ: tách nền chính xác (rembg) + phân vùng da (MediaPipe) ở cỡ nhỏ
    k = min(1.0, 1024 / max(w, h))
    small = cv2.resize(roi, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
    masks = det.segment(small)
    ws, hs = small.shape[1], small.shape[0]
    masks = [cv2.resize(m, (ws, hs), interpolation=cv2.INTER_LINEAR) if m.shape != (hs, ws) else m for m in masks]
    if full_alpha is not None:
        alpha_roi = place(full_alpha, cv2.INTER_LINEAR, 0)
        a_small = cv2.resize(alpha_roi, (ws, hs), interpolation=cv2.INTER_AREA)
    else:  # chỉ MediaPipe: tinh chỉnh viền bằng guided filter
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
        a_small = np.clip((guided(gray, 1 - masks[0], max(2, round(ws / 180)), 2e-3) - 0.18) / 0.64, 0, 1)
    skin_s = np.clip(np.maximum(masks[2], masks[3]) * 1.2, 0, 1)

    # Chừa mắt, lông mày, môi khỏi vùng da
    hole = np.zeros((hs, ws), np.uint8)
    Ps = (P - (rx / rs, ry / rs)) * rs * k
    thick = max(3, round(face_w * rs * k * 0.045))
    for idx in det.features:
        hull = cv2.convexHull(Ps[idx].astype(np.float32)).astype(np.int32)
        cv2.fillPoly(hole, [hull], 255)
        cv2.polylines(hole, [hull], True, 255, thick, lineType=cv2.LINE_AA)
    skin_s = box(skin_s * (1 - hole / 255.0), max(2, round(ws / 200))) * a_small

    if full_alpha is not None:
        alpha = alpha_roi.clip(0, 1) * valid
    else:
        alpha = cv2.resize(a_small, (w, h), interpolation=cv2.INTER_CUBIC).clip(0, 1) * valid
    skin = cv2.resize(skin_s.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR).clip(0, 1)

    # Toạ độ trong ROI
    cx = (face_cx * rs) - rx
    fw = face_w * rs
    fore_r, chin_r = fore * rs - ry, chin * rs - ry
    fh = chin_r - fore_r
    x0, x1 = max(0, round(cx - 0.25 * fw)), min(w, round(cx + 0.25 * fw))
    band = (alpha[:, x0:x1] > 0.5).mean(axis=1) > 0.15
    top = min(h - 1, round(fore_r))
    while top > 0 and band[top - 1]:
        top -= 1
    top = max(top, fore_r - 0.9 * fh)
    if top >= fore_r - 0.05 * fh:
        top = fore_r - 0.35 * fh

    ci = int(np.clip(round(cx), 0, w - 1))
    col = np.where(valid[:, ci] > 0.5)[0]
    src_bottom = int(col.max()) if col.size else h - 1
    row = alpha[max(0, src_bottom - 2), max(0, round(cx - fw)) : min(w, round(cx + fw))]
    body_cut = bool((row > 0.5).any())
    shoulder_y = None
    for y in range(round(chin_r), src_bottom + 1):
        xs = np.where(alpha[y] > 0.5)[0]
        if xs.size and xs[-1] - xs[0] > 1.6 * fw:
            shoulder_y = float(y)
            break
    return Analysis(roi, alpha, skin, cx, float(top), float(chin_r), src_bottom, body_cut, shoulder_y, rs, deg)


# --------------------------------------------------------------------------- #
# Dựng ảnh đầu ra
# --------------------------------------------------------------------------- #
def beautify(img: np.ndarray, m: np.ndarray, strength: float) -> np.ndarray:
    ys, xs = np.where(m > 0.02)
    if ys.size == 0:
        return img
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    sub = img[y0:y1, x0:x1].astype(np.float32) / 255
    r = max(2, round(img.shape[1] / 110))
    eps = (0.025 + 0.035 * strength) ** 2
    sm = np.dstack([guided(sub[..., c], sub[..., c], r, eps) for c in range(3)])
    keep, lift = 0.35 - 0.2 * strength, 1 + 0.05 * strength
    v = (sm + keep * (sub - sm)) * lift
    t = (m[y0:y1, x0:x1] * min(1.0, strength * 1.3))[..., None]
    out = img.copy()
    out[y0:y1, x0:x1] = np.clip((sub + t * (v - sub)) * 255 + 0.5, 0, 255).astype(np.uint8)
    return out


def brighten(rgb: np.ndarray, skin: np.ndarray | None, b: float) -> np.ndarray:
    """Đường cong gamma nâng vùng tối/trung tính, giữ điểm trắng; da được nâng mạnh hơn."""
    f = rgb.astype(np.float32)
    y = (f @ np.array([0.299, 0.587, 0.114], np.float32)) / 255 + 1e-4
    k = 0.45 * b if skin is None else (0.45 + 0.35 * skin) * b
    gain = y ** (1 / (1 + k)) / y  # chỉ đổi độ sáng, giữ nguyên màu (không bị nhợt)
    out = f * gain[..., None]
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def sharpen(img: np.ndarray, amount: np.ndarray | float) -> np.ndarray:
    f = img.astype(np.float32)
    blur = cv2.GaussianBlur(f, (3, 3), 0)
    if isinstance(amount, np.ndarray):
        amount = amount[..., None]
    return np.clip(f + amount * (f - blur) + 0.5, 0, 255).astype(np.uint8)


def render(a: Analysis, spec: PhotoSpec, opt: Options, adj=(0, 0, 0)) -> tuple[Image.Image, list[str]]:
    """adj = (zoom, dx, dy): chỉnh tay từng ảnh, mỗi bước 4% / 2%."""
    zoom, dx, dy = adj
    out_w, out_h = spec.size_px(opt.dpi)
    warns: list[str] = []
    head_h = a.chin - a.top
    hr = spec.head_ratio * (1 + 0.02 * opt.head_adj) * (1 + 0.04 * zoom)
    tr = spec.top_ratio
    need, avail = head_h * (1 - tr) / hr, a.src_bottom - a.top
    if a.body_cut and need > avail:
        t = 1 - avail * hr / head_h
        if t <= 0.14:
            tr = t
        else:
            tr, hr = 0.14, min(0.8, head_h * (1 - 0.14) / avail)
        warns.append("ảnh gốc chụp sát, thiếu ngực/vai nên đã tự phóng to đầu")
    s = hr * out_h / head_h
    crop_top = a.top - tr * out_h / s - dy * 0.02 * out_h / s
    crop_left = a.cx - out_w / 2 / s - dx * 0.02 * out_w / s
    if a.shoulder_y is None:
        warns.append("không thấy rõ vai")
    elif a.shoulder_y > crop_top + out_h / s:
        warns.append("vai nằm ngoài khung")
    up = s * a.rs
    if up > 1.15:
        warns.append(f"ảnh gốc không đủ điểm ảnh cho {opt.dpi} DPI (phóng to x{up:.1f})")

    x0, y0 = round(crop_left), round(crop_top)
    x1, y1 = x0 + max(1, round(out_w / s)), y0 + max(1, round(out_h / s))
    rgb = resize_hq(crop_pad(a.roi, x0, y0, x1, y1, 128), out_w, out_h)
    al = resize_hq(crop_pad(a.alpha, x0, y0, x1, y1, 0), out_w, out_h).clip(0, 1)[..., None]
    st, br = opt.beauty / 100, opt.bright / 100
    skin = None
    if st > 0 or br > 0:
        skin = resize_hq(crop_pad(a.skin, x0, y0, x1, y1, 0), out_w, out_h).clip(0, 1)
    if br > 0:
        rgb = brighten(rgb, skin, br)
    bg = np.array(opt.bg, np.float32)[None, None]
    img = np.clip(rgb.astype(np.float32) * al + bg * (1 - al) + 0.5, 0, 255).astype(np.uint8)
    if st > 0:
        img = beautify(img, skin, st)
    if opt.sharpen and up < 1:
        img = sharpen(img, 0.45 * (1 - skin * st) if skin is not None else 0.45)
    return Image.fromarray(img), warns


def make_sheet(photo: Image.Image, dpi: int, paper_mm=(102, 152), gap_mm=2.0) -> Image.Image:
    from PIL import ImageDraw

    pw, ph = round(paper_mm[0] / 25.4 * dpi), round(paper_mm[1] / 25.4 * dpi)
    w, h = photo.size
    gap = round(gap_mm / 25.4 * dpi)
    best = None
    for PW, PH in ((pw, ph), (ph, pw)):
        cols, rows = (PW - gap) // (w + gap), (PH - gap) // (h + gap)
        if best is None or cols * rows > best[0]:
            best = (cols * rows, cols, rows, PW, PH)
    _, cols, rows, PW, PH = best
    sheet = Image.new("RGB", (PW, PH), (255, 255, 255))
    ox, oy = (PW - cols * w - (cols - 1) * gap) // 2, (PH - rows * h - (rows - 1) * gap) // 2
    d = ImageDraw.Draw(sheet)
    for r in range(rows):
        for cc in range(cols):
            x, y = ox + cc * (w + gap), oy + r * (h + gap)
            sheet.paste(photo, (x, y))
            d.rectangle([x - 1, y - 1, x + w, y + h], outline=(200, 200, 200))
    return sheet


def jpeg_bytes(img: Image.Image, dpi: int) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=95, dpi=(dpi, dpi), subsampling=0)
    return buf.getvalue()


def load_rgb(src) -> np.ndarray:
    """src: đường dẫn hoặc bytes."""
    try:
        import pillow_heif  # type: ignore

        pillow_heif.register_heif_opener()
    except ImportError:
        pass
    img = Image.open(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src)
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        img = Image.alpha_composite(Image.new("RGBA", img.size, (255, 255, 255, 255)), img)
    return np.array(img.convert("RGB"))


class Processor:
    """Xử lý một ảnh -> danh sách (tên file, bytes JPEG) + cảnh báo."""

    def __init__(self, bg_model: str = "u2net_human_seg"):
        self.det = Detectors(bg_model)

    def process(self, src, stem: str, opt: Options) -> tuple[list[tuple[str, bytes]], list[str], Image.Image | None]:
        rgb = load_rgb(src)
        a = analyse(self.det, rgb, opt.straighten)
        outs, warns, preview = [], [], None
        if a.roll_deg:
            warns.append(f"đã xoay thẳng {a.roll_deg:+.1f}°")
        for size in opt.sizes:
            img, w = render(a, SPECS[size], opt)
            warns += [x for x in w if x not in warns]
            outs.append((f"{size}/{stem}.jpg", jpeg_bytes(img, opt.dpi)))
            preview = preview or img
            if opt.sheet:
                outs.append((f"trang_in_{size}/{stem}.jpg", jpeg_bytes(make_sheet(img, opt.dpi), opt.dpi)))
        return outs, warns, preview

    def close(self):
        self.det.close()


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def collect_inputs(inputs: list[str]) -> list[Path]:
    files: list[Path] = []
    for s in inputs:
        p = Path(s)
        if p.is_dir():
            files += sorted(f for f in p.rglob("*") if f.suffix.lower() in IMAGE_EXTS)
        elif p.is_file():
            files.append(p)
        else:
            print(f"Bỏ qua (không tồn tại): {s}", file=sys.stderr)
    return files


def parse_color(s: str) -> tuple[int, int, int]:
    s = s.lstrip("#")
    if len(s) != 6:
        raise argparse.ArgumentTypeError("màu dạng hex, vd FFFFFF")
    return tuple(int(s[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Tạo ảnh thẻ: tách nền, nền trắng, căn mặt/vai, làm đẹp da.")
    ap.add_argument("inputs", nargs="+", help="file ảnh hoặc thư mục")
    ap.add_argument("-o", "--output", default="ket_qua")
    ap.add_argument("-s", "--size", nargs="+", default=["3x4", "4x6"], choices=list(SPECS))
    ap.add_argument("--dpi", type=int, default=600, choices=[300, 600])
    ap.add_argument("--head-adj", type=int, default=0, help="-10..10: đầu nhỏ/to hơn, mỗi bước 2%%")
    ap.add_argument("--beauty", type=int, default=40, help="làm đẹp da 0..100 (0 = tắt)")
    ap.add_argument("--bright", type=int, default=30, help="tăng sáng người 0..100 (0 = tắt)")
    ap.add_argument("--no-sharpen", action="store_true")
    ap.add_argument("--bg", type=parse_color, default=(255, 255, 255))
    ap.add_argument("--model", default="u2net_human_seg",
                    help="tách nền: u2net_human_seg (mặc định), birefnet-portrait (đẹp, chậm), mediapipe (nhanh)")
    ap.add_argument("--no-straighten", action="store_true")
    ap.add_argument("--sheet", action="store_true", help="xuất thêm trang in 10x15cm")
    args = ap.parse_args(argv)

    files = collect_inputs(args.inputs)
    if not files:
        print("Không tìm thấy ảnh nào.", file=sys.stderr)
        return 1
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    opt = Options(args.size, args.dpi, args.bg, args.head_adj, args.beauty, not args.no_sharpen,
                  not args.no_straighten, args.sheet, args.bright)
    print(f"Khởi tạo model ({args.model}) ...", flush=True)
    proc = Processor(args.model)
    ok = fail = 0
    for i, f in enumerate(files, 1):
        print(f"[{i}/{len(files)}] {f.name}", flush=True)
        try:
            outs, warns, _ = proc.process(f, f.stem, opt)
            for name, data in outs:
                dst = out_dir / name
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(data)
            print(f"  -> {len(outs)} ảnh" + "".join(f"\n     ! {w}" for w in warns), flush=True)
            ok += 1
        except Exception as e:  # noqa: BLE001
            print(f"  LỖI: {e}", flush=True)
            fail += 1
    proc.close()
    print(f"\nXong: {ok} thành công, {fail} lỗi. Kết quả ở: {out_dir.resolve()}")
    return 0 if fail == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
