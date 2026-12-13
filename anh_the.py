#!/usr/bin/env python3
"""
anh_the.py - Tạo ảnh thẻ hàng loạt: tách nền, ghép nền trắng, căn mặt/vai và
cắt đúng kích thước (3x4, 4x6, ...).

Quy trình cho mỗi ảnh:
  1. Tách nền người bằng rembg (U2Net human segmentation).
  2. Nhận diện khuôn mặt (MediaPipe Face Landmarker, 478 điểm) để lấy
     cằm, mắt, tâm mặt; tính góc nghiêng đầu để xoay thẳng.
  3. Xác định đỉnh đầu (kể cả tóc) từ mặt nạ tách nền.
  4. Nhận diện vai (MediaPipe Pose Landmarker) để kiểm tra ảnh có đủ vai.
  5. Tính khung cắt sao cho chiều cao đầu (đỉnh tóc -> cằm) chiếm đúng tỉ lệ
     của ảnh, mặt nằm giữa, chừa khoảng trống phía trên đầu theo chuẩn.
  6. Ghép nền trắng, xuất JPEG 300 DPI đúng kích thước pixel.

Ví dụ:
  python anh_the.py anh_goc/ -o ket_qua/ -s 3x4 4x6
  python anh_the.py anh.jpg -s 4x6 --sheet --debug
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

# Giảm log rườm rà của MediaPipe/TFLite
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE / "models"
MODEL_URLS = {
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
    "pose_landmarker_lite.task": "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic"}


# --------------------------------------------------------------------------- #
# Kích thước & chuẩn bố cục
# --------------------------------------------------------------------------- #
@dataclass
class PhotoSpec:
    name: str
    width_mm: float
    height_mm: float
    head_ratio: float  # (đỉnh tóc -> cằm) / chiều cao ảnh
    top_ratio: float  # khoảng trống trên đỉnh đầu / chiều cao ảnh

    def size_px(self, dpi: int) -> tuple[int, int]:
        return (round(self.width_mm / 25.4 * dpi), round(self.height_mm / 25.4 * dpi))


# Tỉ lệ mặc định theo thông lệ ảnh thẻ Việt Nam (ảnh có vai, đầu ~55-60% ảnh).
# Hộ chiếu 3.5x4.5 theo ICAO: đầu 32-36 mm / 45 mm (~75%).
SPECS = {
    "2x3": PhotoSpec("2x3", 20, 30, 0.58, 0.09),
    "3x4": PhotoSpec("3x4", 30, 40, 0.58, 0.09),
    "4x6": PhotoSpec("4x6", 40, 60, 0.55, 0.10),
    "3.5x4.5": PhotoSpec("3.5x4.5", 35, 45, 0.74, 0.07),
    "5x5": PhotoSpec("5x5", 50.8, 50.8, 0.60, 0.10),  # visa Mỹ 2x2 inch
}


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


class Detectors:
    def __init__(self, rembg_model: str):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        from rembg import new_session

        self.mp = mp
        self.face = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(ensure_model("face_landmarker.task"))),
                num_faces=3,
                min_face_detection_confidence=0.4,
            )
        )
        self.pose = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=BaseOptions(
                    model_asset_path=str(ensure_model("pose_landmarker_lite.task"))
                ),
                num_poses=1,
            )
        )
        self.rembg_session = new_session(rembg_model)

    def close(self):
        self.face.close()
        self.pose.close()

    def _mp_image(self, rgb: np.ndarray):
        return self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))

    def face_landmarks(self, rgb: np.ndarray) -> np.ndarray | None:
        """Trả về mảng (478, 2) toạ độ pixel của khuôn mặt lớn nhất."""
        h, w = rgb.shape[:2]
        # Ảnh quá lớn -> thu nhỏ để detect ổn định hơn
        scale = min(1.0, 1600 / max(h, w))
        small = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else rgb
        res = self.face.detect(self._mp_image(small))
        if not res.face_landmarks:
            return None
        best, best_area = None, -1.0
        for lms in res.face_landmarks:
            pts = np.array([[p.x * w, p.y * h] for p in lms], dtype=np.float64)
            area = np.ptp(pts[:, 0]) * np.ptp(pts[:, 1])
            if area > best_area:
                best, best_area = pts, area
        return best

    def shoulders(self, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        h, w = rgb.shape[:2]
        res = self.pose.detect(self._mp_image(rgb))
        if not res.pose_landmarks:
            return None
        lms = res.pose_landmarks[0]
        ls, rs = lms[11], lms[12]
        if min(ls.visibility or 0, rs.visibility or 0) < 0.3:
            return None
        return np.array([ls.x * w, ls.y * h]), np.array([rs.x * w, rs.y * h])

    def alpha_mask(self, rgb: np.ndarray, alpha_matting: bool) -> np.ndarray:
        from rembg import remove

        out = remove(
            Image.fromarray(rgb),
            session=self.rembg_session,
            alpha_matting=alpha_matting,
            alpha_matting_foreground_threshold=240,
            alpha_matting_background_threshold=15,
            alpha_matting_erode_size=8,
            post_process_mask=True,
        )
        return np.array(out)[:, :, 3]


# --------------------------------------------------------------------------- #
# Hình học
# --------------------------------------------------------------------------- #
# Chỉ số landmark của MediaPipe Face Mesh
LM_CHIN = 152
LM_FOREHEAD = 10
LM_FACE_LEFT = 234
LM_FACE_RIGHT = 454
LM_EYE_L = [33, 133, 159, 145]  # mắt bên phải ảnh nhìn từ người xem trái
LM_EYE_R = [362, 263, 386, 374]


def transform_pts(M: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ M[:, :2].T + M[:, 2]


def find_head_top(alpha: np.ndarray, cx: float, face_w: float, forehead_y: float, chin_y: float) -> float:
    """Tìm đỉnh đầu (tóc) trong mặt nạ alpha, quanh cột giữa mặt."""
    h, w = alpha.shape
    x0 = int(max(0, cx - 0.25 * face_w))
    x1 = int(min(w, cx + 0.25 * face_w))
    band = alpha[:, x0:x1] > 127
    # Chỉ xét phần phía trên trán
    face_h = chin_y - forehead_y
    y_limit = int(min(h, forehead_y))
    rows = np.where(band[:y_limit].mean(axis=1) > 0.15)[0]
    est_fallback = forehead_y - 0.35 * face_h
    if rows.size == 0:
        return est_fallback
    # Lấy dải liên tục chứa trán, đi ngược lên tới hàng trống đầu tiên
    top = y_limit
    row_set = set(rows.tolist())
    y = y_limit - 1
    while y >= 0 and y in row_set:
        top = y
        y -= 1
    # Tóc quá cao bất thường (vd mũ, tóc dựng) -> giới hạn
    top = max(top, forehead_y - 0.9 * face_h)
    if top >= forehead_y - 0.05 * face_h:  # mặt nạ hỏng -> ước lượng
        return est_fallback
    return float(top)


@dataclass
class Analysis:
    M_align: np.ndarray  # ma trận xoay thẳng (2x3) áp lên ảnh gốc
    roll_deg: float
    face_cx: float
    face_w: float
    chin_y: float
    forehead_y: float
    head_top_y: float
    eye_y: float
    shoulders: tuple[np.ndarray, np.ndarray] | None
    body_bottom_y: float
    landmarks: np.ndarray


def analyse(det: Detectors, rgb: np.ndarray, alpha: np.ndarray, straighten: bool) -> Analysis | None:
    lms = det.face_landmarks(rgb)
    if lms is None:
        return None
    eye_l = lms[LM_EYE_L].mean(axis=0)
    eye_r = lms[LM_EYE_R].mean(axis=0)
    dx, dy = eye_r - eye_l
    roll = math.degrees(math.atan2(dy, dx))
    if not straighten or abs(roll) < 0.5 or abs(roll) > 30:
        roll_applied = 0.0
    else:
        roll_applied = roll
    center = tuple(((eye_l + eye_r) / 2).tolist())
    M = cv2.getRotationMatrix2D(center, roll_applied, 1.0)

    h, w = alpha.shape
    if roll_applied:
        alpha_r = cv2.warpAffine(alpha, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
    else:
        alpha_r = alpha
    p = transform_pts(M, lms)

    face_cx = float((p[LM_FACE_LEFT, 0] + p[LM_FACE_RIGHT, 0]) / 2)
    face_w = float(abs(p[LM_FACE_RIGHT, 0] - p[LM_FACE_LEFT, 0]))
    chin_y = float(p[LM_CHIN, 1])
    forehead_y = float(p[LM_FOREHEAD, 1])
    eye_y = float((transform_pts(M, eye_l[None])[0, 1] + transform_pts(M, eye_r[None])[0, 1]) / 2)
    head_top = find_head_top(alpha_r, face_cx, face_w, forehead_y, chin_y)

    sh = det.shoulders(rgb)
    if sh is not None:
        sh = (transform_pts(M, sh[0][None])[0], transform_pts(M, sh[1][None])[0])

    ys = np.where((alpha_r > 127).any(axis=1))[0]
    body_bottom = float(ys.max()) if ys.size else float(h)

    return Analysis(M, roll_applied, face_cx, face_w, chin_y, forehead_y, head_top, eye_y, sh, body_bottom, p)


def render(
    rgb: np.ndarray,
    alpha: np.ndarray,
    a: Analysis,
    spec: PhotoSpec,
    dpi: int,
    bg: tuple[int, int, int],
) -> tuple[Image.Image, list[str]]:
    out_w, out_h = spec.size_px(dpi)
    warnings: list[str] = []

    head_h = a.chin_y - a.head_top_y
    head_ratio, top_ratio = spec.head_ratio, spec.top_ratio

    # Nếu ảnh gốc không đủ phần thân phía dưới (thân chạm mép dưới ảnh), thay
    # vì để trống/kéo giãn: tăng nhẹ khoảng trên đầu, nếu chưa đủ thì phóng to đầu.
    img_h = rgb.shape[0]
    body_cut = a.body_bottom_y >= img_h - 3
    avail = img_h - a.head_top_y  # từ đỉnh đầu tới mép dưới ảnh gốc
    need = head_h * (1 - top_ratio) / head_ratio  # từ đỉnh đầu tới mép dưới khung
    if body_cut and need > avail:
        MAX_TOP, MAX_HEAD = 0.14, 0.80
        t = 1 - avail * head_ratio / head_h
        if t <= MAX_TOP:
            top_ratio = t
        else:
            top_ratio = MAX_TOP
            head_ratio = min(MAX_HEAD, head_h * (1 - MAX_TOP) / avail)
        warnings.append(
            f"ảnh gốc chụp sát, thiếu phần ngực/vai -> đã tự chỉnh (đầu {head_ratio:.0%}, "
            f"trên đầu {top_ratio:.0%}); nên chụp rộng hơn"
        )

    scale = head_ratio * out_h / head_h
    crop_top = a.head_top_y - top_ratio * out_h / scale
    crop_left = a.face_cx - (out_w / 2) / scale
    crop_bottom = crop_top + out_h / scale

    # Kiểm tra vai
    if a.shoulders is not None:
        sh_y = max(a.shoulders[0][1], a.shoulders[1][1])
        if sh_y > crop_bottom:
            warnings.append("vai nằm ngoài khung - cân nhắc giảm --head-ratio")
    else:
        warnings.append("không nhận diện rõ vai")
    if body_cut and crop_bottom > img_h + 1:
        missing = (crop_bottom - img_h) * scale / out_h * 100
        warnings.append(f"mép dưới bị trống {missing:.0f}% do ảnh gốc quá sát")
    if scale > 1.5:
        warnings.append(f"độ phân giải gốc thấp (phóng to x{scale:.1f}), ảnh in có thể mờ")

    # Ma trận tổng: xoay thẳng -> dịch -> scale
    T = np.array([[scale, 0, -crop_left * scale], [0, scale, -crop_top * scale]], dtype=np.float64)
    M = T @ np.vstack([a.M_align, [0, 0, 1]])
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    rgb_o = cv2.warpAffine(rgb, M, (out_w, out_h), flags=interp, borderMode=cv2.BORDER_REPLICATE)
    alpha_o = cv2.warpAffine(alpha, M, (out_w, out_h), flags=interp, borderValue=0)

    af = (alpha_o.astype(np.float32) / 255.0)[..., None]
    bg_arr = np.array(bg, dtype=np.float32)[None, None, :]
    comp = rgb_o.astype(np.float32) * af + bg_arr * (1 - af)
    img = Image.fromarray(np.clip(comp + 0.5, 0, 255).astype(np.uint8))
    return img, warnings


def make_sheet(photo: Image.Image, dpi: int, paper_mm=(102, 152), gap_mm=2.0) -> Image.Image:
    """Xếp nhiều ảnh lên giấy 10x15 cm để in, có viền cắt mảnh."""
    pw, ph = round(paper_mm[0] / 25.4 * dpi), round(paper_mm[1] / 25.4 * dpi)
    w, h = photo.size
    gap = round(gap_mm / 25.4 * dpi)
    best = None
    for rot in (False, True):
        PW, PH = (ph, pw) if rot else (pw, ph)
        cols, rows = (PW - gap) // (w + gap), (PH - gap) // (h + gap)
        if best is None or cols * rows > best[0]:
            best = (cols * rows, rot, cols, rows, PW, PH)
    _, rot, cols, rows, PW, PH = best
    sheet = Image.new("RGB", (PW, PH), (255, 255, 255))
    ox = (PW - cols * w - (cols - 1) * gap) // 2
    oy = (PH - rows * h - (rows - 1) * gap) // 2
    from PIL import ImageDraw

    d = ImageDraw.Draw(sheet)
    for r in range(rows):
        for c in range(cols):
            x, y = ox + c * (w + gap), oy + r * (h + gap)
            sheet.paste(photo, (x, y))
            d.rectangle([x - 1, y - 1, x + w, y + h], outline=(200, 200, 200))
    return sheet


def debug_image(rgb: np.ndarray, a: Analysis) -> Image.Image:
    h, w = rgb.shape[:2]
    img = cv2.warpAffine(rgb, a.M_align, (w, h), borderMode=cv2.BORDER_REPLICATE).copy()
    t = max(2, w // 400)
    for x, y in a.landmarks[::4]:
        cv2.circle(img, (int(x), int(y)), t, (0, 255, 0), -1)
    for y, col in ((a.head_top_y, (255, 0, 0)), (a.chin_y, (0, 0, 255)), (a.eye_y, (255, 200, 0))):
        cv2.line(img, (0, int(y)), (w, int(y)), col, t)
    cv2.line(img, (int(a.face_cx), 0), (int(a.face_cx), h), (255, 0, 255), t)
    if a.shoulders:
        for s in a.shoulders:
            cv2.circle(img, (int(s[0]), int(s[1])), 6 * t, (255, 128, 0), -1)
    return Image.fromarray(img)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def load_rgb(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".heic":
        try:
            import pillow_heif  # type: ignore

            pillow_heif.register_heif_opener()
        except ImportError:
            raise RuntimeError("cần cài pillow-heif để đọc ảnh HEIC: pip install pillow-heif")
    img = ImageOps.exif_transpose(Image.open(path))
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bgw = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bgw, img)
    return np.array(img.convert("RGB"))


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
    ap = argparse.ArgumentParser(description="Tạo ảnh thẻ: tách nền, nền trắng, căn mặt/vai, cắt 3x4/4x6.")
    ap.add_argument("inputs", nargs="+", help="file ảnh hoặc thư mục")
    ap.add_argument("-o", "--output", default="ket_qua", help="thư mục xuất (mặc định: ket_qua)")
    ap.add_argument(
        "-s", "--size", nargs="+", default=["3x4", "4x6"], choices=list(SPECS),
        help="kích thước cm (mặc định: 3x4 4x6)",
    )
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--head-ratio", type=float, help="tỉ lệ đầu (đỉnh tóc->cằm)/chiều cao ảnh, ghi đè mặc định")
    ap.add_argument("--top-ratio", type=float, help="khoảng trống trên đầu/chiều cao ảnh, ghi đè mặc định")
    ap.add_argument("--bg", type=parse_color, default=(255, 255, 255), help="màu nền hex (mặc định FFFFFF)")
    ap.add_argument("--model", default="u2net_human_seg",
                    help="model rembg: u2net_human_seg (mặc định), birefnet-portrait (đẹp hơn, chậm), isnet-general-use")
    ap.add_argument("--alpha-matting", action="store_true", help="tinh chỉnh viền tóc (chậm hơn)")
    ap.add_argument("--no-straighten", action="store_true", help="không tự xoay thẳng đầu")
    ap.add_argument("--sheet", action="store_true", help="xuất thêm trang in 10x15cm xếp nhiều ảnh")
    ap.add_argument("--png", action="store_true", help="lưu thêm ảnh tách nền trong suốt (PNG)")
    ap.add_argument("--debug", action="store_true", help="lưu ảnh đánh dấu mặt/đỉnh đầu/cằm/vai")
    args = ap.parse_args(argv)

    files = collect_inputs(args.inputs)
    if not files:
        print("Không tìm thấy ảnh nào.", file=sys.stderr)
        return 1
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Khởi tạo model ({args.model}) ...", flush=True)
    det = Detectors(args.model)

    ok = fail = 0
    for i, f in enumerate(files, 1):
        print(f"[{i}/{len(files)}] {f.name}", flush=True)
        try:
            rgb = load_rgb(f)
            alpha = det.alpha_mask(rgb, args.alpha_matting)
            a = analyse(det, rgb, alpha, straighten=not args.no_straighten)
            if a is None:
                print("  LỖI: không tìm thấy khuôn mặt", flush=True)
                fail += 1
                continue
            if a.roll_deg:
                print(f"  xoay thẳng {a.roll_deg:+.1f}°")
            stem = f.stem
            if args.png:
                rgba = np.dstack([rgb, alpha])
                Image.fromarray(rgba).save(out_dir / f"{stem}_tach_nen.png")
            if args.debug:
                debug_image(rgb, a).save(out_dir / f"{stem}_debug.jpg", quality=85)
            for size in args.size:
                base = SPECS[size]
                spec = PhotoSpec(
                    base.name, base.width_mm, base.height_mm,
                    args.head_ratio or base.head_ratio,
                    args.top_ratio if args.top_ratio is not None else base.top_ratio,
                )
                img, warns = render(rgb, alpha, a, spec, args.dpi, args.bg)
                out = out_dir / f"{stem}_{size}.jpg"
                img.save(out, quality=95, dpi=(args.dpi, args.dpi), subsampling=0)
                msg = f"  -> {out.name} ({img.width}x{img.height}px)"
                print(msg + ("" if not warns else "\n     ! " + "\n     ! ".join(warns)), flush=True)
                if args.sheet:
                    make_sheet(img, args.dpi).save(
                        out_dir / f"{stem}_{size}_trang_in_10x15.jpg", quality=95, dpi=(args.dpi, args.dpi)
                    )
            ok += 1
        except Exception as e:  # noqa: BLE001
            print(f"  LỖI: {e}", flush=True)
            fail += 1
    det.close()
    print(f"\nXong: {ok} thành công, {fail} lỗi. Kết quả ở: {out_dir.resolve()}")
    return 0 if fail == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
