import html
import io
import re
import cv2
import torch
import numpy as np
import streamlit as st
import easyocr
from pathlib import Path
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

_HEIF_OPENER_REGISTERED = False
def _register_heif_opener():
    global _HEIF_OPENER_REGISTERED
    if _HEIF_OPENER_REGISTERED: return
    try:
        import pillow_heif
        pillow_heif.register_heif_opener()
        _HEIF_OPENER_REGISTERED = True
    except ImportError:
        pass

def decode_upload_to_bgr(uploaded_file) -> np.ndarray | None:
    raw = uploaded_file.getvalue()
    suffix = Path(uploaded_file.name or "").suffix.lower()
    if suffix in (".heic", ".heif"):
        _register_heif_opener()
        try:
            from PIL import Image
            im = Image.open(io.BytesIO(raw))
            rgb = im.convert("RGB")
            arr = np.asarray(rgb)
            return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        except Exception:
            return None
    buf = np.asarray(bytearray(raw), dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)

# -----------------------------
# Config & Paths
# -----------------------------
st.set_page_config(page_title="Car Plate + Brand (Faster R-CNN)", layout="wide")
st.title("Car Plate Detection System (Faster R-CNN + Brand)")

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
CAR_MODEL_PATH = MODELS_DIR / "car_detector_40ep.pth"
PLATE_MODEL_PATH = MODELS_DIR / "plate_faster_rcnn.pth"
BRAND_MODEL_PATH = MODELS_DIR / "logo_faster_rcnn.pth"

DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

BRAND_CLASSES = ["Background", "Honda", "Nissan", "Perodua", "Proton", "Toyota"]

PLATE_REGEX = re.compile(r"^[A-Z]{1,3}[0-9]{1,4}[A-Z]?$")

MIN_PLATE_CROP_W = 90
MIN_PLATE_CROP_H = 25
_PAD_X_STD = 0.03
_PAD_Y_STD = 0.08
_PAD_X_EXPAND = 0.10
_PAD_Y_EXPAND = 0.20

# -----------------------------
# Model Loaders
# -----------------------------
@st.cache_resource
def load_faster_rcnn(path, num_classes):
    if not path.exists(): return None
    model = fasterrcnn_resnet50_fpn(weights=None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model

@st.cache_resource
def load_car_model(): return load_faster_rcnn(CAR_MODEL_PATH, 2)

@st.cache_resource
def load_plate_model(): return load_faster_rcnn(PLATE_MODEL_PATH, 2)

@st.cache_resource
def load_brand_model(): return load_faster_rcnn(BRAND_MODEL_PATH, 6)

@st.cache_resource
def load_ocr():
    # Swapped PaddleOCR for EasyOCR (uses PyTorch automatically)
    return easyocr.Reader(['en'], gpu=torch.cuda.is_available())

# -----------------------------
# Inference Helper
# -----------------------------
def infer_faster_rcnn(model, bgr_img, conf_thresh):
    if model is None or bgr_img is None or bgr_img.size == 0: return []
    img_rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0
    tensor = tensor.unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        out = model(tensor)[0]
    results = []
    for i in range(len(out['boxes'])):
        score = out['scores'][i].item()
        if score >= conf_thresh:
            results.append({
                "xyxy": out['boxes'][i].cpu().numpy().astype(int).tolist(),
                "conf": score,
                "cls_id": int(out['labels'][i].item())
            })
    return results

# -----------------------------
# OCR Processing (Updated for EasyOCR)
# -----------------------------
def normalize_plate(text: str) -> str:
    text = text.upper().strip()
    return re.sub(r"[^A-Z0-9]", "", text)

def is_valid_plate(text: str) -> bool:
    return bool(PLATE_REGEX.fullmatch(text))

def preprocess_for_ocr(crop_bgr: np.ndarray):
    h, w = crop_bgr.shape[:2]
    if h < 10 or w < 20: return None
    up = cv2.resize(crop_bgr, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return th

def preprocess_for_ocr_grayscale_bgr(crop_bgr: np.ndarray):
    h, w = crop_bgr.shape[:2]
    if h < 10 or w < 20: return None
    up = cv2.resize(crop_bgr, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

def _ocr_lines_to_texts(result) -> list:
    texts = []
    if result:
        for item in result:
            # EasyOCR format: (bbox, text, confidence)
            if len(item) >= 2:
                t = normalize_plate(str(item[1]))
                if t: texts.append(t)
    return texts

def _pick_plate_string_from_texts(texts: list) -> str:
    if not texts: return ""
    valid = [t for t in texts if is_valid_plate(t)]
    if valid: return max(valid, key=len)
    candidates = [t for t in texts if 4 <= len(t) <= 10]
    if candidates: return max(candidates, key=len)
    return ""

def run_ocr_stable(crop_bgr: np.ndarray, ocr_engine) -> str:
    h, w = crop_bgr.shape[:2]
    if w < MIN_PLATE_CROP_W or h < MIN_PLATE_CROP_H: return ""
    def ocr_image(arr) -> str:
        if arr is None: return ""
        try: res = ocr_engine.readtext(arr)
        except Exception: return ""
        return _pick_plate_string_from_texts(_ocr_lines_to_texts(res))
    proc_bin = preprocess_for_ocr(crop_bgr)
    if proc_bin is not None:
        out = ocr_image(proc_bin)
        if out: return out
    proc_gray = preprocess_for_ocr_grayscale_bgr(crop_bgr)
    out = ocr_image(proc_gray)
    if out: return out
    return ""

def _extract_padded_crop(frame_bgr, x1, y1, x2, y2, fh, fw, pad_x_frac, pad_y_frac):
    pad_x = int((x2 - x1) * pad_x_frac)
    pad_y = int((y2 - y1) * pad_y_frac)
    x1p, y1p = max(0, x1 - pad_x), max(0, y1 - pad_y)
    x2p, y2p = min(fw - 1, x2 + pad_x), min(fh - 1, y2 + pad_y)
    if x2p <= x1p or y2p <= y1p: return None, None
    crop = frame_bgr[y1p:y2p, x1p:x2p]
    if crop.size == 0: return None, None
    return crop, (x1p, y1p, x2p, y2p)

def _crop_for_single_plate_box(frame_bgr, x1, y1, x2, y2, fh, fw):
    crop, _ = _extract_padded_crop(frame_bgr, x1, y1, x2, y2, fh, fw, _PAD_X_STD, _PAD_Y_STD)
    if crop is not None and crop.shape[1] >= MIN_PLATE_CROP_W and crop.shape[0] >= MIN_PLATE_CROP_H: return crop
    crop, _ = _extract_padded_crop(frame_bgr, x1, y1, x2, y2, fh, fw, _PAD_X_EXPAND, _PAD_Y_EXPAND)
    if crop is not None and crop.shape[1] >= MIN_PLATE_CROP_W and crop.shape[0] >= MIN_PLATE_CROP_H: return crop
    crop, _ = _extract_padded_crop(frame_bgr, x1, y1, x2, y2, fh, fw, _PAD_X_STD, _PAD_Y_STD)
    return crop

def _iou_xyxy(a: tuple, b: tuple) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = float(iw * ih)
    if inter <= 0: return 0.0
    area_a = float(max(0, ax2 - ax1) * max(0, ay2 - ay1))
    area_b = float(max(0, bx2 - bx1) * max(0, by2 - by1))
    return inter / max(1.0, area_a + area_b - inter)

def _dedupe_overlapping_cars(rows: list, iou_thr=0.55) -> list:
    if not rows: return []
    ordered = sorted(rows, key=lambda r: (r["conf"], r["area"]), reverse=True)
    kept = []
    for r in ordered:
        if all(_iou_xyxy(r["xyxy"], k["xyxy"]) < iou_thr for k in kept):
            kept.append(r)
    return kept

# -----------------------------
# Color Processing
# -----------------------------
def _hsv_center_to_single_color_label(h: float, s: float, v: float) -> str:
    h, s, v = float(h), float(s), float(v)
    if v < 38: return "Black"
    if s < 38:
        if v > 200: return "White"
        if v > 125: return "Gray"
        return "Dark gray"
    if h <= 10 or h >= 170: return "Red"
    if h <= 22: return "Orange"
    if h <= 35: return "Yellow"
    if h <= 85: return "Green"
    if h <= 130: return "Blue"
    if h <= 160: return "Purple"
    return "Brown"

def estimate_body_color_from_car_crop(car_crop_bgr: np.ndarray) -> tuple:
    if car_crop_bgr is None or car_crop_bgr.size < 30: return "Unknown", 0.0, None
    roi = car_crop_bgr
    mh = max(roi.shape[0], roi.shape[1])
    if mh > 260:
        scale = 260.0 / mh
        roi = cv2.resize(roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    rh, rw = roi.shape[:2]
    core = roi[int(rh * 0.20):int(rh * 0.85), int(rw * 0.10):int(rw * 0.90)]
    if core is not None and core.size > 30: roi = core
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    pixels = hsv.reshape(-1, 3).astype(np.float32)
    mask = (pixels[:, 2] > 20) & (pixels[:, 2] < 245) & (pixels[:, 1] > 10)
    if np.count_nonzero(mask) > pixels.shape[0] * 0.20: pixels = pixels[mask]
    n = pixels.shape[0]
    if n < 12: return "Unknown", 0.0, None
    k = 4 if n >= 100 else (3 if n >= 50 else 2)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 24, 1.0)
    try:
        _, lbls, centers = cv2.kmeans(np.ascontiguousarray(pixels), k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
        counts = np.bincount(lbls.flatten().astype(int), minlength=k)
        dom = int(np.argmax(counts))
        pct = 100.0 * float(counts[dom]) / max(1.0, float(np.sum(counts)))
        ch, cs, cv = centers[dom]
    except Exception:
        ch, cs, cv = np.mean(pixels, axis=0)
        pct = 100.0
    label = _hsv_center_to_single_color_label(ch, cs, cv)
    samp = cv2.cvtColor(np.uint8([[[int(round(ch)), int(round(cs)), int(round(cv))]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return label, pct, (int(samp[0]), int(samp[1]), int(samp[2]))

def _cls_name(cid: int, is_brand=False) -> str:
    if is_brand and 0 <= cid < len(BRAND_CLASSES): return BRAND_CLASSES[cid]
    return "Plate" if cid == 1 and not is_brand else str(cid)

def draw_car_first_detection_plot(frame_bgr, paired_rows, n_cars_raw=0):
    canvas = frame_bgr.copy()
    h = canvas.shape[0]
    for i, r in enumerate(paired_rows, start=1):
        c = r["car"]
        cx1, cy1, cx2, cy2 = c["xyxy"]
        cv2.rectangle(canvas, (cx1, cy1), (cx2, cy2), (240, 110, 30), 2)
        cv2.putText(canvas, f"car {c['conf']:.2f}", (cx1, max(cy1 - 10, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 110, 30), 2)
        cv2.putText(canvas, str(i), (cx1 + 4, min(cy2 - 8, cy1 + 24)), cv2.FONT_HERSHEY_SIMPLEX, 0.84, (240, 110, 30), 2)
        p = r["plate"]
        if p["xyxy"]:
            px1, py1, px2, py2 = p["xyxy"]
            cv2.rectangle(canvas, (px1, py1), (px2, py2), (0, 215, 255), 2)
            cv2.putText(canvas, f"plate {p['conf']:.2f}", (px1, max(py1 - 6, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 215, 255), 2)
            if p.get("body_color") and p["body_color"] != "Unknown":
                cv2.putText(canvas, p["body_color"][:22], (px1, min(py2 + 16, h - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 230, 255), 1)
        b = r.get("brand")
        if b:
            bx1, by1, bx2, by2 = b["xyxy"]
            cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (255, 128, 0), 2)
            cv2.putText(canvas, f"{b['label']} {b['score']:.2f}", (bx1, max(by1 - 8, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 128, 0), 2)
    count_txt = f"Cars detected: {n_cars_raw if n_cars_raw > 0 else len(paired_rows)}"
    cv2.putText(canvas, count_txt, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (245, 245, 245), 2)
    leg = "Car (orange) · Brand (blue) · Plate (amber)"
    cv2.putText(canvas, leg, (8, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
    return canvas

# -----------------------------
# HTML UI
# -----------------------------
_RCARD_BOX = (
    "border:1px solid rgba(128,132,149,0.22);border-radius:14px;padding:1.25rem 1.5rem;"
    "background:rgba(128,132,149,0.06);box-sizing:border-box;"
)
_RESULT_CARD_MIN_PX = 300
_RCARD_CELL = (
    f"{_RCARD_BOX} min-height:{_RESULT_CARD_MIN_PX}px;height:100%;width:100%;max-width:100%;"
    "display:flex;flex-direction:column;align-items:stretch;box-sizing:border-box;"
)

def _result_card_title(label: str) -> str:
    return f'<p style="margin:0 0 10px 0;font-size:11px;font-weight:700;letter-spacing:0.12em;color:rgba(128,132,149,0.92);">{html.escape(label)}</p>'

def _result_pill(kind: str, text: str) -> str:
    if kind == "ok": bg, fg = "rgba(46,125,50,0.16)", "rgba(30,95,35,0.95)"
    elif kind == "warn": bg, fg = "rgba(230,126,34,0.18)", "rgba(140,80,0,0.95)"
    else: bg, fg = "rgba(128,132,149,0.14)", "rgba(70,72,82,0.95)"
    return f'<span style="display:inline-block;padding:5px 14px;border-radius:999px;background:{bg};color:{fg};font-size:12px;font-weight:600;">{html.escape(text)}</span>'

def _plate_ocr_card_html(plate_txt: str, has_crop: bool) -> str:
    if not has_crop:
        body = "<p style='margin:0;font-size:14px;line-height:1.45;color:rgba(128,132,149,0.88);'>Could not build a crop for OCR (box too small or invalid).</p>"
        return f'<div style="{_RCARD_CELL}">{_result_card_title("License plate · OCR")}<div style="margin-bottom:10px;">{_result_pill("warn", "No crop")}</div><p style="margin:0 0 8px 0;font-size:1.65rem;font-weight:800;font-family:ui-monospace,Consolas,monospace;word-break:break-word;overflow-wrap:anywhere;">—</p><div style="flex:1;min-height:8px;"></div><div style="margin-top:auto;">{body}</div></div>'
    if plate_txt and is_valid_plate(plate_txt):
        pill, sub = _result_pill("ok", "Valid MY pattern"), "OCR matches the general Malaysia plate pattern."
    elif plate_txt:
        pill, sub = _result_pill("warn", "Review format"), "Raw OCR does not match the default pattern — verify visually if needed."
    else:
        pill, sub = _result_pill("warn", "No OCR text"), "No reliable characters were read from the detected plate region."
    val = html.escape(plate_txt) if plate_txt else "—"
    return f'<div style="{_RCARD_CELL}">{_result_card_title("License plate · OCR")}<div style="margin-bottom:10px;">{pill}</div><p style="margin:0 0 8px 0;font-size:1.85rem;font-weight:800;font-family:ui-monospace,Consolas,monospace;letter-spacing:0.1em;line-height:1.2;word-break:break-word;overflow-wrap:anywhere;">{val}</p><div style="flex:1;min-height:8px;"></div><p style="margin:0;margin-top:auto;font-size:13px;line-height:1.45;color:rgba(128,132,149,0.88);">{html.escape(sub)}</p></div>'

def _brand_card_html(deployed: bool, label: str, score: float, weights_hint: str = "") -> str:
    head = _result_card_title("Car brand / model")
    grow = '<div style="flex:1;min-height:4px;"></div>'
    if not deployed:
        pill = _result_pill("muted", "Unavailable")
        hint = f" Missing weights: <code style='font-size:12px;'>{html.escape(weights_hint)}</code>." if weights_hint else ""
        inner = f'<div style="flex:1;display:flex;flex-direction:column;justify-content:center;min-height:0;"><p style="margin:0;font-size:14px;line-height:1.5;color:rgba(128,132,149,0.88);">Model not deployed for this app.{hint}</p></div>'
    elif not label:
        pill = _result_pill("warn", "No detection")
        inner = '<div style="flex:1;display:flex;flex-direction:column;justify-content:center;min-height:0;"><p style="margin:0;font-size:14px;line-height:1.45;color:rgba(128,132,149,0.88);">Nothing confident enough to report for this image.</p></div>'
    else:
        pill = _result_pill("ok", "Detected")
        main = f"<p style='margin:0 0 6px 0;font-size:1.35rem;font-weight:750;line-height:1.3;word-break:break-word;overflow-wrap:anywhere;'>{html.escape(label)}</p><p style='margin:0;font-size:13px;color:rgba(128,132,149,0.85);'>Confidence · {score:.2f}</p>"
        inner = f'<div style="flex:1;display:flex;flex-direction:column;min-height:0;">{main}{grow}</div>'
    return f'<div style="{_RCARD_CELL}">{head}<div style="margin-bottom:10px;">{pill}</div>{inner}</div>'

def _body_color_card_html(label: str, pct: float = 0.0) -> str:
    hint = "Dominant color from detected car object"
    if label and label != "Unknown": pill = _result_pill("ok", "Estimate")
    else: pill = _result_pill("warn", "Unknown")
    shown = label or "Unknown"
    if label and label != "Unknown" and pct > 0: shown = f"{label} ({pct:.0f}%)"
    return f'<div style="{_RCARD_CELL}">{_result_card_title("Body color (OpenCV)")}<div style="margin-bottom:10px;">{pill}</div><p style="margin:0 0 4px 0;font-size:1.15rem;font-weight:750;line-height:1.35;word-break:break-word;overflow-wrap:anywhere;">{html.escape(shown)}</p><div style="flex:1;min-height:8px;"></div><p style="margin:0;margin-top:auto;font-size:12px;line-height:1.4;color:rgba(128,132,149,0.85);">{html.escape(hint)}</p></div>'

def _build_results_table_html(paired_rows: list, brand_model) -> str:
    col_pad = (
        "padding:0 10px 0 0;border:none!important;border-width:0!important;vertical-align:top;width:34%;",
        "padding:0 10px;border:none!important;border-width:0!important;vertical-align:top;width:33%;",
        "padding:0 0 0 10px;border:none!important;border-width:0!important;vertical-align:top;width:33%;",
    )
    chunks = [
        '<div class="cdr-results-table-wrap" style="width:100%;max-width:100%;box-sizing:border-box;">',
        "<style>.cdr-results-table-wrap table,.cdr-results-table-wrap tbody,.cdr-results-table-wrap tr,.cdr-results-table-wrap td,.cdr-results-table-wrap th{border:none!important;border-width:0!important;border-style:none!important;outline:none!important;box-shadow:none!important;background:transparent!important;}.cdr-results-table-wrap table{border-spacing:0!important;border-collapse:collapse!important;}.cdr-results-table-wrap td+td,.cdr-results-table-wrap tr+tr td{border-left:none!important;border-top:none!important;}</style>",
        '<table role="presentation" style="width:100%;max-width:100%;table-layout:fixed;border-collapse:collapse!important;border-spacing:0!important;border:none!important;margin:0;padding:0;"><colgroup><col style="width:34%" /><col style="width:33%" /><col style="width:33%" /></colgroup><tbody>',
    ]
    n_cars = len(paired_rows)
    for i, row in enumerate(paired_rows, start=1):
        plate, brand = row["plate"], row["brand"]
        ph = _plate_ocr_card_html(plate.get("plate_txt", ""), plate.get("crop") is not None)
        bh = _brand_card_html(brand_model is not None, brand["label"] if brand else "", brand["score"] if brand else 0.0, weights_hint="models/logo_faster_rcnn.pth")
        ch = _body_color_card_html(plate.get("body_color", "Unknown"), float(plate.get("body_color_pct", 0.0) or 0.0))
        chunks.append(f'<tr><td colspan="3" style="padding:22px 0 12px 0;border:none!important;border-width:0!important;"><div style="font-size:1.08rem;font-weight:650;letter-spacing:0.03em;color:inherit;padding-bottom:4px;margin:0;">Car {i}</div></td></tr>')
        chunks.append('<tr style="vertical-align:top;border:none!important;border-width:0!important;">')
        for cell_html, cst in zip((ph, bh, ch), col_pad):
            chunks.append(f'<td style="{cst}"><div style="display:flex;align-items:stretch;min-height:{_RESULT_CARD_MIN_PX}px;height:100%;width:100%;box-sizing:border-box;">{cell_html}</div></td>')
        chunks.append("</tr>")
        if i < n_cars: chunks.append('<tr><td colspan="3" style="padding:0;height:16px;border:none!important;border-width:0!important;font-size:0;line-height:0;">&nbsp;</td></tr>')
    chunks.append("</tbody></table></div>")
    return "".join(chunks)

def render_results_section(paired_rows: list, brand_model, n_cars_raw: int = 0):
    st.markdown("### Results")
    st.markdown("<hr style='margin:0.4rem 0 1.2rem 0;border:none;border-top:1px solid rgba(128,132,149,0.2);' />", unsafe_allow_html=True)
    n_rows = len(paired_rows)
    if n_cars_raw > 0:
        st.markdown(
            f'<div style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin:0 0 8px 0;"><div style="{_RCARD_BOX} padding:0.75rem 1rem;">{_result_card_title("Total cars detected")}<p style="margin:0;font-size:1.5rem;font-weight:800;line-height:1.2;">{n_cars_raw}</p></div><div style="{_RCARD_BOX} padding:0.75rem 1rem;">{_result_card_title("Showing")}<p style="margin:0;font-size:1.5rem;font-weight:800;line-height:1.2;">{n_rows}</p></div></div><p style="margin:0 0 10px 0;font-size:12px;line-height:1.4;color:rgba(128,132,149,0.92);">Order from left to right.</p></div>',
            unsafe_allow_html=True,
        )
    if not paired_rows:
        st.markdown(f'<div style="{_RCARD_BOX} min-height:100px;">{_result_card_title("Car objects")}<div style="margin-bottom:10px;">{_result_pill("warn", "Not detected")}</div><p style="margin:0;font-size:15px;line-height:1.5;color:rgba(128,132,149,0.9);">No car objects were found on this upload.</p></div>', unsafe_allow_html=True)
        return
    st.markdown(_build_results_table_html(paired_rows, brand_model), unsafe_allow_html=True)

# -----------------------------
# Main App Flow
# -----------------------------
try:
    car_model = load_car_model()
    plate_model = load_plate_model()
    brand_model = load_brand_model()
    ocr_engine = load_ocr()
except Exception as e:
    st.error(f"Model load failed: {e}. Check if your .pth files are in the 'models' folder.")
    st.stop()

st.sidebar.header("Faster R-CNN Settings")
car_conf = st.sidebar.slider("Car confidence", 0.0, 1.0, 0.40, 0.05)
plate_conf = st.sidebar.slider("Plate confidence", 0.0, 1.0, 0.30, 0.05)
brand_conf = st.sidebar.slider("Brand confidence", 0.0, 1.0, 0.40, 0.05)
max_cars = st.sidebar.number_input("Max cars", 1, 15, 2)

st.subheader("Upload an image")
img_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "heic"])

if img_file:
    frame = decode_upload_to_bgr(img_file)
    if frame is None:
        st.error("Failed to read image.")
        st.stop()
    
    # 1. Car Detection
    raw_cars = infer_faster_rcnn(car_model, frame, car_conf)
    n_cars_raw = len(raw_cars)
    
    for c in raw_cars:
        x1, y1, x2, y2 = c['xyxy']
        c['area'] = (x2 - x1) * (y2 - y1)
        c['x_center'] = (x1 + x2) / 2.0
    
    raw_cars = _dedupe_overlapping_cars(raw_cars, 0.55)
    raw_cars = sorted(raw_cars, key=lambda x: x['area'], reverse=True)[:max_cars]
    cars_ltr = sorted(raw_cars, key=lambda x: x['x_center'])

    paired_rows = []
    
    # 2. Iterate through each detected car
    for c in cars_ltr:
        x1, y1, x2, y2 = c["xyxy"]
        car_crop = frame[y1:y2, x1:x2]
        if car_crop.size == 0: continue
        
        # Plate Detection
        raw_plates = infer_faster_rcnn(plate_model, car_crop, plate_conf)
        plate_data = {"xyxy": None, "crop": None, "conf": 0.0, "plate_txt": "", "body_color": "Unknown"}
        
        if raw_plates:
            best_p = max(raw_plates, key=lambda p: (p['xyxy'][2]-p['xyxy'][0])*(p['xyxy'][3]-p['xyxy'][1]))
            px1, py1, px2, py2 = best_p['xyxy']
            
            plate_data["xyxy"] = (x1 + px1, y1 + py1, x1 + px2, y1 + py2)
            plate_data["conf"] = best_p["conf"]
            plate_crop = _crop_for_single_plate_box(car_crop, px1, py1, px2, py2, car_crop.shape[0], car_crop.shape[1])
            plate_data["crop"] = plate_crop
            if plate_crop is not None:
                plate_data["plate_txt"] = run_ocr_stable(plate_crop, ocr_engine)
                
        # Brand Detection
        brand_data = None
        raw_brands = infer_faster_rcnn(brand_model, car_crop, brand_conf)
        if raw_brands:
            best_b = max(raw_brands, key=lambda b: b['score'] if 'score' in b else b['conf'])
            bx1, by1, bx2, by2 = best_b['xyxy']
            brand_data = {
                "xyxy": (x1 + bx1, y1 + by1, x1 + bx2, y1 + by2),
                "conf": best_b["conf"],
                "score": best_b["conf"],
                "label": _cls_name(best_b["cls_id"], is_brand=True)
            }
            
        # Color Extraction
        clab, cpct, cbgr = estimate_body_color_from_car_crop(car_crop)
        plate_data["body_color"] = clab
        plate_data["body_color_pct"] = cpct
        
        paired_rows.append({"car": c, "plate": plate_data, "brand": brand_data})

    # Display Combined Plot
    st.subheader("Detections")
    st.image(
        draw_car_first_detection_plot(frame, paired_rows, n_cars_raw)[:, :, ::-1],
        caption="Combined: Car + Plate + Brand + Color", 
        use_column_width=True
    )
    
    # Display HTML Results
    render_results_section(paired_rows, brand_model, n_cars_raw)