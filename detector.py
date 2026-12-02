"""Local YOLO (Ultralytics weights.pt) + EasyOCR expiration date detector."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import List, Optional, Tuple

import cv2
import easyocr
import numpy as np
import torch
from ultralytics import YOLO

from date_parser import ParsedExpiry, evaluate_expiry

STATUS_COLORS_BGR: dict[str, Tuple[int, int, int]] = {
    "Aman": (94, 197, 34),
    "Hampir Kedaluwarsa": (11, 158, 245),
    "Kedaluwarsa": (68, 68, 239),
    "Tidak Terbaca": (246, 130, 59),
}


@dataclass
class DetectionResult:
    """Single detected date region with YOLO confidence and OCR evaluation."""

    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    class_name: str
    confidence: float
    expiry: ParsedExpiry


class ExpiryDetector:
    """Combines local Ultralytics YOLO weights with EasyOCR and date parsing."""

    def __init__(self, weights_path: str = "weights.pt") -> None:
        self.weights_path = weights_path
        self.model = YOLO(weights_path)
        use_gpu = torch.cuda.is_available()
        self.reader = easyocr.Reader(["en"], gpu=use_gpu, verbose=False)

    @staticmethod
    def _prepare_ocr_image(gray_or_channel: np.ndarray) -> np.ndarray:
        """Resize gently and add quiet-zone border without distorting dot-matrix digits."""
        h, w = gray_or_channel.shape[:2]
        if h < 100:
            scale = max(2.0, 100.0 / max(h, 1))
            gray_or_channel = cv2.resize(
                gray_or_channel,
                (int(w * scale), int(h * scale)),
                interpolation=cv2.INTER_LINEAR,
            )

        smooth = cv2.GaussianBlur(gray_or_channel, (3, 3), 0)
        border_val = int(np.percentile(smooth, 88))
        return cv2.copyMakeBorder(
            smooth,
            top=24,
            bottom=24,
            left=28,
            right=28,
            borderType=cv2.BORDER_CONSTANT,
            value=border_val,
        )

    def _read_date_text(self, crop_bgr: np.ndarray) -> str:
        """Try standard grayscale first (works for all colors), then fallback to highest-contrast channel."""
        allow_chars = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz./- :"

        # 1. Kandidat utama: Grayscale standar (universal untuk semua kemasan)
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        img_gray = self._prepare_ocr_image(gray)
        texts_gray = self.reader.readtext(
            img_gray,
            detail=0,
            paragraph=False,
            allowlist=allow_chars,
            mag_ratio=1.5,
            width_ths=1.0,
        )
        best_text = " ".join(texts_gray).strip()

        # 2. Kandidat cadangan: Jika teks belum membentuk tanggal (>= 6 karakter), pilih channel warna dengan kontras tertinggi
        if len(best_text) < 6:
            channels = cv2.split(crop_bgr)  # B, G, R
            # Pilih channel dengan standar deviasi (kontras) paling tinggi
            best_channel = max(channels, key=lambda c: float(np.std(c)))
            img_contrast = self._prepare_ocr_image(best_channel)
            texts_alt = self.reader.readtext(
                img_contrast,
                detail=0,
                paragraph=False,
                allowlist=allow_chars,
                mag_ratio=1.5,
                width_ths=1.0,
            )
            alt_text = " ".join(texts_alt).strip()
            if len(alt_text) > len(best_text):
                best_text = alt_text

        return best_text

    def detect(
        self,
        image_bgr: np.ndarray,
        confidence: float = 0.25,
        run_ocr: bool = True,
        reference_date: Optional[date] = None,
    ) -> Tuple[np.ndarray, List[DetectionResult]]:
        """Run YOLO detection + optional OCR on a BGR image and return annotated image + results."""
        annotated = image_bgr.copy()
        img_h, img_w = image_bgr.shape[:2]

        yolo_results = self.model.predict(image_bgr, conf=confidence, verbose=False)
        boxes = yolo_results[0].boxes if yolo_results else None
        names = yolo_results[0].names if yolo_results else {}

        results: List[DetectionResult] = []
        if boxes is not None and len(boxes) > 0:
            for box in boxes:
                x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(img_w, x2)
                y2 = min(img_h, y2)
                if x2 <= x1 or y2 <= y1:
                    continue

                conf_score = float(box.conf[0].item())
                cls_id = int(box.cls[0].item())
                cls_name = str(names.get(cls_id, "Date"))

                if run_ocr:
                    pad_x = max(10, int((x2 - x1) * 0.15))
                    pad_y = max(10, int((y2 - y1) * 0.20))
                    cx1 = max(0, x1 - pad_x)
                    cy1 = max(0, y1 - pad_y)
                    cx2 = min(img_w, x2 + pad_x)
                    cy2 = min(img_h, y2 + pad_y)

                    crop = image_bgr[cy1:cy2, cx1:cx2]
                    raw_text = self._read_date_text(crop)
                    expiry = evaluate_expiry(raw_text, reference_date=reference_date)
                else:
                    expiry = ParsedExpiry(
                        raw_text="",
                        parsed_date=None,
                        status="Tidak Terbaca",
                        days_left=None,
                    )

                det = DetectionResult(
                    bbox=(x1, y1, x2, y2),
                    class_name=cls_name,
                    confidence=conf_score,
                    expiry=expiry,
                )
                results.append(det)
                self._draw_box(annotated, det)

        return annotated, results

    @staticmethod
    def _draw_box(image: np.ndarray, det: DetectionResult) -> None:
        """Draw bounding box and human-readable expiry label onto image."""
        x1, y1, x2, y2 = det.bbox
        color = STATUS_COLORS_BGR.get(det.expiry.status, (246, 130, 59))
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

        if det.expiry.parsed_date is not None:
            date_str = det.expiry.parsed_date.strftime("%d-%m-%Y")
            label = f"{det.expiry.status}: {date_str} ({det.confidence:.0%})"
        elif det.expiry.raw_text:
            label = f"OCR: {det.expiry.raw_text[:20]} ({det.confidence:.0%})"
        else:
            label = f"{det.class_name} ({det.confidence:.0%})"

        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.55
        thickness = 2
        (tw, th), baseline = cv2.getTextSize(label, font, scale, thickness)
        text_y = max(y1 - 8, th + 8)
        cv2.rectangle(
            image,
            (x1, text_y - th - 6),
            (x1 + tw + 8, text_y + baseline - 2),
            color,
            -1,
        )
        cv2.putText(
            image,
            label,
            (x1 + 4, text_y - 4),
            font,
            scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )


def pick_primary_expiry(results: List[DetectionResult]) -> Optional[DetectionResult]:
    """When multiple dates exist (e.g., MFG and EXP), return the latest parsed date."""
    valid = [r for r in results if r.expiry.parsed_date is not None]
    if not valid:
        return None
    return max(valid, key=lambda r: r.expiry.parsed_date)  # type: ignore[arg-type, return-value]
