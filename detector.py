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
    def _make_ocr_variants(crop_bgr: np.ndarray) -> List[np.ndarray]:
        """Create multiple universal preprocessing variants for different label colors & ink types."""
        h, w = crop_bgr.shape[:2]
        if h > 0 and h != 96:
            scale = 96.0 / h
            resized_bgr = cv2.resize(
                crop_bgr,
                (max(1, int(w * scale)), 96),
                interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC,
            )
        else:
            resized_bgr = crop_bgr

        gray = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2GRAY)

        # Varian 1: Grayscale lembut + border terang (bagus untuk cetakan normal & inkjet)
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        v_gray = cv2.copyMakeBorder(
            blur,
            20,
            20,
            24,
            24,
            cv2.BORDER_CONSTANT,
            value=int(np.percentile(blur, 85)),
        )

        # Varian 2: Otsu Thresholding otomatis (memisahkan tinta hitam dari latar warna apa pun)
        _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if np.mean(otsu) < 127:
            otsu = cv2.bitwise_not(otsu)
        v_otsu = cv2.copyMakeBorder(
            otsu, 20, 20, 24, 24, cv2.BORDER_CONSTANT, value=255
        )

        # Varian 3: Gambar BGR asli dengan border terang
        mean_bgr = [int(np.percentile(resized_bgr[:, :, i], 85)) for i in range(3)]
        v_color = cv2.copyMakeBorder(
            resized_bgr, 20, 20, 24, 24, cv2.BORDER_CONSTANT, value=mean_bgr
        )

        return [v_gray, v_otsu, v_color]

    def _read_and_evaluate(
        self, crop_bgr: np.ndarray, reference_date: Optional[date] = None
    ) -> ParsedExpiry:
        """Try OCR across universal variants and return the first one that yields a valid date."""
        allow_chars = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz./- :"
        best_expiry = ParsedExpiry(
            raw_text="", parsed_date=None, status="Tidak Terbaca", days_left=None
        )

        for variant in self._make_ocr_variants(crop_bgr):
            texts = self.reader.readtext(
                variant,
                detail=0,
                paragraph=False,
                allowlist=allow_chars,
                width_ths=1.2,
            )
            raw_text = " ".join(texts).strip()
            if not raw_text:
                continue

            expiry = evaluate_expiry(raw_text, reference_date=reference_date)
            if expiry.parsed_date is not None:
                return expiry

            if len(raw_text) > len(best_expiry.raw_text):
                best_expiry = expiry

        return best_expiry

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
                    expiry = self._read_and_evaluate(
                        crop, reference_date=reference_date
                    )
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
