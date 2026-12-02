"""Date parsing and expiration status utilities for OCR-extracted text."""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import date, datetime
from typing import List, Optional

MONTH_MAP: dict[str, int] = {
    "JAN": 1, "JANUARI": 1, "JANUARY": 1,
    "FEB": 2, "FEBRUARI": 2, "FEBRUARY": 2,
    "MAR": 3, "MARET": 3, "MARCH": 3,
    "APR": 4, "APRIL": 4,
    "MEI": 5, "MAY": 5,
    "JUN": 6, "JUNI": 6, "JUNE": 6,
    "JUL": 7, "JULI": 7, "JULY": 7,
    "AGU": 8, "AGT": 8, "AGUSTUS": 8, "AUG": 8, "AUGUST": 8,
    "SEP": 9, "SEPT": 9, "SEPTEMBER": 9,
    "OKT": 10, "OKTOBER": 10, "OCT": 10, "OCTOBER": 10,
    "NOV": 11, "NOVEMBER": 11,
    "DES": 12, "DESEMBER": 12, "DEC": 12, "DECEMBER": 12,
}


@dataclass
class ParsedExpiry:
    """Result of parsing an OCR string into a calendar date and status."""

    raw_text: str
    parsed_date: Optional[date]
    status: str  # "Aman", "Kedaluwarsa", "Tidak Terbaca"
    days_left: Optional[int]


def _normalize_year(year_val: int) -> int:
    """Convert 2-digit year into 4-digit year (e.g., 26 -> 2026)."""
    if year_val < 100:
        return 2000 + year_val
    return year_val


def _safe_date(year: int, month: int, day: Optional[int] = None) -> Optional[date]:
    """Construct a valid date within a realistic product shelf-life range (2020-2040)."""
    if not (2020 <= year <= 2040 and 1 <= month <= 12):
        return None
    if day is None:
        day = calendar.monthrange(year, month)[1]
    if not (1 <= day <= calendar.monthrange(year, month)[1]):
        return None
    return date(year, month, day)


def _clean_ocr_text(text: str) -> str:
    """Normalize common OCR mistakes and strip MFG/PROD date segments if EXP also exists."""
    cleaned = text.upper().strip()
    cleaned = cleaned.replace("|", "/").replace("\\", "/")
    cleaned = re.sub(r"\s+", " ", cleaned)
    # Hapus segmen tanggal produksi (MFG/PROD/PRD) agar tidak tertukar dengan EXP
    cleaned = re.sub(
        r"\b(?:MFG|MFD|PROD|PRD|PRODUCTION)[:.\s]*\d{1,2}[/\-. ]\d{1,2}[/\-. ]\d{2,4}\b",
        " ",
        cleaned,
    )
    return re.sub(r"\s+", " ", cleaned).strip()


def _parse_compact_digits(digits: str, allow_four_digits: bool = False) -> Optional[date]:
    """Parse compact digit strings: MMYY (with keyword), DDMMYY, DDMMYYYY, YYYYMMDD."""
    if len(digits) == 4 and allow_four_digits:
        mm, yy = int(digits[:2]), int(digits[2:])
        return _safe_date(_normalize_year(yy), mm, None)
    if len(digits) == 6:
        dd, mm, yy = int(digits[:2]), int(digits[2:4]), int(digits[4:])
        return _safe_date(_normalize_year(yy), mm, dd)
    if len(digits) == 8:
        d1 = _safe_date(int(digits[:4]), int(digits[4:6]), int(digits[6:8]))
        if d1:
            return d1
        return _safe_date(int(digits[4:8]), int(digits[2:4]), int(digits[:2]))
    return None


def extract_date_from_text(text: str) -> Optional[date]:
    """Extract the most likely expiration date (latest valid date) from noisy OCR text."""
    cleaned = _clean_ocr_text(text)
    if not cleaned:
        return None

    candidates: List[date] = []

    # 1. YYYY-MM-DD / YYYY/MM/DD / YYYY.MM.DD
    for m in re.finditer(r"\b(20\d{2})[/\-. ](\d{1,2})[/\-. ](\d{1,2})\b", cleaned):
        d = _safe_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if d:
            candidates.append(d)

    # 2. DD/MM/YYYY or DD/MM/YY
    for m in re.finditer(r"\b(\d{1,2})[/\-. ](\d{1,2})[/\-. ](\d{2,4})\b", cleaned):
        p1, p2, p3 = int(m.group(1)), int(m.group(2)), _normalize_year(int(m.group(3)))
        d = _safe_date(p3, p2, p1) or _safe_date(p3, p1, p2)
        if d:
            candidates.append(d)

    # 3. DD MMM YYYY or DD MMM YY
    month_names = "|".join(sorted(MONTH_MAP.keys(), key=len, reverse=True))
    for m in re.finditer(rf"\b(\d{{1,2}})\s*[/\-. ]?\s*({month_names})\s*[/\-. ]?\s*(\d{{2,4}})\b", cleaned):
        d = _safe_date(_normalize_year(int(m.group(3))), MONTH_MAP[m.group(2)], int(m.group(1)))
        if d:
            candidates.append(d)

    # 4. MMM YYYY or MMM YY
    for m in re.finditer(rf"\b({month_names})\s*[/\-. ]?\s*(\d{{2,4}})\b", cleaned):
        d = _safe_date(_normalize_year(int(m.group(2))), MONTH_MAP[m.group(1)], None)
        if d:
            candidates.append(d)

    # 5. MM/YYYY or MM/YY
    for m in re.finditer(r"\b(\d{1,2})[/\-.](\d{2,4})\b", cleaned):
        d = _safe_date(_normalize_year(int(m.group(2))), int(m.group(1)), None)
        if d:
            candidates.append(d)

    # 6. Compact digits after explicit EXP/ED/BB keywords (allows 4-digit MMYY)
    for m_exp in re.finditer(r"(?:EXP|ED|BB|USE BY|BEST BEFORE)[:.\s]*(\d{4}|\d{6}|\d{8})\b", cleaned):
        d = _parse_compact_digits(m_exp.group(1), allow_four_digits=True)
        if d:
            candidates.append(d)

    # 7. Standalone 6 or 8 digits only if no separated dates were found
    if not candidates:
        for m_num in re.finditer(r"\b(\d{6}|\d{8})\b", cleaned):
            d = _parse_compact_digits(m_num.group(1), allow_four_digits=False)
            if d:
                candidates.append(d)

    return max(candidates) if candidates else None


def evaluate_expiry(raw_text: str, reference_date: Optional[date] = None) -> ParsedExpiry:
    """Parse OCR text and evaluate its expiration status against reference_date."""
    ref = reference_date or datetime.now().date()
    parsed = extract_date_from_text(raw_text)
    if parsed is None:
        return ParsedExpiry(
            raw_text=raw_text.strip(),
            parsed_date=None,
            status="Tidak Terbaca",
            days_left=None,
        )

    days_left = (parsed - ref).days
    status = "Kedaluwarsa" if days_left < 0 else "Aman"

    return ParsedExpiry(
        raw_text=raw_text.strip(),
        parsed_date=parsed,
        status=status,
        days_left=days_left,
    )