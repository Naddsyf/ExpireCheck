"""ExpireCheck — Full-Width Desktop Dashboard for Product Expiration Date Detection."""

from __future__ import annotations

import tempfile
from datetime import datetime
from pathlib import Path

import av
import cv2
import numpy as np
import streamlit as st
from PIL import Image
from pillow_heif import register_heif_opener
register_heif_opener()
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

from detector import DetectionResult, ExpiryDetector, pick_primary_expiry

DEFAULT_WEIGHTS_PATH = "weights.pt"

st.set_page_config(
    page_title="ExpireCheck — Deteksi Tanggal Kedaluwarsa",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
/* Paksa latar utama dan header tetap terang pastel */
.stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
    background-color: #FDFBFF !important;
    color: #1E1B4B !important;
}

.block-container {
    padding-top: 1.5rem !important;
    padding-bottom: 2.5rem !important;
    padding-left: 2.5rem !important;
    padding-right: 2.5rem !important;
    max-width: 100% !important;
}

/* Sidebar Putih Pastel */
[data-testid="stSidebar"] {
    background-color: #FFFFFF !important;
    border-right: 1px solid #EDE9FE !important;
}
[data-testid="stSidebar"] * {
    color: #1E1B4B !important;
}
[data-testid="stSidebar"] .stButton > button {
    background-color: #F5F3FF !important;
    border: 1px solid #DDD6FE !important;
    color: #4C1D95 !important;
    border-radius: 10px !important;
    text-align: left !important;
    justify-content: flex-start !important;
    padding: 0.55rem 0.9rem !important;
    font-weight: 600 !important;
    transition: all 0.15s ease;
}
[data-testid="stSidebar"] .stButton > button:hover {
    background-color: #EDE9FE !important;
    border-color: #C4B5FD !important;
    color: #5B21B6 !important;
}
[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background-color: #8B5CF6 !important;
    color: #FFFFFF !important;
    border-color: #8B5CF6 !important;
    font-weight: 700 !important;
}
[data-testid="stSidebar"] .stButton > button[kind="primary"] * {
    color: #FFFFFF !important;
}
[data-testid="stSidebar"] [data-baseweb="input"],
[data-testid="stSidebar"] [data-baseweb="base-input"] {
    background-color: #FAF5FF !important;
    border-color: #DDD6FE !important;
}
[data-testid="stSidebar"] input {
    color: #1E1B4B !important;
}

/* Hero Banner Pastel Lavender & Soft Peach */
.hero-banner {
    background: linear-gradient(125deg, #FFFFFF 0%, #F3E8FF 55%, #FFE4E6 100%);
    border: 1px solid #E9D5FF;
    border-radius: 18px;
    padding: 2.2rem 2.4rem;
    margin-bottom: 1.5rem;
    box-shadow: 0 4px 18px rgba(139, 92, 246, 0.08);
}
.hero-pill {
    display: inline-block;
    background: #EDE9FE;
    color: #6D28D9;
    font-weight: 700;
    font-size: 0.78rem;
    padding: 0.3rem 0.85rem;
    border-radius: 999px;
    margin-bottom: 0.85rem;
}
.hero-title {
    font-size: 2.15rem;
    font-weight: 800;
    color: #1E1B4B;
    line-height: 1.2;
    margin: 0 0 0.65rem 0;
}
.hero-desc {
    font-size: 1.02rem;
    color: #4B5563;
    margin: 0;
    max-width: 780px;
}

/* Kartu Fitur */
/* Efek hover lembut pada kartu fitur */
.ec-card {
    background: #FFFFFF;
    border: 1px solid #EDE9FE;
    border-radius: 16px;
    padding: 1.35rem 1.45rem;
    height: 100%;
    box-shadow: 0 2px 10px rgba(139, 92, 246, 0.05);
    transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
}
.ec-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 10px 24px rgba(139, 92, 246, 0.14);
    border-color: #C4B5FD;
}


.ec-card-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: #7C3AED;
    margin-bottom: 0.4rem;
}
.ec-card-desc {
    font-size: 0.92rem;
    color: #4B5563;
    line-height: 1.5;
}

/* Panel Hasil */
.result-panel {
    background: #FFFFFF;
    border: 1px solid #EDE9FE;
    border-radius: 16px;
    padding: 1.4rem 1.5rem;
    box-shadow: 0 3px 12px rgba(139, 92, 246, 0.06);
}
.result-label {
    font-size: 0.78rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #6B7280;
    margin-top: 0.85rem;
    margin-bottom: 0.2rem;
}
.result-value {
    font-size: 1.08rem;
    font-weight: 700;
    color: #1E1B4B;
}

/* Status Badges */
.badge-aman {
    display: inline-block;
    background: #DCFCE7;
    color: #15803D;
    border: 1px solid #86EFAC;
    font-weight: 700;
    font-size: 0.92rem;
    padding: 0.42rem 0.9rem;
    border-radius: 10px;
}
.badge-hampir {
    display: inline-block;
    background: #FEF3C7;
    color: #B45309;
    border: 1px solid #FCD34D;
    font-weight: 700;
    font-size: 0.92rem;
    padding: 0.42rem 0.9rem;
    border-radius: 10px;
}
.badge-expired {
    display: inline-block;
    background: #FEE2E2;
    color: #B91C1C;
    border: 1px solid #FCA5A5;
    font-weight: 700;
    font-size: 0.92rem;
    padding: 0.42rem 0.9rem;
    border-radius: 10px;
}
.badge-unknown {
    display: inline-block;
    background: #FEF3C7;
    color: #B45309;
    border: 1px solid #FCD34D;
    font-weight: 700;
    font-size: 0.92rem;
    padding: 0.42rem 0.9rem;
    border-radius: 10px;
}

/*efek hover lembut pada tombol utama*/
.main div.stButton > button[kind="primary"] {
    background-color: #8B5CF6 !important;
    border-color: #8B5CF6 !important;
    color: #FFFFFF !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    transition: transform 0.18s ease, box-shadow 0.18s ease, background-color 0.18s ease !important;
}
.main div.stButton > button[kind="primary"]:hover {
    background-color: #7C3AED !important;
    border-color: #7C3AED !important;
    transform: translateY(-2px);
    box-shadow: 0 6px 16px rgba(124, 58, 237, 0.25) !important;
}
[data-testid="stFileUploaderDropzone"] {
    background-color: #FAF5FF !important;
    border: 1.5px dashed #C4B5FD !important;
    border-radius: 12px !important;
}
/* Penyesuaian otomatis saat dibuka di layar HP */
@media (max-width: 768px) {
    .block-container {
        padding-left: 1rem !important;
        padding-right: 1rem !important;
        padding-top: 1rem !important;
    }
    .hero-banner {
        padding: 1.4rem 1.2rem !important;
    }
    .hero-title {
        font-size: 1.45rem !important;
    }
    .hero-desc {
        font-size: 0.92rem !important;
    }
}
</style>
"""

@st.cache_resource(show_spinner="Memuat model deteksi & OCR...")
def load_detector(weights_path: str) -> ExpiryDetector:
    """Cache the YOLO + EasyOCR detector instance across Streamlit reruns."""
    return ExpiryDetector(weights_path=weights_path)


def init_state() -> None:
    """Initialize session state keys for navigation and scan history."""
    if "page" not in st.session_state:
        st.session_state.page = "Beranda"
    if "history" not in st.session_state:
        st.session_state.history = []
    if "img_uploader_key" not in st.session_state:
        st.session_state.img_uploader_key = 0
    if "vid_uploader_key" not in st.session_state:
        st.session_state.vid_uploader_key = 0

def add_history(mode: str, results: list[DetectionResult]) -> None:
    """Record a scan summary into session history (most recent first)."""
    primary = pick_primary_expiry(results)
    if primary and primary.expiry.parsed_date:
        date_str = primary.expiry.parsed_date.strftime("%d-%m-%Y")
        status = primary.expiry.status
        conf = f"{primary.confidence:.0%}"
        raw_text = primary.expiry.raw_text or "-"
    elif results:
        date_str = "-"
        status = "Tidak Terbaca"
        conf = f"{results[0].confidence:.0%}"
        raw_text = results[0].expiry.raw_text or "-"
    else:
        return

    st.session_state.history.insert(
        0,
        {
            "Waktu": datetime.now().strftime("%H:%M:%S"),
            "Metode": mode,
            "Tanggal": date_str,
            "Teks OCR": raw_text,
            "Confidence": conf,
            "Status": status,
        },
    )
    st.session_state.history = st.session_state.history[:20]


def _status_badge_html(status: str, days_left: int | None) -> str:
    """Return HTML badge for the 3 core expiration statuses."""
    if status == "Aman":
        extra = f" ({days_left} hari lagi)" if days_left is not None else ""
        return f'<span class="badge-aman">HIJAU — Produk Masih Berlaku{extra}</span>'
    if status == "Kedaluwarsa":
        extra = f" (lewat {abs(days_left)} hari)" if days_left is not None else ""
        return f'<span class="badge-expired">MERAH — Produk Sudah Kedaluwarsa{extra}</span>'
    return '<span class="badge-hampir">KUNING — Tanggal Tidak Terbaca / Perlu Pemeriksaan Manual</span>'


def render_result_info(
    results: list[DetectionResult],
    timestamp_sec: float | None = None,
    reset_key: str | None = None,
) -> None:
    """Render the structured 'Informasi Hasil' card beside the detected preview."""
    if not results:
        st.markdown(
            """
            <div class="result-panel">
                <div class="ec-card-title">Informasi Hasil</div>
                <div style="margin:0.5rem 0;">
                    <span class="badge-hampir">KUNING — Tanggal Tidak Terbaca / Perlu Pemeriksaan Manual</span>
                </div>
                <p class="ec-card-desc">
                    Area tanggal belum terdeteksi. Coba dekatkan kemasan ke kamera, pastikan pencahayaan cukup,
                    atau turunkan nilai <b>Confidence Threshold</b> di sidebar.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if reset_key is not None:
            st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
            if st.button("🔄 Periksa Produk Lain", key=f"btn_reset_{reset_key}", use_container_width=True):
                st.session_state[reset_key] += 1
                st.rerun()
        return

    primary = pick_primary_expiry(results)
    target = primary if primary is not None else results[0]
    exp = target.expiry
    formatted_date = exp.parsed_date.strftime("%d %B %Y") if exp.parsed_date else "Belum terbaca"
    raw_ocr = exp.raw_text if exp.raw_text else "-"
    badge = _status_badge_html(exp.status, exp.days_left)
    ts_block = (
        f'<div class="result-label">Timestamp Ditemukan</div><div class="result-value">{timestamp_sec:.1f} detik</div>'
        if timestamp_sec is not None
        else ""
    )

    st.markdown(
        f"""
        <div class="result-panel">
            <div class="ec-card-title">Informasi Hasil</div>
            <div class="result-label">Tanggal Kedaluwarsa (OCR)</div>
            <div class="result-value">{raw_ocr}</div>
            <div class="result-label">Tanggal Terformat</div>
            <div class="result-value">{formatted_date}</div>
            <div class="result-label">Status Produk</div>
            <div style="margin-top:0.25rem; margin-bottom:0.4rem;">{badge}</div>
            <div class="result-label">Confidence Score</div>
            <div class="result-value">{target.confidence:.1%}</div>
            {ts_block}
        </div>
        """,
        unsafe_allow_html=True,
    )

    if len(results) > 1:
        with st.expander(f"Lihat Semua Deteksi ({len(results)} kotak)"):
            rows = [
                {
                    "No": i,
                    "Confidence": f"{d.confidence:.1%}",
                    "Teks OCR": d.expiry.raw_text or "-",
                    "Tanggal": d.expiry.parsed_date.strftime("%d-%m-%Y") if d.expiry.parsed_date else "-",
                    "Status": d.expiry.status,
                }
                for i, d in enumerate(results, start=1)
            ]
            st.dataframe(rows, use_container_width=True, hide_index=True)

    if reset_key is not None:
        st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
        if st.button("🔄 Periksa Produk Lain", key=f"btn_reset_{reset_key}", use_container_width=True):
            st.session_state[reset_key] += 1
            st.rerun()

def render_sidebar() -> tuple[float, datetime.date]:
    """Render left sidebar navigation and compact detection settings."""
    with st.sidebar:
        st.markdown("## 🛡️ ExpireCheck")
        st.caption("Deteksi Tanggal Kedaluwarsa")
        st.divider()

        pages = [
            ("Beranda", "🏠  Beranda"),
            ("Scanner", "📷  Scanner"),
            ("Riwayat", "🕘  Riwayat"),
        ]
        for page_key, label in pages:
            btn_type = "primary" if st.session_state.page == page_key else "secondary"
            if st.button(label, key=f"side_{page_key}", use_container_width=True, type=btn_type):
                st.session_state.page = page_key
                st.rerun()

        st.divider()
        st.markdown("**Pengaturan Deteksi**")
        confidence = st.slider(
            "Confidence Threshold",
            min_value=0.05,
            max_value=0.95,
            value=0.25,
            step=0.05,
        )
        ref_date = st.date_input("Tanggal Hari Ini", value=datetime.now().date())

    return confidence, ref_date


def render_beranda() -> None:
    """Render full-width Landing Page view."""
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-pill">AI PRODUCT SAFETY CHECKER</div>
            <h1 class="hero-title">Periksa Tanggal Kedaluwarsa Produk dengan Lebih Mudah</h1>
            <p class="hero-desc">
                Sistem deteksi otomatis berbasis Computer Vision dan OCR untuk membantu memastikan
                kelayakan konsumsi produk secara cepat melalui gambar, video, maupun kamera real-time.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c_cta, _ = st.columns([1.2, 3.8])
    if c_cta.button("🚀 Mulai Periksa Produk", type="primary", use_container_width=True):
        st.session_state.page = "Scanner"
        st.rerun()

    st.markdown("### Cara Kerja")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """
            <div class="ec-card">
                <div class="ec-card-title">1. Masukkan Media</div>
                <div class="ec-card-desc">
                    Unggah foto kemasan, video produk, atau arahkan langsung ke kamera webcam secara real-time.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="ec-card">
                <div class="ec-card-title">2. Deteksi &amp; Baca Tanggal</div>
                <div class="ec-card-desc">
                    Model YOLO melokalisasi area tanggal kedaluwarsa, lalu OCR mengekstrak angka dan bulannya.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="ec-card">
                <div class="ec-card-title">3. Validasi Otomatis</div>
                <div class="ec-card-desc">
                    Sistem membandingkan tanggal dengan hari ini dan menampilkan status <b>Aman</b>, <b>Hampir Kedaluwarsa</b>, atau <b>Kedaluwarsa</b>.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:1.1rem'></div>", unsafe_allow_html=True)
    st.markdown("### Fitur Unggulan")
    f1, f2, f3 = st.columns(3)
    with f1:
        st.markdown(
            """
            <div class="ec-card">
                <div class="ec-card-title">⚡ Real-time Webcam</div>
                <div class="ec-card-desc">Deteksi langsung dari kamera secara lokal tanpa bergantung pada API eksternal.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with f2:
        st.markdown(
            """
            <div class="ec-card">
                <div class="ec-card-title">🔎 Multi-Format Tanggal</div>
                <div class="ec-card-desc">Mendukung format DD/MM/YYYY, DD MMM YY, YYYY-MM-DD, hingga kode ringkas seperti EXP:0631.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with f3:
        st.markdown(
            """
            <div class="ec-card">
                <div class="ec-card-title">🧠 Filter Tanggal Pintar</div>
                <div class="ec-card-desc">Otomatis mengabaikan nomor batch dan memilih tanggal paling akhir jika ada MFG &amp; EXP.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_scanner(detector: ExpiryDetector, confidence: float, ref_date: datetime.date) -> None:
    """Render full-width Scanner Interface with Image, Video, and Live Camera tabs."""
    st.markdown("## Scanner Produk")

    tab_img, tab_vid, tab_cam = st.tabs(["🖼️ Unggah Gambar", "🎬 Unggah Video", "📷 Live Camera"])

    # --- TAB 1: IMAGE ---
    with tab_img:
        uploaded_img = st.file_uploader(
            "Seret & lepas atau pilih gambar produk (JPG, JPEG, PNG, WEBP, HEIC, HEIF)",
            type=["jpg", "jpeg", "png", "webp", "heic", "heif"],
            key=f"uploader_img_{st.session_state.img_uploader_key}",
        )
        if uploaded_img is not None:
            pil_img = Image.open(uploaded_img).convert("RGB")
            img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

            with st.spinner("Mendeteksi lokasi tanggal & membaca OCR..."):
                annotated_bgr, results = detector.detect(
                    img_bgr,
                    confidence=confidence,
                    run_ocr=True,
                    reference_date=ref_date,
                )
            add_history("Gambar", results)

            annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
            col_left, col_right = st.columns([1.4, 1])
            with col_left:
                st.image(annotated_rgb, caption="Hasil Deteksi", use_container_width=True)
            with col_right:
                render_result_info(results, reset_key="img_uploader_key")

    # --- TAB 2: VIDEO ---
    with tab_vid:
        uploaded_vid = st.file_uploader(
            "Pilih video produk (MP4, MOV, WebM)",
            type=["mp4", "mov", "webm"],
            key=f"uploader_vid_{st.session_state.vid_uploader_key}",
        )
        sample_sec = st.slider(
            "Interval sampling OCR (detik)",
            min_value=0.25,
            max_value=2.0,
            value=0.5,
            step=0.25,
        )
        if uploaded_vid is not None and st.button("Mulai Deteksi Video", type="primary"):
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_vid.name).suffix) as tmp_in:
                tmp_in.write(uploaded_vid.read())
                in_path = tmp_in.name

            out_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
            cap = cv2.VideoCapture(in_path)
            fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
            frame_step = max(1, int(round(fps * sample_sec)))

            out_container = av.open(out_path, mode="w")
            out_stream = out_container.add_stream("h264", rate=int(round(fps)))
            out_stream.width = width
            out_stream.height = height
            out_stream.pix_fmt = "yuv420p"

            progress = st.progress(0, text="Memproses frame video...")
            frame_idx = 0
            latest_results: list[DetectionResult] = []
            best_timestamp: float | None = None
            unique_detections: dict[str, dict] = {}

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                run_ocr_now = (frame_idx % frame_step == 0)
                annotated, results = detector.detect(
                    frame,
                    confidence=confidence,
                    run_ocr=run_ocr_now,
                    reference_date=ref_date,
                )
                if results and run_ocr_now:
                    curr_sec = frame_idx / fps
                    latest_results = results
                    best_timestamp = curr_sec
                    primary = pick_primary_expiry(results)
                    if primary and primary.expiry.parsed_date:
                        key = primary.expiry.parsed_date.strftime("%d-%m-%Y")
                        if key not in unique_detections:
                            unique_detections[key] = {
                                "Timestamp": f"{curr_sec:.1f} dtk",
                                "Tanggal": key,
                                "Teks OCR": primary.expiry.raw_text,
                                "Confidence": f"{primary.confidence:.1%}",
                                "Status": primary.expiry.status,
                            }

                rgb_frame = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                av_frame = av.VideoFrame.from_ndarray(rgb_frame, format="rgb24")
                for packet in out_stream.encode(av_frame):
                    out_container.mux(packet)

                frame_idx += 1
                if frame_idx % 5 == 0 or frame_idx == total_frames:
                    progress.progress(min(frame_idx / total_frames, 1.0))

            for packet in out_stream.encode():
                out_container.mux(packet)
            out_container.close()
            cap.release()
            progress.empty()

            add_history("Video", latest_results)

            with open(out_path, "rb") as f:
                video_bytes = f.read()

            v_left, v_right = st.columns([1.4, 1])
            with v_left:
                st.video(video_bytes)
                st.download_button(
                    "⬇️ Download Video Hasil",
                    data=video_bytes,
                    file_name="hasil_deteksi_kedaluwarsa.mp4",
                    mime="video/mp4",
                )
            with v_right:
                render_result_info(
                    latest_results,
                    timestamp_sec=best_timestamp,
                    reset_key="vid_uploader_key",
                )
                if unique_detections:
                    st.markdown("**Ringkasan Tanggal Unik Terdeteksi**")
                    st.dataframe(list(unique_detections.values()), use_container_width=True, hide_index=True)

    # --- TAB 3: LIVE CAMERA ---
    with tab_cam:
        st.write("Klik **START** di bawah untuk mengaktifkan deteksi real-time melalui webcam atau kamera HP.")
        cam_c1, cam_c2 = st.columns(2)
        ocr_interval = cam_c1.slider(
            "Interval OCR pada Kamera (setiap N frame)",
            min_value=1,
            max_value=20,
            value=8,
            help="Menjalankan OCR setiap beberapa frame menjaga FPS tetap lancar.",
        )
        cam_facing = cam_c2.radio(
            "Pilih Kamera (untuk HP)",
            options=["Kamera Belakang (HP)", "Kamera Depan / Webcam Laptop"],
            horizontal=True,
        )
        video_constraints: dict[str, object] = (
            {"facingMode": {"ideal": "environment"}}
            if cam_facing == "Kamera Belakang (HP)"
            else {"facingMode": "user"}
        )

        class ExpiryVideoProcessor(VideoProcessorBase):
            def __init__(self) -> None:
                self.frame_count = 0
                self.last_results: list[DetectionResult] = []

            def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
                img_bgr = frame.to_ndarray(format="bgr24")
                self.frame_count += 1
                do_ocr = (self.frame_count % ocr_interval == 0)

                annotated, results = detector.detect(
                    img_bgr,
                    confidence=confidence,
                    run_ocr=do_ocr,
                    reference_date=ref_date,
                )
                if do_ocr and results:
                    self.last_results = results
                elif not do_ocr and self.last_results:
                    primary = pick_primary_expiry(self.last_results)
                    if primary and primary.expiry.parsed_date:
                        txt = (
                            f"Terakhir terbaca: {primary.expiry.status} "
                            f"({primary.expiry.parsed_date.strftime('%d-%m-%Y')})"
                        )
                        cv2.putText(
                            annotated,
                            txt,
                            (12, 30),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (255, 255, 255),
                            2,
                            cv2.LINE_AA,
                        )

                return av.VideoFrame.from_ndarray(annotated, format="bgr24")

        webrtc_streamer(
            key=f"expiry-webcam-{cam_facing}",
            mode=WebRtcMode.SENDRECV,
            video_processor_factory=ExpiryVideoProcessor,
            rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
            media_stream_constraints={"video": video_constraints, "audio": False},
            async_processing=True,
        )

        st.caption(
            "Tips: Jika dijalankan di laptop dan browser memblokir kamera WebRTC, jalankan "
            "`python detect_local.py --source webcam` di terminal untuk membuka jendela webcam OpenCV langsung."
        )

    if st.session_state.history:
        st.divider()
        st.markdown("### Riwayat Deteksi Singkat")
        st.dataframe(st.session_state.history[:5], use_container_width=True, hide_index=True)


def render_riwayat() -> None:
    """Render full-width scan history table."""
    st.markdown("## Riwayat Deteksi")
    if not st.session_state.history:
        st.info("Belum ada riwayat deteksi. Silakan lakukan pemindaian di menu **Scanner** terlebih dahulu.")
        return

    if st.button("🗑️ Bersihkan Riwayat"):
        st.session_state.history = []
        st.rerun()

    st.dataframe(st.session_state.history, use_container_width=True, hide_index=True)


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    init_state()
    confidence, ref_date = render_sidebar()

    if not Path(DEFAULT_WEIGHTS_PATH).exists():
        st.error(f"File model `{DEFAULT_WEIGHTS_PATH}` tidak ditemukan di folder project.")
        st.stop()

    try:
        detector = load_detector(weights_path=DEFAULT_WEIGHTS_PATH)
    except Exception as exc:
        st.error(f"Gagal memuat model `{DEFAULT_WEIGHTS_PATH}`: {exc}")
        st.stop()

    page = st.session_state.page
    if page == "Beranda":
        render_beranda()
    elif page == "Scanner":
        render_scanner(detector, confidence, ref_date)
    else:
        render_riwayat()


if __name__ == "__main__":
    main()
