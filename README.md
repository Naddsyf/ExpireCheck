# ExpireX — Deteksi Tanggal Kedaluwarsa Produk (YOLO + EasyOCR)

Sistem Computer Vision untuk mendeteksi area tanggal kedaluwarsa pada kemasan produk menggunakan **YOLO (`weights.pt`)**, membaca teks tanggal menggunakan **EasyOCR**, dan mengevaluasi status kedaluwarsa secara otomatis (*Aman*, *Hampir Kedaluwarsa*, atau *Kedaluwarsa*).

## Fitur Utama
- **Upload Gambar:** Deteksi lokasi tanggal, ekstraksi OCR, dan status kedaluwarsa.
- **Upload Video:** Pemrosesan frame-by-frame dengan output video beranotasi yang dapat diunduh.
- **Real-time Webcam:** Deteksi langsung melalui kamera web (Streamlit WebRTC maupun OpenCV lokal).

## Cara Menjalankan di Lokal
1. Aktifkan virtual environment:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. Jalankan aplikasi web Streamlit:
   ```powershell
   streamlit run app.py
   ```
3. Atau jalankan script OpenCV langsung (alternatif webcam super ringan):
   ```powershell
   python detect_local.py --source webcam
   ```
