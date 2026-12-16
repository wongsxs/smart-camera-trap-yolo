# 🌲 AI Smart Camera Trap — Konservasi Hutan Indonesia (YOLO11n + Flask)

Prototipe sistem **AI Smart Camera Trap berbasis Computer Vision (YOLO11n)** untuk membantu pemantauan satwa dilindungi, penyortiran otomatis ribuan foto kamera jebak (*camera trap*), serta deteksi dini penyusup/kendaraan ilegal di kawasan hutan lindung Indonesia.

---

## 🎯 Masalah yang Diselesaikan
Di lapangan, kamera jebak (*camera trap*) di hutan sering menghasilkan hingga **80%+ foto kosong** akibat daun tertiup angin, sehingga tim konservasi harus menyortir ribuan foto secara manual. Sistem ini otomatis memisahkan setiap tangkapan gambar atau live stream menjadi **4 kategori aksi**:

1. **🚨 `ALERT_INTRUDER` (Merah):** Manusia / potensi penyusup masuk kawasan hutan lindung ➜ otomatis simpan barang bukti ke `evidence/alerts/` + opsional kirim peringatan ke **Bot Telegram**.
2. **⚠️ `ALERT_VEHICLE` (Kuning):** Kendaraan / truk ilegal masuk kawasan hutan ➜ otomatis simpan bukti + alert.
3. **🐾 `WILDLIFE` (Hijau):** Satwa liar terdeteksi ➜ dicatat ke log monitoring satwa.
4. **🍃 `EMPTY` (Abu-abu):** Frame kosong (daun/angin) ➜ otomatis diabaikan (*auto-skip*).

---

## 🧪 Hasil Uji Deteksi Real (YOLO11n pada Foto Taman Nasional Indonesia)

Pengujian dilakukan menggunakan `yolo11n.pt` (5,4 MB, CPU inference ~78–147 ms per frame) pada 3 foto asli alam Indonesia:

| Sampel Foto Asli | Deteksi Real YOLO11n | Status Sistem |
| :--- | :--- | :--- |
| **Banteng Jawa (TN Ujung Kulon)** | `WILDLIFE: cow (90.2%)` | 🐾 Log Monitoring Hijau |
| **Gajah Sumatera (Sungai Hutan)** | `WILDLIFE: elephant (89.6%)` • `INTRUDER: person (72.9%)` | 🚨 Alert Merah + Log Satwa |
| **Aktivitas Hutan Sumatera** | `WILDLIFE: elephant (53.6%)` • `INTRUDER: person (30.0%)` | 🚨 Alert Merah + Auto-Save Bukti |

### Preview Hasil Bounding Box
| Banteng Ujung Kulon | Gajah Sumatera + Orang | Aktivitas Hutan Sumatera |
| :---: | :---: | :---: |
| ![Banteng](docs/result_01_banteng.jpg) | ![Gajah](docs/result_02_gajah.jpg) | ![Hutan](docs/result_03_hutan_alert.jpg) |

---

## 📂 Dataset & Training Custom Model (Google Colab T4 GPU Gratis)
- **Baseline Otomatis:** Notebook `train_camera_trap_yolo11n.ipynb` menggunakan dataset publik bawaan Ultralytics **`african-wildlife.yaml`** (`1.504` gambar, 4 kelas satwa liar — otomatis terunduh tanpa API key).
- **Pengembangan Lanjutan (Satwa Endemik Indonesia):** Ganti `data.yaml` dengan dataset custom format YOLO dari **Roboflow Universe** / **Kaggle** (misal: Harimau Sumatera, Banteng Jawa, Gajah Sumatera, Orangutan, + kelas `person`/`vehicle` seperti standar **MegaDetector**).

Buka `train_camera_trap_yolo11n.ipynb` di Google Colab → aktifkan **T4 GPU** → **Run All** → simpan hasil `camera_trap_custom.pt` ke folder `models/camera_trap_custom.pt`.

---

## 🚀 Cara Menjalankan di Lokal
```bash
git clone https://github.com/wongsxs/smart-camera-trap-yolo.git
cd smart-camera-trap-yolo
pip install -r requirements.txt
python app.py
```
Buka browser di `http://127.0.0.1:5000` dan coba unggah foto dari folder `sample_images/`.
- Untuk live Webcam / CCTV RTSP: buka `http://127.0.0.1:5000/video_feed?source=0` (ganti `0` dengan URL `rtsp://...`).

## 🔔 Opsional: Aktifkan Notifikasi Bot Telegram
```powershell
$env:TELEGRAM_BOT_TOKEN="TOKEN_BOT_ANDA"
$env:TELEGRAM_CHAT_ID="CHAT_ID_ANDA"
python app.py
```

## 📄 Lisensi & Atribusi
- Engine deteksi menggunakan **Ultralytics YOLO (AGPL-3.0)** untuk tujuan edukasi dan riset konservasi.
- Foto sampel alam Indonesia di `sample_images/` bersumber dari Wikimedia Commons (CC BY-SA).
