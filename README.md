# Klasifikasi Jenis Biji Kopi (Classic Machine Learning)

Project ini adalah sistem pengolahan citra dan klasifikasi jenis biji kopi sangrai (**Arabika**, **Liberika**, dan **Robusta**) berbasis Machine Learning klasik tanpa Deep Learning. Sistem menganalisis karakteristik visual biji kopi dari sisi warna, tekstur permukaan, dan bentuk kontur untuk mengenali jenis biji kopi secara langsung melalui tangkapan kamera maupun upload gambar.

## Cara Kerja Singkat

1. Gambar dari kamera atau upload di-resize ke ukuran kerja `512x512` piksel.
2. Biji kopi dipisahkan dari background menggunakan Otsu thresholding dan operasi morfologi.
3. Dari area biji tersebut, sistem mengekstrak **23 fitur citra klasik**:
   - **12 fitur warna**: mean dan standard deviation dari channel HSV serta CIE Lab.
   - **6 fitur tekstur (GLCM)**: contrast, dissimilarity, homogeneity, energy, correlation, dan ASM pada crop area biji `128x128`.
   - **5 fitur bentuk**: aspect ratio, circularity, solidity, eccentricity, dan extent.
4. Vektor fitur diproses oleh model Machine Learning klasik (`scikit-learn`) untuk memprediksi jenis kopi beserta probabilitas tiap kelasnya.

## Dataset dan Hasil Evaluasi

Dataset di folder `archive/` berisi **1.913 gambar** biji kopi (`640x640` JPEG):

- **Arabika**: 633 gambar
- **Liberika**: 639 gambar
- **Robusta**: 641 gambar

Data dibagi menjadi **70% training (1.339 gambar)**, **15% validation (287 gambar)**, dan **15% testing (287 gambar)** dengan **5-fold cross-validation**. Pemilihan model terbaik ditentukan dari validation set, sedangkan test set hanya dipakai untuk evaluasi akhir. Segmentasi contour berhasil mendeteksi biji pada seluruh **1.913 gambar (100,0%)**.

### Perbandingan Model

| Model | Test Accuracy | Test F1-Macro | Test AUC-ROC | Val Accuracy | Overfitting Gap | Status |
| --- | --- | --- | --- | --- | --- | --- |
| SVM (`C=50.0, gamma=scale`) | 90,24% | 90,24% | 96,60% | 93,03% | 0,0449 | Model Aktif |
| Random Forest (`n_estimators=200, max_depth=14`) | 87,46% | 87,43% | 97,18% | 88,50% | 0,1158 | Pembanding |
| KNN (`n_neighbors=5, weights=distance`) | 83,97% | 83,98% | 94,96% | 82,58% | 0,1748 | Pembanding |

### Skor Per Kelas (Model Aktif: SVM pada 287 Data Test)

| Kelas | Test Samples | Precision | Recall | F1-Score |
| --- | --- | --- | --- | --- |
| Arabika | 95 | 95,35% | 86,32% | 90,61% |
| Liberika | 96 | 87,76% | 89,58% | 88,66% |
| Robusta | 96 | 88,35% | 94,79% | 91,46% |

## Library dan Tech Stack

Project ini berjalan di **Python 3.12** (dikelola lewat `uv`) dan frontend vanilla tanpa framework JS.

**Runtime libraries (`pyproject.toml`):**
- `fastapi` (`>=0.115.0`) - Web framework untuk REST API dan static files.
- `uvicorn[standard]` (`>=0.32.0`) - ASGI server untuk menjalankan backend secara lokal.
- `python-multipart` (`>=0.0.12`) - Menangani upload file gambar (`multipart/form-data`, batas 10 MB).
- `opencv-python-headless` (`>=4.10.0.84`) - Resize gambar, konversi ruang warna (HSV, CIE Lab, Grayscale), thresholding, dan contour extraction.
- `scikit-image` (`>=0.24.0`) - Ekstraksi fitur tekstur GLCM (`graycomatrix` dan `graycoprops`).
- `scikit-learn` (`>=1.5.2`) - `StandardScaler`, `GridSearchCV`, dan model SVM, Random Forest, serta KNN.
- `numpy` (`>=1.26.4,<2.3.0`) - Pengolahan array numerik dan vektor fitur.
- `joblib` (`>=1.4.2`) - Menyimpan dan memuat file model terlatih (`.joblib`).

**Dev dan testing libraries:**
- `pytest` (`>=8.3.3`) - Test runner untuk 20 automated test.
- `httpx` (`>=0.27.2`) - HTTP client untuk pengujian endpoint FastAPI.

**Frontend:**
- HTML5, CSS3, dan Vanilla JavaScript menggunakan WebRTC `navigator.mediaDevices.getUserMedia` untuk kamera live (tanpa library eksternal).

## Struktur Folder

- `ml/features.py` - Preprocessing gambar, segmentasi objek biji, dan ekstraksi 23 fitur.
- `ml/train.py` - Script training dan komparasi SVM, Random Forest, dan KNN.
- `app/main.py` - Server FastAPI (`/`, `/api/health`, `/api/predict`).
- `app/static/` - UI web kamera, upload gambar, dan panel hasil prediksi.
- `archive/` - Dataset gambar per kelas (`arabika`, `liberika`, `robusta`).
- `artifacts/` - Output model terlatih (`coffee_model.joblib`) dan metrik (`metrics.json`).
- `tests/` - Automated test untuk fitur, training, API, dan frontend.

## Cara Menjalankan Project

Pastikan `uv` sudah terpasang di mesin Anda, lalu masuk ke folder project:

```bash
cd /Users/femasakbarfathurohim/Coolyeah/PCVK
```

### 1. Install Dependencies

```bash
uv sync --dev
```

### 2. Training Model (Opsional)

Model siap pakai sudah ada di `artifacts/coffee_model.joblib`. Jika dataset di `archive/` berubah dan ingin melatih ulang:

```bash
uv run python -m ml.train --data-dir archive --output-dir artifacts
```

### 3. Jalankan Aplikasi

```bash
uv run uvicorn app.main:app --reload
```

Buka browser dan akses:

```text
http://127.0.0.1:8000
```

Tips kamera: letakkan 1 biji kopi di tengah guide box di atas kertas putih atau background polos terang agar contour biji terbaca jelas. Jika tidak ada kamera atau izin ditolak, gunakan tombol **Upload Gambar**.

### 4. Jalankan Test

```bash
uv run pytest -v
```
