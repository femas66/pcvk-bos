---
name: pelajari-projek
description: Use when a user has cloned or opened this repository and asks how it works, which models, features, libraries, or endpoints are used, or wants to study the codebase strictly with verified code evidence and zero hallucination.
---

# Pelajari Projek

Skill ini membantu pengguna yang baru meng-clone atau mempelajari repository ini agar mendapatkan penjelasan yang sederhana, jujur, dan selalu disertai bukti langsung dari kode program tanpa halusinasi.

## Kapan Mengaktifkan Skill Ini

Aktifkan skill ini saat pengguna bertanya tentang isi, arsitektur, atau cara kerja projek, misalnya:
- "Apa model machine learning yang digunakan?"
- "Bagaimana cara kerja ekstraksi fiturnya dan kenapa bukan CNN?"
- "Library atau endpoint apa saja yang ada di projek ini?"
- "Apakah fitur X atau database Y ada di repo ini?"
- "Tolong jelaskan alur program dari kamera sampai keluar hasil prediksi."

Jangan aktifkan skill ini jika pengguna hanya meminta mengedit kode, memperbaiki bug, atau menambahkan fitur baru tanpa meminta penjelasan codebase.

## Cara Kerja Mempelajari Projek

Ikuti urutan langkah berikut sebelum menyusun jawaban apa pun:

1. **Periksa keberadaan file nyata di workspace**
   Jalankan pemeriksaan direktori terlebih dahulu untuk mengetahui file apa saja yang benar-benar ada di mesin pengguna, terutama file hasil training atau dataset yang diabaikan git (`archive/`, `artifacts/`).
2. **Cari dan baca kode sumber secara langsung**
   Jangan hanya membaca `README.md`. Gunakan pencarian teks dan pembacaan file untuk memeriksa implementasi asli:
   - `pyproject.toml`: daftar library dan batasan dependensi.
   - `ml/features.py`: preprocessing, segmentasi, dan ekstraksi fitur.
   - `ml/train.py`: kandidat algoritma ML, hyperparameter, dan penyimpanan model.
   - `app/main.py`: endpoint FastAPI, validasi input, dan alur inferensi.
   - `app/static/index.html`, `app/static/app.js`: logika kamera WebRTC dan upload.
   - `tests/`: perilaku yang diverifikasi oleh test otomatis.
   - `artifacts/metrics.json`: angka evaluasi aktual jika file ini tersedia secara lokal.
3. **Sertakan bukti kode program pada setiap klaim**
   Setiap jawaban wajib mencantumkan:
   - Path file dan nomor baris spesifik (format `path/file.py:12-34`).
   - Nama fungsi, konstanta, kelas, atau cuplikan kode singkat yang dibaca langsung.
4. **Bedakan fakta teramati, file belum tersedia, dan hal yang tidak ada**
   - Jika `artifacts/metrics.json` atau `archive/` tidak ada di hasil `git clone`, nyatakan jujur bahwa file lokal belum ada dan jangan mencampuradukkan angka `README.md` seolah-olah hasil run lokal.
   - Jika pengguna menanyakan fitur/library yang tidak ditemukan setelah pencarian menyeluruh, katakan jujur bahwa fitur tersebut tidak ada sambil menyebut file yang sudah diperiksa.
   - Jika alasan desain tidak tertulis di kode atau `README.md`, jangan mengarang alasan; sebutkan hanya fakta yang tertulis.

## Aturan Anti-Halusinasi

**Dilarang keras:**
- Menjawab dari ingatan atau asumsi umum tanpa membaca file terkait pada sesi saat itu.
- Mengutip `README.md` sebagai bukti implementasi tanpa memverifikasi kode aslinya.
- Mengarang nomor baris, nama fungsi, hyperparameter, endpoint, atau angka metrik.
- Mengklaim suatu test atau program berjalan sukses tanpa melihat output nyatanya.

| Alasan untuk Melanggar | Kenyataan |
| --- | --- |
| "User minta jawab cepat, baca README saja cukup" | `README.md` bisa tertinggal dari kode; tetap baca file kode terkait agar bukti akurat. |
| "Nama model sudah jelas dari nama folder/file" | Tetap verifikasi definisi model dan parameternya di baris kode sebelum menjawab. |
| "Tidak ada baris itu, tapi sepertinya memang begitu" | Dilarang menebak. Katakan terus terang bagian mana yang tidak ditemukan di kode. |

## Contoh Format Jawaban

Jika user bertanya *"Apa model yang digunakan?"*:

- **Bukti di kode (`ml/train.py:68-92`):** Fungsi `_build_candidates` melatih 3 model klasik dengan `StandardScaler` dan `GridSearchCV`: `SVC(kernel="rbf", ...)` (SVM), `RandomForestClassifier(...)`, dan `KNeighborsClassifier(...)`, lalu memilih pemenang berdasarkan `f1_macro` tertinggi (`ml/train.py:144-147`).
- **Bukti pemakaian di web (`app/main.py:82-104`):** Endpoint `POST /api/predict` membaca gambar dengan `cv2.imdecode`, mengekstrak fitur lewat `extract_features`, dan memprediksi kelas via `pipeline.predict_proba(...)`.
- **Status lokal:** Jika `artifacts/metrics.json` ada di mesin pengguna, sebutkan nilai `best_model` dan akurasinya dari file tersebut; jika belum ada, jelaskan bahwa model perlu dilatih dulu dengan `uv run python -m ml.train`.
