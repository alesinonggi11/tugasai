# Sistem Hibrida Klasifikasi Kualitas Air WQD

Proyek UAS Kecerdasan Buatan (topik: pemantauan kualitas air tambak/kolam, studi kasus Kendari, Sulawesi Tenggara).

## Pemetaan ke lima komponen wajib panduan UAS

| Komponen | Realisasi | Berkas / halaman aplikasi |
|---|---|---|
| 1. Analisis masalah | Masalah, pengguna, kebutuhan data, batasan data | halaman *Analisis Masalah* |
| 2. Model ML | QDA dan MLP dibandingkan: split latih/uji, CV 5-fold, confusion matrix, presisi, recall, F1 | `evaluasi_ml.py`, halaman *Evaluasi ML* |
| 3. AI klasik | Forward chaining berlapis + certainty factor, 22 aturan, memakai skor model sebagai fakta | `mesin_aturan.py`, `aturan_aerator.json`, halaman *Prediksi & Aerator* dan *Mesin Aturan* |
| 4. Etika dan keberlanjutan | Bias, privasi, risiko salah prediksi, mitigasi, SDGs 6/2/14 | halaman *Etika & SDGs* |
| 5. Aplikasi | Streamlit: input manual, sampel uji, unggah massal, simulator aturan | `app.py`, `halaman.py` |

Alur sistem: 14 sensor → QDA + MLP → skor fusi → mesin aturan (bersama nilai sensor) → rekomendasi aerator dan tindakan pendukung beserta jejak alasan.

**Peran komponen AI klasik.** Aturan R1–R8 (FC-CF untuk klasifikasi) berbobot 0 pada fusi karena tidak menambah akurasi
(lihat `hasil/tabel/analisis_kontribusi_fccf.csv`). Karena itu komponen AI klasik yang bekerja bersama model adalah mesin aturan
aerator: skor model menjadi fakta berbobot CF, sehingga rekomendasi berubah bila keluaran model berubah
(dibuktikan di `tests/test_mesin_aturan.py::test_keluaran_model_mengubah_rekomendasi`). Aturan keselamatan membuat sensor
mengalahkan model saat DO kritis. Ambang dan CF aturan aerator adalah rancangan awal yang perlu divalidasi pakar atau pustaka.

## Mengganti aturan atau parameter saat demo

Halaman *Mesin Aturan* menyediakan editor ambang dan CF (berlaku langsung pada sesi) dan simulator untuk memasukkan nilai sensor
serta keluaran model secara manual. Untuk perubahan permanen, edit `aturan_aerator.json`.

## Perintah ringkas

```powershell
python train_hybrid.py     # latih ulang model final + metrik hibrida
python evaluasi_ml.py      # perbandingan QDA vs MLP vs hibrida, CV 5-fold, risiko, ambang keyakinan
pytest -q                  # 21 tes
streamlit run app.py
```

Aplikasi Streamlit ini menggunakan **satu sistem klasifikasi hibrida** yang mengikuti rancangan pada `penelitian_hibrida.ipynb`:

**Input 14 fitur → preprocessing → QDA + MLP + Forward Chaining-Certainty Factor → normalisasi skor CF → Weighted Decision Fusion → satu prediksi akhir (Excellent / Good / Poor).**

Dataset `WQD.xlsx` memiliki 4.300 baris, 14 fitur, dan target `Water Quality` dengan label 0, 1, 2. Pemetaan kelas pada notebook: `0 = Excellent`, `1 = Good`, `2 = Poor`.

## Menjalankan aplikasi di Windows / VS Code

1. Ekstrak ZIP ini.
2. Buka folder `klasifikasi-kualitas-air-wqd` di VS Code.
3. (Disarankan) Buat virtual environment:

   ```powershell
   py -m venv .venv
   .venv\Scripts\activate
   ```

4. Instal dependensi:

   ```powershell
   pip install -r requirements.txt
   ```

5. Jalankan aplikasi:

   ```powershell
   streamlit run app.py
   ```

Model siap pakai berada di `hasil/model/hybrid_wqd_model.pkl`. Jika model tidak ada atau tidak kompatibel, aplikasi akan melatih ulang komponen final dari `WQD.xlsx` menggunakan parameter yang telah dipilih di notebook.

## Melatih ulang model final

```powershell
python train_hybrid.py
```

Skrip ini melatih QDA, MLP, dan tabel CF final pada data pengembangan (3.440 baris) menggunakan parameter terpilih dari notebook. Optimasi out-of-fold untuk memilih parameter dan bobot lengkap terdapat di `penelitian_hibrida.ipynb`.

## Komponen metodologi

- **QDA:** `QuadraticDiscriminantAnalysis`, `reg_param = 0.00`.
- **MLP:** `MLPClassifier`, arsitektur `(128, 64)`, ReLU, Adam, early stopping.
- **Forward Chaining:** delapan aturan R1–R8 berbasis Temp, pH, dan DO.
- **Certainty Factor:** `CF = MB - MD`, Laplace smoothing `alpha = 1`, agregasi Maximum CF.
- **Weighted Decision Fusion:**

  `S(c) = w_QDA * P_QDA(c) + w_MLP * P_MLP(c) + w_FC_CF * P_CF(c)`

  Untuk sampel tanpa aturan FC aktif, bobot QDA dan MLP dinormalisasi ulang seperti di notebook.

## Catatan metodologis yang wajib diperhatikan

Optimasi OOF di notebook memilih `T = 0.05`, `w_QDA = 0.35`, `w_MLP = 0.65`, dan **`w_FC_CF = 0.00`**. Artinya komponen FC-CF tetap dijalankan, skor CF dihitung, dan jejak aturan tersedia, tetapi kontribusi numeriknya terhadap keputusan akhir adalah nol. Secara matematis, hasil fusi yang terpilih setara dengan gabungan QDA dan MLP. Ini bukan diubah diam-diam oleh aplikasi; nilai tersebut mengikuti hasil optimasi notebook. Jika tujuan penelitian mensyaratkan ketiga komponen memberi kontribusi positif, optimasi bobot harus dirancang ulang dengan kendala `w_FC_CF > 0`, lalu hasilnya dievaluasi ulang dan dilaporkan sebagai perubahan metodologi.

## Evaluasi

Aplikasi menampilkan evaluasi **satu sistem hibrida** pada 860 data uji: Accuracy, Macro Precision, Macro Recall, Macro F1, dan confusion matrix. Aplikasi tidak lagi menampilkan tiga prediksi independen QDA, MLP, dan FC-CF.

## Cakupan dan keterbatasan dataset

WQD merupakan dataset sekunder publik dan belum terbukti berasal dari pengukuran kolam budidaya Kota Kendari atau khusus ikan lele. Label Excellent/Good/Poor adalah label yang disediakan dataset, bukan ambang baku kualitas air yang sudah divalidasi untuk spesies atau lokasi tertentu. Sejumlah nilai temperatur dan pH ekstrem tetap dipertahankan sesuai notebook. Hasil pengujian mengukur kemampuan model mereproduksi label WQD, bukan validitas lapangan di Kota Kendari.

## Pengujian kode

```powershell
pytest -q
```
