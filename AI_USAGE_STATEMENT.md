# Pernyataan Penggunaan Kecerdasan Buatan (AI)

> Dokumen ini disusun sebagai draf oleh asisten AI dan **harus diperiksa serta disesuaikan oleh penulis** agar sesuai dengan penggunaan yang sebenarnya. Bagian bertanda `[ISI]` dan kotak centang diisi oleh penulis.

| | |
|---|---|
| Penulis | `[ISI: nama lengkap]` |
| NIM | `[ISI]` |
| Mata kuliah / Penelitian | `[ISI]` |
| Dosen pembimbing | `[ISI]` |
| Judul | Klasifikasi Kualitas Air Budidaya Perikanan Kota Kendari Menggunakan QDA dan MLP dengan Forward Chaining dan Certainty Factor |

## 1. Alat AI yang digunakan

- **Claude** (Anthropic), model **Claude Sonnet 5.5**, melalui antarmuka web/aplikasi claude.ai.
- Periode penggunaan: sekitar **10-11 Desember 2026** `[periksa dan sesuaikan tanggal]`.
- Kode dijalankan penulis di **Google Colab**; AI juga menjalankan kode di lingkungan sandbox miliknya untuk menguji kode sebelum diserahkan.

## 2. Apa yang dikerjakan AI

| Komponen | Peran AI |
|---|---|
| Notebook `penelitian_hibrida.ipynb` | AI menulis kode bertahap dan penjelasannya. Penulis menjalankan setiap tahap di Colab dan mengirim keluarannya kepada AI sebelum tahap berikutnya. |
| `kualitas_air.py`, `app.py`, `train_hybrid.py`, `tests/` | Kode aplikasi sistem hibrida disusun dan diuji dengan pytest. |
| Interpretasi hasil, ringkasan keterbatasan, kerangka bab, daftar pertanyaan dosen | AI menyusun berdasarkan keluaran yang dikirim penulis. Beberapa penjelasan bersifat **dugaan** (mis. alasan QDA salah pada kelas Poor, dugaan bahwa label WQD dibentuk dari rentang nilai fitur) dan ditandai demikian di dokumen. |
| `README.md`, `dokumentasi/PANDUAN_GITHUB.md`, dokumen ini | Draf ditulis AI. |

## 3. Apa yang ditetapkan penulis

Hal berikut ditetapkan dalam *master prompt* yang diberikan penulis kepada AI (salinan pada `dokumentasi/prompt/`):

- Judul, konteks penelitian, dan pemilihan dataset WQD (sheet `Final_Data`).
- Keputusan metodologi: pembagian data stratified 80/20 dan 80/20, `random_state = 42`; QDA, MLP, dan Forward Chaining-CF digabung melalui Weighted Decision Fusion; kandidat `reg_param` dan arsitektur MLP; parameter MLP awal; delapan aturan Forward Chaining dengan parameter Temp, pH, DO; rumus CF dengan Laplace smoothing (alpha = 1); Maximum CF; metrik evaluasi dan visualisasi.
- Larangan: tidak mengklaim data berasal dari Kendari, tidak memakai data uji di luar evaluasi akhir, tidak mengubah label, tidak menghapus outlier otomatis.
- Penulis menjalankan seluruh kode dan menyediakan seluruh keluaran yang dilaporkan.

## 4. Keputusan yang diambil AI (tidak ditentukan atau didelegasikan penulis)

1. Analisis sensitivitas pada subset `Temp <= 40 °C` sebagai tambahan (penulis menyerahkan pilihan kepada AI). Hasil utama tidak diubah.
2. Early stopping MLP diimplementasikan manual lewat `partial_fit` dengan memantau *validation loss* pada data validasi tetap, karena early stopping bawaan scikit-learn memakai pemisahan acak sendiri.
3. Model MLP final dilatih ulang pada 3.440 data selama jumlah epoch terbaik dari tahap seleksi.
4. Penanganan `tol` pada QDA (percobaan ulang dengan `tol = 1e-10` bila versi scikit-learn menolak matriks kovarians yang hampir singular).
5. Penafsiran R6 dan R7 sebagai `(kondisi OR) AND DO < 4` dengan tanda kurung; batas rentang dianggap inklusif.
6. Validasi tambahan CF: 5-fold stratified dan bootstrap 95% CI pada data uji; aturan seri pada pemilihan konfigurasi.
7. Penundaan evaluasi data uji QDA dan MLP ke Tahap 7 agar data uji dipakai satu kali.
8. Pemilihan Streamlit sebagai antarmuka dan struktur repositori.

## 5. Keaslian hasil numerik

- Semua angka hasil eksperimen berasal dari **eksekusi kode** (di Colab oleh penulis dan di sandbox oleh AI, dengan angka yang sama), bukan dikarang oleh AI.
- AI dapat keliru dalam penjelasan dan interpretasi. Penulis bertanggung jawab memverifikasi isi dokumen sebelum dikumpulkan.
- Pengujian otomatis (`pytest -q`) memeriksa logika aturan, rumus CF terhadap hitungan manual, ukuran split, dan reproduksi metrik.

## 6. Data dan privasi

- Berkas dataset `WQD.xlsx` (dataset sekunder, tidak berisi data pribadi) diunggah ke percakapan dengan AI.
- `[ISI: pastikan ketentuan lisensi dataset mengizinkan penggunaan ini dan redistribusi di repositori.]`

## 7. Verifikasi oleh penulis (centang jika benar)

- [ ] Saya telah menjalankan seluruh `penelitian_hibrida.ipynb` dan memeriksa keluarannya.
- [ ] Saya memahami dan dapat menjelaskan QDA, MLP, Forward Chaining, dan Certainty Factor beserta formula yang dipakai.
- [ ] Saya telah membaca dan memeriksa seluruh dokumen dan interpretasi yang disusun AI.
- [ ] Saya memahami keterbatasan penelitian ini dan tidak mengklaim data berasal dari Kota Kendari.
- [ ] Bukti percakapan dengan AI telah saya simpan di `dokumentasi/prompt/`.

## 8. Kalimat pengungkapan untuk laporan

> Dalam penelitian ini penulis menggunakan asisten AI Claude (Anthropic, Claude Sonnet 5.5) sebagai pendamping teknis untuk menyusun kode Python, menguji kode, menafsirkan keluaran program, dan menyusun draf dokumentasi. Keputusan metodologi ditetapkan penulis, seluruh kode dijalankan dan keluarannya diverifikasi oleh penulis, dan penulis bertanggung jawab penuh atas isi laporan ini. Rincian lengkap tersedia pada repositori (`AI_USAGE_STATEMENT.md`).


## Catatan versi aplikasi hibrida (12 Desember 2026)

Aplikasi utama telah diubah menjadi satu pipeline prediksi hibrida. Parameter bobot yang dihasilkan optimasi OOF pada notebook adalah QDA 0,35; MLP 0,65; FC-CF 0,00. Dengan demikian, FC-CF tetap dihitung dan jejak aturannya disediakan, tetapi kontribusi numeriknya terhadap keputusan akhir saat ini nol. Catatan ini wajib dipertahankan saat menjelaskan metodologi.


## Catatan pengembangan aplikasi sesuai panduan UAS (12 Desember 2026) `[periksa dan sesuaikan]`

Pada tahap ini Claude (Anthropic, Claude Sonnet 5.5) membantu menyelaraskan aplikasi dengan Panduan Proyek Final. Bagian yang dibantu AI:

| Bagian | Peran AI | Cara memeriksa hasil |
|---|---|---|
| `mesin_aturan.py`, `aturan_aerator.json` | Merancang mesin forward chaining-CF dan 22 aturan aerator. **Ambang dan nilai CF aturan adalah usulan AI, bukan hasil pustaka atau pakar.** | `tests/test_mesin_aturan.py`; penulis wajib menelaah tiap aturan dan memvalidasi ambang dengan pustaka |
| `evaluasi_ml.py` | Menghitung CV 5-fold, perbandingan QDA/MLP/hibrida, risiko salah prediksi, ambang keyakinan | Angka dihasilkan dari eksekusi kode; penulis menjalankan ulang `python evaluasi_ml.py` |
| `halaman.py`, perubahan `app.py` | Halaman Analisis Masalah, Evaluasi ML, Mesin Aturan, Etika & SDGs | Penulis menjalankan aplikasi dan mencoba setiap halaman |
| Teks halaman Etika & SDGs dan Analisis Masalah | Draf teks. Tidak ada fakta statistik lokal Sulawesi Tenggara; bagian itu harus diisi penulis dari sumber resmi | Penulis melengkapi dan menyitasi |

Model klasifikasi (QDA, MLP, fusi, bobot) **tidak diubah** pada tahap ini; metrik uji hibrida tetap 0,95.
Temuan yang perlu penulis pahami karena akan ditanyakan saat tanya jawab: (1) bobot FC-CF = 0 dan memaksanya positif tidak menambah akurasi;
(2) sekitar 63% sampel WQD (687 dari 1.089) dengan DO < 4 mg/L berlabel Excellent, sehingga label dataset tidak selaras dengan ambang budidaya.
