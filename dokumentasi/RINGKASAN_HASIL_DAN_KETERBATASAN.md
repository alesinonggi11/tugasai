# Ringkasan Sistem Hibrida WQD

## Sistem
Aplikasi menggunakan satu alur klasifikasi hibrida QDA + MLP + Forward Chaining-Certainty Factor. Ketiga komponen dihitung dalam satu pipeline dan hasil yang ditampilkan kepada pengguna adalah satu keputusan akhir melalui Weighted Decision Fusion.

## Hasil evaluasi sistem hibrida
Hasil pengujian final disimpan pada:
- `hasil/tabel/evaluasi_sistem_hibrida.csv`
- `hasil/tabel/confusion_matrix_hibrida.csv`
- `hasil/tabel/laporan_klasifikasi_hibrida.csv`
- `hasil/tabel/konfigurasi_hibrida.json`

Angka metrik yang ada pada berkas tersebut dihasilkan dengan pembagian data dan konfigurasi yang dijelaskan di `penelitian_hibrida.ipynb`.

## Catatan bobot
Optimasi OOF di notebook memilih `w_QDA=0.35`, `w_MLP=0.65`, `w_FC_CF=0.00`, dengan temperature `0.05`. Oleh karena itu, FC-CF dihitung sebagai bagian dari pipeline dan jejak aturan tersedia, tetapi tidak menyumbang skor numerik ke prediksi akhir. Ini harus dinyatakan secara terbuka dalam laporan penelitian. Jika semua komponen diwajibkan memiliki kontribusi positif, lakukan optimasi ulang dengan kendala bobot positif dan evaluasi ulang data uji.

## Keterbatasan data
WQD adalah dataset sekunder dan tidak ada bukti pada berkas bahwa data berasal dari pengukuran budidaya perikanan Kota Kendari atau spesies ikan tertentu. Label kelas mengikuti label dataset. Sejumlah nilai temperatur dan pH ekstrem tetap dipertahankan sesuai notebook. Validasi lapangan tetap diperlukan sebelum sistem dipakai untuk keputusan budidaya.
