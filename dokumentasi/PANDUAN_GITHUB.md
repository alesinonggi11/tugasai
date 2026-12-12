# Panduan Membuat Repositori GitHub

Panduan ini membantu Anda membuat repositori dengan **riwayat commit milik Anda sendiri**. Jalankan perintah di komputer Anda agar nama, email, dan waktu commit adalah milik Anda. **Jangan mengubah tanggal commit (backdate).** Riwayat yang jujur lebih aman: analisis dikerjakan 10-11 Desember 2026, dan penyusunan repositori dilakukan saat Anda menjalankan perintah di bawah.

## 0. Persiapan (sekali saja)

1. Pasang Git: https://git-scm.com/downloads (Windows: pilih "Git Bash" atau gunakan PowerShell).
2. Buat akun GitHub jika belum punya.
3. Atur identitas Git:

```bash
git config --global user.name "Nama Lengkap Anda"
git config --global user.email "email-akun-github-anda@contoh.com"
```

## 1. Buat repositori kosong di GitHub

1. GitHub -> **New repository**.
2. Nama: `klasifikasi-kualitas-air-wqd`.
3. **Jangan** centang "Add a README", ".gitignore", atau "license" (sudah ada di folder Anda).
4. Pilih **Private** dulu. Ubah ke Public setelah memastikan lisensi dataset mengizinkan redistribusi dan dosen setuju.

## 2. Siapkan folder lokal

Ekstrak zip proyek, lalu isi dulu bagian bertanda `[ISI]` pada `README.md` dan `AI_USAGE_STATEMENT.md` (nama, NIM, dosen, sumber dataset). Letakkan juga `master_prompt.md` dan bukti percakapan di `dokumentasi/prompt/`. Lalu:

```bash
cd klasifikasi-kualitas-air-wqd
git init -b main
```

## 3. Buat commit bertahap

Satu commit untuk satu kelompok perubahan yang bermakna. Jalankan berurutan:

```bash
git add .gitignore requirements.txt
git commit -m "chore: inisialisasi proyek (gitignore dan daftar dependensi)"

git add README.md
git commit -m "docs: tambah README dan pernyataan cakupan dataset"

git add WQD.xlsx
git commit -m "data: tambah dataset sekunder WQD (sheet Final_Data)"

git add penelitian_hibrida.ipynb
git commit -m "feat: tambah notebook penelitian sistem hibrida QDA + MLP + FC-CF"

git add kualitas_air.py
git commit -m "feat: tambah modul Weighted Decision Fusion dan prediksi hibrida"

git add tests/
git commit -m "test: tambah pengujian unit (aturan, CF, split, reproduksi metrik)"

git add app.py .streamlit/
git commit -m "feat: tambah antarmuka Streamlit satu sistem prediksi hibrida"

git add hasil/
git commit -m "results: tambah tabel, grafik, dan model hasil eksperimen"

git add dokumentasi/
git commit -m "docs: tambah ringkasan hasil, keterbatasan, panduan, dan bukti penggunaan AI"

git add AI_USAGE_STATEMENT.md
git commit -m "docs: tambah pernyataan penggunaan AI"
```

Periksa riwayat:

```bash
git log --oneline
git status
```

`git status` harus menyatakan "nothing to commit, working tree clean".

## 4. Unggah ke GitHub

```bash
git remote add origin https://github.com/<username-anda>/klasifikasi-kualitas-air-wqd.git
git push -u origin main
```

Jika diminta login: gunakan **Personal Access Token** (GitHub -> Settings -> Developer settings -> Personal access tokens) sebagai kata sandi, atau pasang GitHub CLI (`gh auth login`) atau GitHub Desktop.

## 5. Commit selanjutnya (kebiasaan baik)

Setiap perubahan berikutnya, commit secara terpisah dengan pesan yang jelas, misalnya:

```bash
git add README.md AI_USAGE_STATEMENT.md
git commit -m "docs: lengkapi identitas penulis dan sumber dataset"
git push
```

Format pesan yang disarankan: `jenis: ringkasan` dengan jenis `feat`, `fix`, `docs`, `test`, `data`, `results`, `chore`.

Opsional setelah semuanya final: `git tag v1.0 && git push origin v1.0`.

## 6. Menayangkan antarmuka (opsional)

1. Buka https://share.streamlit.io dan login dengan GitHub.
2. **New app** -> pilih repositori `klasifikasi-kualitas-air-wqd`, branch `main`, file utama `app.py`.
3. Deploy. Tautan aplikasi dapat dicantumkan di README.

Jika model di `hasil/model/hybrid_wqd_model.pkl` tidak cocok dengan versi scikit-learn di server, aplikasi otomatis melatih ulang komponen final dari `WQD.xlsx` dengan parameter terpilih yang didokumentasikan di notebook.

## 7. Daftar periksa sebelum dikumpulkan

- [ ] Semua `[ISI]` pada `README.md` dan `AI_USAGE_STATEMENT.md` sudah diisi.
- [ ] Kotak verifikasi pada `AI_USAGE_STATEMENT.md` hanya dicentang jika benar.
- [ ] `dokumentasi/prompt/` berisi master prompt dan bukti percakapan.
- [ ] Sumber dan lisensi dataset dicantumkan; status repositori (private/public) sudah disepakati dengan dosen.
- [ ] `pytest -q` lulus di komputer Anda, dan `streamlit run app.py` terbuka tanpa error.
- [ ] `penelitian.ipynb` sudah dijalankan ulang di lingkungan Anda (Kernel -> Restart & Run All) agar keluarannya milik Anda.
- [ ] Anda dapat menjelaskan setiap bagian kode dan hasil di depan dosen.
