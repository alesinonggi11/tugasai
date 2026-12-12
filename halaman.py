"""Halaman tambahan aplikasi Streamlit sesuai panduan UAS Kecerdasan Buatan.

Komponen 1 (analisis masalah), 2 (evaluasi ML), 3 (mesin aturan), 4 (etika & SDGs).
Dipanggil dari app.py.
"""
import copy
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap

import kualitas_air as ka
import mesin_aturan as ma

LATAR = "#0b1d2b"
PETA = LinearSegmentedColormap.from_list("aqua_night", ["#10283a", "#17617a", "#38b9b5", "#a1fff0"])


def callout(judul, isi, jenis="info"):
    st.markdown(f'<div class="aqua-notice {jenis}"><span class="notice-title">{judul}</span>{isi}</div>',
                unsafe_allow_html=True)


def gambar_cm(cm, judul):
    fig, ax = plt.subplots(figsize=(4.6, 3.8), constrained_layout=True)
    fig.patch.set_facecolor(LATAR); ax.set_facecolor(LATAR)
    ax.imshow(cm.values, cmap=PETA)
    ax.set_xticks(range(3), labels=ka.URUTAN_KELAS); ax.set_yticks(range(3), labels=ka.URUTAN_KELAS)
    ax.set_xlabel("Prediksi", color="#c4dbe8"); ax.set_ylabel("Aktual", color="#c4dbe8")
    ax.set_title(judul, color="#eafaff", weight="bold", fontsize=11)
    ax.tick_params(colors="#d9edf6", labelsize=8)
    batas = cm.values.max() * 0.55
    for (i, j), v in np.ndenumerate(cm.values):
        ax.text(j, i, str(v), ha="center", va="center", fontsize=12, fontweight="bold",
                color="#06202b" if v > batas else "#efffff")
    st.pyplot(fig, use_container_width=True); plt.close(fig)


# ───────────────────────────── Komponen 1 ─────────────────────────────
def analisis_masalah():
    st.subheader("Analisis masalah")
    st.markdown("""
**Masalah.** Pembudidaya ikan di kolam dan tambak sering baru mengetahui kualitas air memburuk setelah ikan
stres atau mati. Penyebab umum adalah oksigen terlarut (DO) yang turun, suhu dan pH di luar rentang ideal, serta
amonia atau nitrit yang menumpuk. Keputusan menyalakan aerator, mengganti air, atau mengurangi pakan biasanya
berdasarkan pengalaman, padahal pembacaan sensor sudah tersedia.

**Usulan sistem.** Sistem membaca 14 parameter kualitas air, mengklasifikasikan kondisi air
(*Excellent / Good / Poor*) dengan model hibrida QDA + MLP, lalu **mesin aturan Forward Chaining dengan
Certainty Factor** memakai hasil model dan nilai sensor untuk merekomendasikan tindakan pengendalian aerator
beserta tindakan pendukung.
""")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Pengguna sistem**")
        st.table(pd.DataFrame({
            "Pengguna": ["Pembudidaya kolam/tambak skala kecil", "Penyuluh perikanan / dinas",
                         "Mahasiswa dan peneliti"],
            "Kebutuhan": ["Tahu kapan aerator perlu menyala dan mengapa",
                          "Memantau banyak kolam dan memilih yang perlu dikunjungi",
                          "Menelusuri alasan setiap rekomendasi dan mengubah aturan"]}))
    with c2:
        st.markdown("**Kebutuhan data**")
        st.table(pd.DataFrame({
            "Data": ["14 parameter air (suhu, DO, pH, amonia, nitrit, H2S, BOD, dan lainnya)",
                     "Label kondisi air", "Ambang dan CF aturan"],
            "Sumber saat ini": ["Dataset publik WQD (4.300 baris)", "Label bawaan WQD",
                                "Rancangan awal, perlu validasi pakar"]}))
    callout("⚠ BATASAN DATA",
            "WQD adalah dataset sekunder publik dan <strong>belum terbukti berasal dari kolam di Kendari atau "
            "Sulawesi Tenggara</strong>. Konteks lokal pada halaman ini adalah rumusan masalah; hasil model "
            "mereproduksi label WQD, bukan mengukur kondisi lapangan di Kendari. Fakta lokal (jumlah pembudidaya, "
            "kejadian ikan mati, jenis komoditas) perlu diisi dari sumber resmi dan disitasi di draft paper.",
            "warning")
    st.markdown("""
**Lima komponen sistem dan tempatnya di aplikasi**

| Komponen | Isi | Halaman |
|---|---|---|
| 1. Analisis masalah | Masalah, pengguna, kebutuhan data | Analisis Masalah |
| 2. Model machine learning | QDA dan MLP dibandingkan, validasi silang 5-fold, confusion matrix, presisi, recall, F1 | Evaluasi ML |
| 3. AI klasik | Forward chaining + certainty factor (lebih dari 8 aturan) memakai keluaran model | Prediksi & Aerator, Mesin Aturan |
| 4. Etika dan keberlanjutan | Bias, privasi, risiko salah prediksi, mitigasi, SDGs | Etika & SDGs |
| 5. Aplikasi | Antarmuka Streamlit (input manual, data uji, unggah berkas) | seluruh aplikasi |
""")


# ───────────────────────────── Komponen 2 ─────────────────────────────
def evaluasi_ml(tabel, model, wq, wm, wf):
    st.subheader("Evaluasi machine learning: dua algoritma dibandingkan")
    callout("ℹ CATATAN",
            "QDA dan MLP dilatih pada 3.440 data pengembangan dan diuji pada 860 data uji yang dipisahkan "
            "sebelum pelatihan (stratified 80/20, random_state 42). Validasi silang 5-fold berstrata dilakukan "
            "pada data pengembangan. Dataset: WQD (sekunder); hasil mengukur kemampuan mereproduksi label WQD.")

    uji = _baca(tabel, "ml_uji_perbandingan.csv")
    cv = _baca(tabel, "ml_cv_ringkasan.csv")
    if uji is None or cv is None:
        st.info("Tabel evaluasi belum dibuat. Jalankan `python evaluasi_ml.py` terlebih dahulu.")
        return

    st.markdown("**1. Data uji (860 baris)**")
    st.dataframe(uji.style.format({c: "{:.4f}" for c in uji.columns if c != "Model"}), use_container_width=True, hide_index=True)
    fig, ax = plt.subplots(figsize=(8, 3), constrained_layout=True)
    fig.patch.set_facecolor(LATAR); ax.set_facecolor(LATAR)
    kolom = ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1"]
    lebar = 0.2
    for k, (nama, warna) in enumerate(zip(kolom, ["#42d6c8", "#319fc1", "#5279a8", "#9ad9f2"])):
        ax.bar(np.arange(len(uji)) + k * lebar, uji[nama], lebar, label=nama, color=warna)
    ax.set_xticks(np.arange(len(uji)) + 1.5 * lebar, labels=uji["Model"])
    ax.set_ylim(0.8, 1.0); ax.tick_params(colors="#d9edf6"); ax.grid(axis="y", color="#29485b", alpha=.6)
    for sp in ax.spines.values(): sp.set_color("#29485b")
    ax.legend(ncol=4, fontsize=8, facecolor=LATAR, labelcolor="#e5f5ff", edgecolor="#29485b", loc="upper left")
    st.pyplot(fig, use_container_width=True); plt.close(fig)

    st.markdown("**2. Validasi silang 5-fold (rerata ± simpangan baku)**")
    tampil = pd.DataFrame({"Model": cv["Model"]})
    for k in kolom:
        tampil[k] = [f"{m:.4f} ± {s:.4f}" for m, s in zip(cv[f"{k} (rerata)"], cv[f"{k} (SD)"])]
    st.dataframe(tampil, use_container_width=True, hide_index=True)

    st.markdown("**3. Confusion matrix (data uji)**")
    cols = st.columns(3)
    for col, (judul, berkas) in zip(cols, [("QDA", "confusion_matrix_qda.csv"), ("MLP", "confusion_matrix_mlp.csv"),
                                           ("Hibrida", "confusion_matrix_hibrida.csv")]):
        cm = _baca(tabel, berkas, index_col=0)
        with col:
            if cm is not None:
                gambar_cm(cm, judul)

    pk = _baca(tabel, "ml_uji_per_kelas.csv")
    if pk is not None:
        with st.expander("Presisi, recall, dan F1 per kelas"):
            st.dataframe(pk.style.format({"Presisi": "{:.4f}", "Recall": "{:.4f}", "F1": "{:.4f}"}),
                         use_container_width=True, hide_index=True)

    st.markdown("**4. Apakah Forward Chaining-CF menambah akurasi klasifikasi?**")
    kf = _baca(tabel, "analisis_kontribusi_fccf.csv")
    if kf is not None:
        st.dataframe(kf.style.format({c: "{:.4f}" for c in kf.columns}), use_container_width=True, hide_index=True)
        callout("Temuan",
                "Optimasi memilih bobot FC-CF = 0, dan memaksa bobot positif tidak meningkatkan akurasi OOF. "
                "Aturan R1–R8 hanya berbasis suhu, pH, dan DO sehingga lemah memisahkan kelas WQD. "
                "Karena itu peran komponen AI klasik di sistem ini adalah <strong>mengubah hasil model dan "
                "sensor menjadi rekomendasi tindakan aerator</strong> (halaman Mesin Aturan), bukan memperbaiki "
                "akurasi klasifikasi. Temuan ini dilaporkan apa adanya.", "warning")
    cf = model["cf_tabel"].copy()
    cf.columns = ["CF Excellent", "CF Good", "CF Poor"]
    cf.insert(0, "Kondisi aturan", [ka.DESKRIPSI_ATURAN[r] for r in cf.index])
    with st.expander("Tabel CF empiris R1–R8 (asosiasi aturan dengan label WQD)"):
        st.dataframe(cf.style.format({c: "{:.5f}" for c in cf.columns if c != "Kondisi aturan"}), use_container_width=True)
    st.caption(f"Bobot fusi model: QDA = {wq:.2f}, MLP = {wm:.2f}, FC-CF = {wf:.2f}; T = {model['temperature']:.2f}.")


def _baca(tabel, nama, **kw):
    f = tabel / nama
    return pd.read_csv(f, **kw) if f.exists() else None


# ───────────────────────────── Komponen 3 ─────────────────────────────
INPUT_SENSOR = ["Temp", "DO(mg/L)", "pH`", "Ammonia (mg L-1 )", "Nitrite (mg L-1 )", "H2S (mg L-1 )", "BOD (mg/L)"]


def tampilkan_rekomendasi(sensor, skor, basis):
    """Jalankan mesin aturan dan tampilkan rekomendasi + jejak penalaran."""
    out = ma.jalankan(sensor, skor, basis)
    st.subheader("Rekomendasi pengendalian aerator")
    if out["aerator"]:
        c1, c2 = st.columns(2)
        c1.metric("Status aerator", ma.TINDAKAN[out["aerator"]])
        c2.metric("CF rekomendasi", f"{out['cf_aerator']:.2f}")
    else:
        st.warning("Tidak ada aturan aerator yang terpenuhi. Verifikasi manual.")
    if out["aksi_lain"]:
        st.markdown("**Tindakan pendukung (urut CF)**")
        for k, v in out["aksi_lain"]:
            st.write(f"- {ma.TINDAKAN[k]} (CF {v:.2f})")
    if "VERIFIKASI_MANUAL" in out["aksi"] or "model_sensor_berbeda" in out["fakta"]:
        st.warning("Model dan aturan sensor tidak sejalan atau model ragu. Ukur ulang dan kalibrasi sensor sebelum bertindak.")
    if out["fakta"].get("do_kritis", 0) > 0 and int(np.argmax(skor)) != 2:
        st.warning("Aturan keselamatan aktif: DO kritis, meskipun model tidak memprediksi Poor. Sensor menang atas model.")
    with st.expander("Jejak penalaran Forward Chaining (urutan aturan yang dipicu)"):
        if out["jejak"]:
            st.dataframe(pd.DataFrame(out["jejak"]), use_container_width=True, hide_index=True)
        else:
            st.write("Tidak ada aturan yang terpicu.")
        st.caption("CF premis: DAN = min, ATAU = max. CF kesimpulan = CF premis × CF aturan. "
                   "Bukti ganda digabung: CF1 + CF2 × (1 − CF1).")
    return out


def _editor_aturan():
    """Editor ambang dan CF; hasilnya disimpan di session_state agar halaman Prediksi memakainya."""
    dasar = copy.deepcopy(st.session_state.get("basis_aturan") or ma.muat_aturan())
    baru = copy.deepcopy(dasar)
    with st.expander("✏️ Ubah ambang dan CF (berlaku langsung pada halaman Prediksi)", expanded=False):
        st.caption("Perubahan hanya berlaku pada sesi ini; berkas aturan_aerator.json tidak ditimpa kecuali diunduh dan diganti.")
        cols = st.columns(3)
        for i, (k, v) in enumerate(dasar["ambang"].items()):
            with cols[i % 3]:
                baru["ambang"][k] = st.number_input(k, value=float(v), step=0.01 if v < 1 else 0.1,
                                                    format="%.3f", key=f"amb_{k}")
        st.markdown("**CF aturan**")
        cols = st.columns(4)
        for i, r in enumerate(dasar["aturan"]):
            with cols[i % 4]:
                nilai = st.number_input(r["id"], min_value=0.05, max_value=1.0, value=float(r["cf"]),
                                        step=0.05, format="%.2f", key=f"cf_{r['id']}", help=r["keterangan"])
            baru["aturan"][i]["cf"] = nilai
        try:
            ma.validasi_basis(baru)
            st.session_state["basis_aturan"] = baru
        except ValueError as exc:
            st.error(f"Basis aturan tidak valid: {exc}")
        if st.button("↩️ Kembalikan ke aturan_aerator.json"):
            for k in [k for k in st.session_state if k.startswith(("amb_", "cf_"))]:
                del st.session_state[k]
            st.session_state["basis_aturan"] = ma.muat_aturan()
            st.rerun()
        st.download_button("⬇️ Unduh aturan_aerator.json hasil suntingan",
                           json.dumps(baru, ensure_ascii=False, indent=1).encode("utf-8"),
                           file_name="aturan_aerator.json", mime="application/json")
    return st.session_state.get("basis_aturan", dasar)


def mesin_aturan_page(model, medians):
    st.subheader("Mesin aturan: Forward Chaining + Certainty Factor")
    st.markdown("""
Aturan dijalankan dalam tiga tingkat. **Tingkat 1** mengubah sensor dan keluaran model menjadi fakta
(*do_rendah*, *racun_nitrogen*, *model_poor*, dan seterusnya). **Tingkat 2** menyimpulkan risiko
(*risiko_hipoksia*, *model_sensor_berbeda*). **Tingkat 3** menghasilkan tindakan. Skor fusi QDA+MLP
menjadi CF fakta `model_poor` / `model_baik`, jadi **mengganti keluaran model mengubah rekomendasi**.
Aturan keselamatan C1 (DO kritis) tetap menyalakan aerator penuh meskipun model tidak memprediksi Poor.
""")
    basis = _editor_aturan()
    st.markdown(f"**Basis aturan ({len(basis['aturan'])} aturan)**")
    tabel = pd.DataFrame([{"ID": r["id"], "Tingkat": r["tingkat"],
                           "JIKA": ma.deskripsikan(r["jika"], basis["ambang"]), "MAKA": r["maka"],
                           "CF": r["cf"], "Keterangan": r["keterangan"]} for r in basis["aturan"]])
    st.dataframe(tabel, use_container_width=True, hide_index=True)

    st.markdown("**Simulator: uji aturan dengan masukan baru**")
    st.caption("Atur nilai sensor dan keluaran model secara langsung, lalu amati aturan yang terpicu.")
    c = st.columns(4)
    sensor = {}
    for i, f in enumerate(INPUT_SENSOR):
        with c[i % 4]:
            sensor[f] = st.number_input(f, value=float(medians[f]), format="%.4f", key=f"sim_{f}")
    kelas = st.radio("Prediksi model", ka.URUTAN_KELAS, index=1, horizontal=True, key="sim_kelas")
    yakin = st.slider("Keyakinan model (skor kelas terpilih)", 0.34, 1.0, 0.90, 0.01, key="sim_yakin")
    skor = np.full(3, (1 - yakin) / 2)
    skor[ka.URUTAN_KELAS.index(kelas)] = yakin
    tampilkan_rekomendasi(sensor, skor, basis)


# ───────────────────────────── Komponen 4 ─────────────────────────────
def etika_sdgs(X, y, tabel):
    st.subheader("Etika, bias, privasi, dan keberlanjutan")

    st.markdown("### 1. Bias data")
    do_rendah = X["DO(mg/L)"] < 4
    persen_ex = float((y[do_rendah] == 0).mean() * 100)
    st.markdown(f"""
- **Asal data tidak diketahui.** WQD tidak mencantumkan lokasi, spesies, atau metode pengukuran, sehingga model
  belum tentu berlaku untuk kolam di Kendari.
- **Label tidak selaras dengan ambang budidaya.** Pada WQD, **{persen_ex:.0f}%** sampel dengan DO < 4 mg/L
  (n = {int(do_rendah.sum())}) berlabel *Excellent*. Dalam praktik budidaya, DO serendah itu biasanya dianggap
  berisiko. Model belajar mereproduksi label, jadi bias label ikut terbawa.
- **Nilai ekstrem dipertahankan.** Terdapat suhu hingga {X['Temp'].max():.0f} °C dan pH hingga {X['pH`'].max():.1f},
  yang tidak masuk akal secara fisik, dan tidak dihapus dalam penelitian ini.
- **Kelas relatif seimbang** (32,6% / 32,6% / 34,9%), sehingga bias akibat ketidakseimbangan kelas kecil.
""")

    st.markdown("### 2. Risiko salah prediksi")
    risiko = _baca(tabel, "risiko_salah_prediksi.csv")
    if risiko is not None:
        st.dataframe(risiko.style.format({"Persen dari kelas aktual": "{:.2%}"}), use_container_width=True, hide_index=True)
        bahaya = risiko[risiko["Arah risiko"].str.startswith("BERBAHAYA")]
        callout("Kesalahan paling berbahaya",
                f"Air Poor yang diprediksi lebih baik terjadi pada <strong>{int(bahaya['Jumlah'].sum())} dari 300</strong> "
                "sampel Poor pada data uji. Pada budidaya, kesalahan ini lebih merugikan daripada alarm palsu "
                "karena aerator tidak dinyalakan saat dibutuhkan.", "warning")
    amb = _baca(tabel, "analisis_ambang_keyakinan.csv")
    if amb is not None:
        with st.expander("Trade-off ambang keyakinan model (dipilih dari OOF, dilaporkan di data uji)"):
            st.dataframe(amb.style.format({c: "{:.4f}" for c in amb.columns if "Jumlah" not in c}),
                         use_container_width=True, hide_index=True)

    st.markdown("### 3. Rencana mitigasi")
    st.table(pd.DataFrame({
        "Risiko": ["Poor dinilai baik oleh model", "Model ragu", "Label WQD tidak selaras ambang budidaya",
                   "Sensor rusak atau tidak terkalibrasi", "Pengguna terlalu percaya pada sistem"],
        "Mitigasi di sistem": [
            "Aturan keselamatan C1/C2: DO kritis atau risiko hipoksia menyalakan aerator penuh tanpa menunggu model",
            "Aturan A9 dan C7: skor tertinggi di bawah ambang keyakinan memicu verifikasi manual",
            "Aturan sensor memakai ambang budidaya dan dapat disunting; ketidaksesuaian dengan model ditandai (B4)",
            "Rentang nilai tidak masuk akal diberi peringatan; tindakan verifikasi manual",
            "Sistem memberi rekomendasi beserta jejak alasan; keputusan akhir tetap pada pembudidaya"]}))

    st.markdown("### 4. Privasi dan pelindungan data")
    st.markdown("""
- Dataset WQD berisi pengukuran kualitas air dan **tidak memuat data pribadi**. Sumber dan lisensi perlu dicantumkan di laporan.
- Aplikasi **tidak menyimpan** masukan pengguna; berkas unggahan hanya diproses selama sesi.
- Jika kelak data dikumpulkan dari pembudidaya, lokasi kolam dan identitas pemilik termasuk data pribadi menurut
  UU No. 27 Tahun 2022 tentang Pelindungan Data Pribadi: perlu persetujuan, minimisasi data (cukup kode kolam),
  dan anonimisasi sebelum dibagikan.
""")

    st.markdown("### 5. Kaitan dengan SDGs")
    st.table(pd.DataFrame({
        "Tujuan SDGs": ["SDG 6: Air Bersih dan Sanitasi Layak", "SDG 2: Tanpa Kelaparan",
                        "SDG 14: Ekosistem Lautan (bila diterapkan pada tambak payau/pesisir)"],
        "Kaitan": ["Pemantauan kualitas air dan pengurangan pencemaran dari limbah budidaya (amonia, nitrit, bahan organik)",
                   "Mengurangi kematian ikan sehingga produksi pangan lebih stabil",
                   "Pengelolaan air tambak yang mengurangi pembuangan air tercemar ke perairan pesisir"]}))
    st.caption("Kaitan SDGs bersifat kontribusi potensial; dampak nyata belum diukur dan bergantung pada validasi lapangan.")
