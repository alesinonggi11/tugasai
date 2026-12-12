"""Evaluasi komponen machine learning sesuai panduan UAS (komponen 2) dan analisis etika (komponen 4).

Menghasilkan, di hasil/tabel/:
  ml_cv_per_lipatan.csv        metrik tiap lipatan validasi silang 5-fold (QDA, MLP, Hibrida)
  ml_cv_ringkasan.csv          rerata dan simpangan baku validasi silang
  ml_uji_perbandingan.csv      metrik pada data uji 860 baris untuk QDA, MLP, Hibrida
  ml_uji_per_kelas.csv         presisi, recall, F1 per kelas untuk tiap model
  confusion_matrix_{qda,mlp}.csv  (confusion_matrix_hibrida.csv dibuat train_hybrid.py)
  analisis_kontribusi_fccf.csv bobot FC-CF dipaksa positif: dampaknya pada OOF
  analisis_ambang_keyakinan.csv trade-off cakupan vs akurasi bila model boleh "ragu"
  risiko_salah_prediksi.csv    jenis kesalahan pada data uji, terutama Poor diprediksi baik
Jalankan: python evaluasi_ml.py
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, precision_recall_fscore_support)
from sklearn.model_selection import StratifiedKFold

import kualitas_air as ka

BASE = Path(__file__).resolve().parent
OUT = BASE / "hasil" / "tabel"
BOBOT = (0.35, 0.65, 0.0)
TEMP = 0.05
LABEL = [0, 1, 2]


def metrik(y_true, y_pred) -> dict:
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=LABEL, average="macro", zero_division=0)
    return {"Accuracy": accuracy_score(y_true, y_pred), "Macro Precision": p, "Macro Recall": r, "Macro F1": f}


def latih_komponen(X, y):
    """Latih QDA, MLP, dan tabel CF pada (X, y) seperti model final."""
    return ka.latih_model_hibrida(X, y, weights=BOBOT, temperature=TEMP)


def skor_semua(model, X):
    """Probabilitas QDA, MLP, CF-softmax, dan skor fusi untuk X."""
    h = ka.prediksi_hibrida(model, X)
    return h["P_QDA"], h["P_MLP"], h["skor_CF_mentah"], h["skor_fusi"]


def fusi_dengan_bobot(pq, pm, cf, bobot):
    return ka.fusi(pq, pm, cf, bobot, TEMP)


def main():
    warnings.filterwarnings("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    X, y = ka.muat_data(BASE / ka.FILE_DATASET)
    sp = ka.bagi_data(X, y)
    Xd, yd, Xt, yt = sp["X_dev"], sp["y_dev"], sp["X_test"], sp["y_test"]

    # 1) Validasi silang 5-fold berstrata pada data pengembangan (3.440 baris)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=ka.RANDOM_STATE)
    baris = []
    oof_q = np.zeros((len(Xd), 3)); oof_m = np.zeros((len(Xd), 3)); oof_cf = np.full((len(Xd), 3), np.nan)
    ydv = yd.to_numpy()
    for k, (tr, va) in enumerate(skf.split(Xd, yd), start=1):
        mdl = latih_komponen(Xd.iloc[tr], yd.iloc[tr])
        pq, pm, cf, sf = skor_semua(mdl, Xd.iloc[va])
        oof_q[va], oof_m[va], oof_cf[va] = pq, pm, cf
        for nama, pred in [("QDA", pq.argmax(1)), ("MLP", pm.argmax(1)), ("Hibrida", sf.argmax(1))]:
            baris.append({"Model": nama, "Lipatan": k, **metrik(ydv[va], pred)})
    per_lipatan = pd.DataFrame(baris)
    per_lipatan.to_csv(OUT / "ml_cv_per_lipatan.csv", index=False)
    kolom = ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1"]
    g = per_lipatan.groupby("Model", sort=False)[kolom]
    ring = pd.concat([g.mean().add_suffix(" (rerata)"), g.std(ddof=1).add_suffix(" (SD)")], axis=1).reset_index()
    ring.to_csv(OUT / "ml_cv_ringkasan.csv", index=False)

    # 2) Data uji: model dilatih pada seluruh data pengembangan (sama dengan model final)
    final = latih_komponen(Xd, yd)
    pq, pm, cf, sf = skor_semua(final, Xt)
    ytn = yt.to_numpy()
    prediksi = {"QDA": pq.argmax(1), "MLP": pm.argmax(1), "Hibrida": sf.argmax(1)}
    uji = pd.DataFrame([{"Model": n, **metrik(ytn, p)} for n, p in prediksi.items()])
    uji.to_csv(OUT / "ml_uji_perbandingan.csv", index=False)
    kelas_baris = []
    for n, p in prediksi.items():
        pr, rc, f1, sup = precision_recall_fscore_support(ytn, p, labels=LABEL, zero_division=0)
        for i, nk in enumerate(ka.URUTAN_KELAS):
            kelas_baris.append({"Model": n, "Kelas": nk, "Presisi": pr[i], "Recall": rc[i], "F1": f1[i], "Support": int(sup[i])})
        if n != "Hibrida":
            pd.DataFrame(confusion_matrix(ytn, p, labels=LABEL),
                         index=[f"Aktual {k}" for k in ka.URUTAN_KELAS],
                         columns=[f"Prediksi {k}" for k in ka.URUTAN_KELAS]).to_csv(OUT / f"confusion_matrix_{n.lower()}.csv")
    pd.DataFrame(kelas_baris).to_csv(OUT / "ml_uji_per_kelas.csv", index=False)

    # 3) Apakah FC-CF dapat berkontribusi? Bobot FC-CF dipaksa positif (analisis OOF pada data pengembangan)
    baris = []
    for wf in [0.0, 0.05, 0.10, 0.20, 0.30]:
        wq, wm = (1 - wf) * BOBOT[0], (1 - wf) * BOBOT[1]
        s = fusi_dengan_bobot(oof_q, oof_m, oof_cf, (wq, wm, wf))
        baris.append({"w_QDA": round(wq, 4), "w_MLP": round(wm, 4), "w_FC_CF": wf, **metrik(ydv, s.argmax(1))})
    pd.DataFrame(baris).to_csv(OUT / "analisis_kontribusi_fccf.csv", index=False)

    # 4) Ambang keyakinan: pilih dari OOF (data pengembangan), laporkan pada data uji
    s_oof = fusi_dengan_bobot(oof_q, oof_m, oof_cf, BOBOT)
    baris = []
    for th in [0.50, 0.60, 0.70, 0.80, 0.90, 0.95]:
        row = {"Ambang skor": th}
        for nama, S, yy in [("OOF", s_oof, ydv), ("Uji", sf, ytn)]:
            yakin = S.max(1) >= th
            row[f"Cakupan {nama}"] = yakin.mean()
            row[f"Akurasi yakin {nama}"] = accuracy_score(yy[yakin], S.argmax(1)[yakin]) if yakin.any() else np.nan
            row[f"Jumlah ragu {nama}"] = int((~yakin).sum())
        baris.append(row)
    pd.DataFrame(baris).to_csv(OUT / "analisis_ambang_keyakinan.csv", index=False)

    # 5) Risiko salah prediksi pada data uji (model hibrida)
    cm = confusion_matrix(ytn, prediksi["Hibrida"], labels=LABEL)
    risiko = []
    for i, nk in enumerate(ka.URUTAN_KELAS):
        total = cm[i].sum()
        for j, np_ in enumerate(ka.URUTAN_KELAS):
            if i != j and cm[i, j] > 0:
                risiko.append({"Aktual": nk, "Diprediksi": np_, "Jumlah": int(cm[i, j]),
                               "Persen dari kelas aktual": cm[i, j] / total,
                               "Arah risiko": "BERBAHAYA (air buruk dinilai lebih baik)" if i == 2 and j < 2
                               else "Alarm palsu (air lebih baik dinilai buruk)" if j == 2 else "Kesalahan antar kelas baik"})
    pd.DataFrame(risiko).to_csv(OUT / "risiko_salah_prediksi.csv", index=False)

    pd.set_option("display.width", 200)
    print("== CV 5-fold (rerata/SD)\n", ring.round(4).to_string(index=False))
    print("\n== Data uji\n", uji.round(4).to_string(index=False))
    print("\n== Kontribusi FC-CF (OOF)\n", pd.read_csv(OUT / "analisis_kontribusi_fccf.csv").round(4).to_string(index=False))
    print("\n== Ambang keyakinan\n", pd.read_csv(OUT / "analisis_ambang_keyakinan.csv").round(4).to_string(index=False))
    print("\n== Risiko\n", pd.read_csv(OUT / "risiko_salah_prediksi.csv").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
