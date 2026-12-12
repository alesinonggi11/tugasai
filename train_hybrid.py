"""Melatih ulang model final menggunakan parameter terpilih di penelitian_hibrida.ipynb.

Parameter dari notebook: QDA reg_param=0; MLP=(128,64);
Weighted Fusion=(w_QDA=0.35, w_MLP=0.65, w_FC_CF=0.00), T=0.05.
Optimasi OOF dan pemilihan parameter lengkap tersedia di penelitian_hibrida.ipynb.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
import kualitas_air as ka

BASE = Path(__file__).resolve().parent
X, y = ka.muat_data(BASE / ka.FILE_DATASET)
split = ka.bagi_data(X, y)
model = ka.latih_model_hibrida(split["X_dev"], split["y_dev"], weights=(0.35, 0.65, 0.0), temperature=0.05)
ka.simpan_model(model, BASE / "hasil/model/hybrid_wqd_model.pkl")

hasil = ka.prediksi_hibrida(model, split["X_test"])
y_true = split["y_test"].to_numpy()
y_pred = hasil["prediksi"]
p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0,1,2], average="macro", zero_division=0)
metrics = {"accuracy": float(accuracy_score(y_true,y_pred)), "macro_precision": float(p),
           "macro_recall": float(r), "macro_f1": float(f), "test_size": int(len(y_true)),
           "development_size": int(len(split["y_dev"])), "bobot_fusi": list(model["bobot_fusi"]),
           "temperature": model["temperature"], "reg_param_qda": model["reg_param_qda"],
           "arsitektur_mlp": list(model["arsitektur_mlp"]),
           "kelas": model["nama_kelas"], "catatan": "Hasil test; FC-CF weight selected by notebook OOF is 0.00."}
(BASE / "hasil/tabel").mkdir(parents=True, exist_ok=True)
pd.DataFrame([{"Sistem": "Hibrida QDA + MLP + Forward Chaining-CF", "Accuracy": metrics["accuracy"],
               "Macro Precision": p, "Macro Recall": r, "Macro F1": f}]).to_csv(BASE / "hasil/tabel/evaluasi_sistem_hibrida.csv", index=False)
pd.DataFrame(confusion_matrix(y_true,y_pred,labels=[0,1,2]), index=["Aktual Excellent","Aktual Good","Aktual Poor"],
             columns=["Prediksi Excellent","Prediksi Good","Prediksi Poor"]).to_csv(BASE / "hasil/tabel/confusion_matrix_hibrida.csv")
rep = classification_report(y_true,y_pred,labels=[0,1,2],target_names=ka.URUTAN_KELAS,output_dict=True,zero_division=0)
pd.DataFrame(rep).T.to_csv(BASE / "hasil/tabel/laporan_klasifikasi_hibrida.csv")
(BASE / "hasil/tabel/konfigurasi_hibrida.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
# Simpan jejak prediksi test untuk transparansi / analisis, tanpa hasil metode individual.
out = split["X_test"].copy()
out["Label_Aktual"] = y_true
out["Prediksi_Hibrida"] = y_pred
out["Nama_Prediksi"] = [ka.NAMA_KELAS[int(k)] for k in y_pred]
out["Skor_Excellent"] = hasil["skor_fusi"][:,0]
out["Skor_Good"] = hasil["skor_fusi"][:,1]
out["Skor_Poor"] = hasil["skor_fusi"][:,2]
out["Aturan_Aktif"] = hasil["aktivasi"]["aturan_aktif"].values
out.to_csv(BASE / "hasil/tabel/prediksi_test_hibrida.csv", index=False)
print("Model hibrida tersimpan.")
print(json.dumps(metrics, indent=2))
print("Confusion matrix:\n", confusion_matrix(y_true,y_pred,labels=[0,1,2]))
