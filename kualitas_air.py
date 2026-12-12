"""Core sistem hibrida WQD mengikuti penelitian_hibrida.ipynb."""
from pathlib import Path
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
FILE_DATASET = "WQD.xlsx"
NAMA_SHEET = "Final_Data"
KOLOM_TARGET = "Water Quality"
NAMA_KELAS = {0: "Excellent", 1: "Good", 2: "Poor"}
URUTAN_KELAS = ["Excellent", "Good", "Poor"]
KELAS = [0, 1, 2]
FITUR = ["Temp", "Turbidity (cm)", "DO(mg/L)", "BOD (mg/L)", "CO2", "pH`", "Alkalinity (mg L-1 )", "Hardness (mg L-1 )", "Calcium (mg L-1 )", "Ammonia (mg L-1 )", "Nitrite (mg L-1 )", "Phosphorus (mg L-1 )", "H2S (mg L-1 )", "Plankton (No. L-1)"]
PARAM_ATURAN = {"temp_min": 25.0, "temp_max": 30.0, "ph_min": 6.5, "ph_max": 8.5, "do_min": 4.0}
DESKRIPSI_ATURAN = {
    "R1": "Temp < 25", "R2": "Temp > 30", "R3": "pH < 6.5", "R4": "pH > 8.5", "R5": "DO < 4",
    "R6": "(Temp < 25 OR Temp > 30) AND DO < 4",
    "R7": "(pH < 6.5 OR pH > 8.5) AND DO < 4",
    "R8": "(Temp < 25 OR Temp > 30) AND (pH < 6.5 OR pH > 8.5)"}
NAMA_ATURAN = list(DESKRIPSI_ATURAN)


def muat_data(path=FILE_DATASET):
    df = pd.read_excel(path, sheet_name=NAMA_SHEET)
    missing = [c for c in FITUR + [KOLOM_TARGET] if c not in df.columns]
    if missing:
        raise ValueError("Kolom dataset tidak ditemukan: " + ", ".join(missing))
    return df[FITUR].copy(), df[KOLOM_TARGET].astype(int).copy()


def bagi_data(X, y):
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=.20, random_state=RANDOM_STATE, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(X_dev, y_dev, test_size=.20, random_state=RANDOM_STATE, stratify=y_dev)
    return {"X_dev": X_dev, "X_test": X_test, "y_dev": y_dev, "y_test": y_test,
            "X_train": X_train, "X_val": X_val, "y_train": y_train, "y_val": y_val}


def aktifkan_aturan(d, param=None):
    p = param or PARAM_ATURAN
    t, ph, do = d["Temp"], d["pH`"], d["DO(mg/L)"]
    suhu_luar = (t < p["temp_min"]) | (t > p["temp_max"])
    ph_luar = (ph < p["ph_min"]) | (ph > p["ph_max"])
    do_rendah = do < p["do_min"]
    return pd.DataFrame({"R1": t < p["temp_min"], "R2": t > p["temp_max"],
        "R3": ph < p["ph_min"], "R4": ph > p["ph_max"], "R5": do_rendah,
        "R6": suhu_luar & do_rendah, "R7": ph_luar & do_rendah,
        "R8": suhu_luar & ph_luar}, index=d.index)[NAMA_ATURAN]


def ringkas_aktivasi(d, param=None):
    a = aktifkan_aturan(d, param).values
    return pd.DataFrame({"aturan_aktif": [", ".join(np.array(NAMA_ATURAN)[r]) if r.any() else "-" for r in a],
        "jumlah_aturan_aktif": a.sum(axis=1),
        "status": np.where(a.any(axis=1), "Ada aturan aktif", "Tidak ada aturan aktif")}, index=d.index)


def hitung_cf(aktif, y, alpha=1.0):
    n, ya = len(y), np.asarray(y)
    rows, detail = {}, []
    for rule in aktif.columns:
        E, n_e = aktif[rule].values, int(aktif[rule].sum())
        rows[rule] = {}
        for k in KELAS:
            n_h, n_he = int((ya == k).sum()), int((E & (ya == k)).sum())
            p_h, p_he = (n_h + alpha) / (n + 3 * alpha), (n_he + alpha) / (n_e + 3 * alpha)
            if n_e == 0:
                mb = md = 0.0
            elif p_he > p_h:
                mb, md = (p_he - p_h) / (1 - p_h), 0.0
            elif p_he < p_h:
                mb, md = 0.0, (p_h - p_he) / p_h
            else:
                mb = md = 0.0
            cf = mb - md
            name = NAMA_KELAS[k]
            rows[rule][name] = cf
            detail.append({"Aturan": rule, "Kelas": name, "N_H": n_h, "N_E": n_e, "N_HE": n_he,
                "P(H)": p_h, "P(H|E)": p_he, "MB": mb, "MD": md, "CF": cf, "CF_tersedia": n_e > 0})
    table = pd.DataFrame(rows).T[URUTAN_KELAS]
    table.index.name = "Aturan"
    return table, pd.DataFrame(detail)


def skor_cf_mentah(d, cf_table, param=None):
    A = aktifkan_aturan(d, param).values
    cf = cf_table.loc[NAMA_ATURAN].values
    scores = np.where(A[:, :, None], cf[None, :, :], -np.inf).max(axis=1)
    active = A.any(axis=1)
    return np.where(active[:, None], scores, np.nan), active


def softmax_cf(scores, temperature):
    z = scores / float(temperature)
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fusi(PQ, PM, cf_scores, weights, temperature):
    wq, wm, wf = map(float, weights)
    active = ~np.isnan(cf_scores).any(axis=1)
    S = np.zeros_like(PQ, dtype=float)
    if active.any():
        S[active] = wq * PQ[active] + wm * PM[active] + wf * softmax_cf(cf_scores[active], temperature)
    if (~active).any():
        total = wq + wm
        aq, am = (0.5, 0.5) if total < 1e-12 else (wq / total, wm / total)
        S[~active] = aq * PQ[~active] + am * PM[~active]
    return S


def buat_pipeline_qda(reg=0.0):
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()),
                     ("model", QuadraticDiscriminantAnalysis(reg_param=reg))])


def buat_pipeline_mlp(hidden=(128, 64)):
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()),
        ("model", MLPClassifier(hidden_layer_sizes=hidden, activation="relu", solver="adam",
            learning_rate_init=.001, batch_size=32, max_iter=500, early_stopping=True,
            validation_fraction=.1, n_iter_no_change=15, alpha=.0001, random_state=RANDOM_STATE))])


def latih_model_hibrida(X_dev, y_dev, weights=(.35, .65, 0.0), temperature=.05):
    qda = buat_pipeline_qda(0.0)
    try:
        qda.fit(X_dev, y_dev)
    except np.linalg.LinAlgError:
        # Fallback yang sama dengan notebook: toleransi eigenvalue lebih longgar.
        qda.set_params(model__tol=1e-10)
        qda.fit(X_dev, y_dev)
    mlp = buat_pipeline_mlp((128, 64)).fit(X_dev, y_dev)
    cf_table, cf_detail = hitung_cf(aktifkan_aturan(X_dev), y_dev, alpha=1.0)
    return {"qda_pipeline": qda, "mlp_pipeline": mlp, "cf_tabel": cf_table.loc[NAMA_ATURAN],
        "bobot_fusi": tuple(float(v) for v in weights), "temperature": float(temperature),
        "agregasi_cf": "max", "alpha_cf": 1.0, "param_aturan": PARAM_ATURAN.copy(),
        "nama_aturan": NAMA_ATURAN.copy(), "deskripsi_aturan": DESKRIPSI_ATURAN.copy(),
        "nama_fitur": FITUR.copy(), "urutan_kelas": URUTAN_KELAS.copy(), "nama_kelas": NAMA_KELAS.copy(),
        "reg_param_qda": 0.0, "arsitektur_mlp": (128, 64), "random_state": RANDOM_STATE,
        "cf_detail": cf_detail}


def prediksi_hibrida(model, data):
    d = data[FITUR].copy()
    pq = model["qda_pipeline"].predict_proba(d)
    pm = model["mlp_pipeline"].predict_proba(d)
    cf_scores, active = skor_cf_mentah(d, model["cf_tabel"], model["param_aturan"])
    pcf = np.full_like(pq, np.nan, dtype=float)
    if active.any():
        pcf[active] = softmax_cf(cf_scores[active], model["temperature"])
    fusion_scores = fusi(pq, pm, cf_scores, model["bobot_fusi"], model["temperature"])
    pred = fusion_scores.argmax(axis=1)
    return {"prediksi": pred, "nama_prediksi": [NAMA_KELAS[int(k)] for k in pred],
        "skor_fusi": fusion_scores, "P_QDA": pq, "P_MLP": pm, "P_CF": pcf,
        "skor_CF_mentah": cf_scores, "ada_aturan": active, "aktivasi": ringkas_aktivasi(d, model["param_aturan"])}


def simpan_model(model, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def muat_model(path, path_data=None):
    p = Path(path)
    if p.exists():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", InconsistentVersionWarning)
                model = joblib.load(p)
            required = {"qda_pipeline", "mlp_pipeline", "cf_tabel", "bobot_fusi", "temperature", "param_aturan"}
            if not required.issubset(model):
                raise ValueError("Berkas model bukan bundel hibrida.")
            prediksi_hibrida(model, pd.DataFrame([{f: 0.0 for f in FITUR}]))
            return model, "Model hibrida dimuat dari hasil/model/hybrid_wqd_model.pkl"
        except Exception as exc:
            print(f"Model tidak kompatibel, melatih ulang: {exc}")
    if path_data is None:
        path_data = p.parent.parent / FILE_DATASET
    X, y = muat_data(path_data)
    split = bagi_data(X, y)
    model = latih_model_hibrida(split["X_dev"], split["y_dev"])
    simpan_model(model, p)
    return model, "Model hibrida dilatih ulang dari WQD.xlsx"
