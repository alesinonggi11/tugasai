"""Mesin aturan Forward Chaining + Certainty Factor untuk pengendalian aerator.

Komponen AI klasik ini menerima (a) pembacaan sensor dan (b) keluaran model hibrida
(skor fusi QDA+MLP per kelas), lalu menurunkan rekomendasi tindakan. Skor model menjadi
fakta berbobot CF, sehingga hasil rekomendasi berubah jika keluaran model berubah.

Mekanisme:
- Forward chaining berlapis (tingkat 1 -> 2 -> 3). Di tiap tingkat, aturan dipicu berulang
  sampai tidak ada fakta baru. Operator TIDAK hanya dipakai pada fakta dari tingkat lebih rendah.
- CF premis: DAN = min, ATAU = max, TIDAK = 1 bila CF fakta <= ambang_aktif, selain itu 0.
- CF kesimpulan = CF premis x CF aturan. Aturan baru dipicu bila CF premis > ambang_aktif.
- Beberapa aturan yang menyimpulkan fakta sama digabung: CF = CF1 + CF2 x (1 - CF1).
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
FILE_ATURAN = BASE / "aturan_aerator.json"
KELAS = ["Excellent", "Good", "Poor"]
TINDAKAN = {
    "AERATOR_PENUH": "Nyalakan aerator penuh",
    "AERATOR_SEDANG": "Nyalakan aerator tingkat sedang",
    "AERATOR_NORMAL": "Aerator sesuai jadwal normal",
    "GANTI_AIR": "Ganti sebagian air kolam",
    "HENTIKAN_PAKAN": "Kurangi atau hentikan pakan sementara",
    "KOREKSI_PH": "Periksa dan koreksi pH",
    "VERIFIKASI_MANUAL": "Verifikasi manual: kalibrasi sensor dan ukur ulang",
}
PRIORITAS_AERATOR = ["AERATOR_PENUH", "AERATOR_SEDANG", "AERATOR_NORMAL"]
_OPS = {"<": np.less, ">": np.greater, "<=": np.less_equal, ">=": np.greater_equal}
NAMA_FITUR_PENDEK = {"DO(mg/L)": "DO", "pH`": "pH", "Ammonia (mg L-1 )": "Amonia",
                     "Nitrite (mg L-1 )": "Nitrit", "H2S (mg L-1 )": "H2S", "BOD (mg/L)": "BOD"}


def muat_aturan(path=FILE_ATURAN) -> dict:
    basis = json.loads(Path(path).read_text(encoding="utf-8"))
    validasi_basis(basis)
    return basis


def simpan_aturan(basis: dict, path=FILE_ATURAN) -> None:
    validasi_basis(basis)
    Path(path).write_text(json.dumps(basis, ensure_ascii=False, indent=1), encoding="utf-8")


def validasi_basis(basis: dict) -> None:
    """Pastikan basis aturan konsisten; lempar ValueError bila tidak."""
    ids = [r["id"] for r in basis["aturan"]]
    if len(ids) != len(set(ids)):
        raise ValueError("ID aturan tidak unik.")
    for r in basis["aturan"]:
        if not 0 < float(r["cf"]) <= 1:
            raise ValueError(f"CF aturan {r['id']} harus di antara 0 (tidak termasuk) dan 1.")
        if r["tingkat"] not in (1, 2, 3):
            raise ValueError(f"Tingkat aturan {r['id']} harus 1, 2, atau 3.")
        _periksa_premis(r["jika"], basis["ambang"], r["id"])


def _periksa_premis(p, ambang, rid):
    if "dan" in p or "atau" in p:
        for s in p.get("dan", []) + p.get("atau", []):
            _periksa_premis(s, ambang, rid)
    elif "tidak" in p:
        _periksa_premis(p["tidak"], ambang, rid)
    elif "sensor" in p:
        if p["op"] not in _OPS:
            raise ValueError(f"Operator tidak dikenal pada {rid}: {p['op']}")
        if isinstance(p["ambang"], str) and p["ambang"] not in ambang:
            raise ValueError(f"Ambang '{p['ambang']}' pada {rid} tidak ada.")
    elif "model_ragu" in p:
        if p["model_ragu"] not in ambang:
            raise ValueError(f"Ambang '{p['model_ragu']}' pada {rid} tidak ada.")
    elif "model" in p:
        if not set(p["model"]) <= set(KELAS):
            raise ValueError(f"Kelas model tidak dikenal pada {rid}.")
    elif "fakta" not in p:
        raise ValueError(f"Premis tidak dikenal pada {rid}: {p}")


def deskripsikan(p, ambang) -> str:
    """Ubah premis terstruktur menjadi kalimat JIKA yang terbaca manusia."""
    if "dan" in p:
        return "(" + " DAN ".join(deskripsikan(s, ambang) for s in p["dan"]) + ")"
    if "atau" in p:
        return "(" + " ATAU ".join(deskripsikan(s, ambang) for s in p["atau"]) + ")"
    if "tidak" in p:
        return "TIDAK " + deskripsikan(p["tidak"], ambang)
    if "sensor" in p:
        nilai = ambang[p["ambang"]] if isinstance(p["ambang"], str) else p["ambang"]
        nama = NAMA_FITUR_PENDEK.get(p["sensor"], p["sensor"])
        return f"{nama} {p['op']} {nilai:g}"
    if "model_ragu" in p:
        return f"skor tertinggi model < {ambang[p['model_ragu']]:g}"
    if "model" in p:
        return "model = " + "/".join(p["model"])
    return p["fakta"]


def _nilai_ambang(p, ambang):
    return ambang[p["ambang"]] if isinstance(p["ambang"], str) else float(p["ambang"])


def _cf_premis(p, fakta, sensor, skor, basis) -> float:
    aktif, ambang = basis["ambang_aktif"], basis["ambang"]
    if "dan" in p:
        return min(_cf_premis(s, fakta, sensor, skor, basis) for s in p["dan"])
    if "atau" in p:
        return max(_cf_premis(s, fakta, sensor, skor, basis) for s in p["atau"])
    if "tidak" in p:
        return 1.0 if _cf_premis(p["tidak"], fakta, sensor, skor, basis) <= aktif else 0.0
    if "sensor" in p:
        return 1.0 if bool(_OPS[p["op"]](sensor[p["sensor"]], _nilai_ambang(p, ambang))) else 0.0
    if "model_ragu" in p:
        return 1.0 if float(np.max(skor)) < ambang[p["model_ragu"]] else 0.0
    if "model" in p:
        return float(sum(skor[KELAS.index(k)] for k in p["model"]))
    return float(fakta.get(p["fakta"], 0.0))


def gabung_cf(a: float, b: float) -> float:
    """Penggabungan CF positif dari dua bukti: CF1 + CF2 (1 - CF1)."""
    return a + b * (1.0 - a)


def jalankan(sensor: dict, skor_model, basis: dict | None = None) -> dict:
    """Jalankan forward chaining.

    sensor      : dict nama fitur -> nilai (minimal DO, Temp, pH, Ammonia, Nitrite, H2S, BOD)
    skor_model  : array 3 skor fusi [Excellent, Good, Poor] dari model hibrida
    """
    basis = basis or muat_aturan()
    skor = np.asarray(skor_model, dtype=float)
    skor = skor / skor.sum() if skor.sum() > 0 else np.full(3, 1 / 3)
    fakta: dict[str, float] = {}
    jejak = []
    for tingkat in (1, 2, 3):
        sudah = set()
        berubah = True
        while berubah:  # fixpoint di dalam tingkat
            berubah = False
            for r in (x for x in basis["aturan"] if x["tingkat"] == tingkat and x["id"] not in sudah):
                cf_p = _cf_premis(r["jika"], fakta, sensor, skor, basis)
                if cf_p > basis["ambang_aktif"]:
                    cf_k = cf_p * float(r["cf"])
                    sebelum = fakta.get(r["maka"], 0.0)
                    fakta[r["maka"]] = gabung_cf(sebelum, cf_k)
                    jejak.append({"Aturan": r["id"], "Tingkat": tingkat,
                                  "JIKA": deskripsikan(r["jika"], basis["ambang"]),
                                  "MAKA": r["maka"], "CF premis": round(cf_p, 4),
                                  "CF aturan": r["cf"], "CF kesimpulan": round(cf_k, 4),
                                  "CF fakta setelah digabung": round(fakta[r["maka"]], 4),
                                  "Keterangan": r["keterangan"]})
                    sudah.add(r["id"])
                    berubah = True
    aksi = {k: v for k, v in fakta.items() if k in TINDAKAN}
    aerator = next((a for a in PRIORITAS_AERATOR if aksi.get(a, 0) > basis["ambang_aktif"]), None)
    lain = sorted(((k, v) for k, v in aksi.items() if k not in PRIORITAS_AERATOR), key=lambda kv: -kv[1])
    return {"fakta": fakta, "jejak": jejak, "aksi": aksi, "aerator": aerator,
            "aksi_lain": lain, "cf_aerator": aksi.get(aerator, 0.0) if aerator else 0.0}


def ubah_ambang(basis: dict, **perubahan) -> dict:
    """Salinan basis dengan ambang diubah (dipakai editor di aplikasi)."""
    baru = copy.deepcopy(basis)
    for k, v in perubahan.items():
        if k not in baru["ambang"]:
            raise KeyError(k)
        baru["ambang"][k] = float(v)
    return baru
