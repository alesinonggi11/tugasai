"""Tes mesin aturan Forward Chaining-CF dan keterkaitannya dengan keluaran model."""
import sys
from pathlib import Path
import numpy as np
import pytest

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
import mesin_aturan as ma

POOR = [0.05, 0.05, 0.90]
GOOD = [0.05, 0.90, 0.05]
EXC = [0.90, 0.05, 0.05]


def sensor(temp=27.0, do=6.0, ph=7.2, nh3=0.01, no2=0.05, h2s=0.005, bod=2.0):
    return {"Temp": temp, "DO(mg/L)": do, "pH`": ph, "Ammonia (mg L-1 )": nh3,
            "Nitrite (mg L-1 )": no2, "H2S (mg L-1 )": h2s, "BOD (mg/L)": bod}


@pytest.fixture(scope="module")
def basis():
    return ma.muat_aturan()


def test_basis_valid_dan_minimal_8_aturan(basis):
    ma.validasi_basis(basis)
    assert len(basis["aturan"]) >= 8
    assert {r["tingkat"] for r in basis["aturan"]} == {1, 2, 3}


def test_gabung_cf_manual():
    assert ma.gabung_cf(0.6, 0.5) == pytest.approx(0.8)
    assert ma.gabung_cf(0.0, 0.7) == pytest.approx(0.7)


def test_do_kritis_selalu_aerator_penuh_meski_model_baik(basis):
    out = ma.jalankan(sensor(do=2.0), EXC, basis)
    assert out["aerator"] == "AERATOR_PENUH"
    assert out["fakta"]["do_kritis"] == pytest.approx(0.95)


def test_kondisi_baik_aerator_normal(basis):
    out = ma.jalankan(sensor(), GOOD, basis)
    assert out["aerator"] == "AERATOR_NORMAL"
    assert not out["aksi_lain"]


def test_keluaran_model_mengubah_rekomendasi(basis):
    """DO rendah: model Poor -> penuh (B3); model Good -> sedang (C3). Bukti model dan aturan bekerja bersama."""
    s = sensor(do=3.5)
    assert ma.jalankan(s, POOR, basis)["aerator"] == "AERATOR_PENUH"
    assert ma.jalankan(s, GOOD, basis)["aerator"] == "AERATOR_SEDANG"


def test_suhu_tinggi_dan_do_rendah_risiko_hipoksia(basis):
    out = ma.jalankan(sensor(temp=33, do=3.5), GOOD, basis)
    assert out["fakta"]["risiko_hipoksia"] > 0.7
    assert out["aerator"] == "AERATOR_PENUH"


def test_model_poor_tanpa_penyebab_sensor_minta_verifikasi(basis):
    out = ma.jalankan(sensor(), POOR, basis)
    assert "model_sensor_berbeda" in out["fakta"]
    assert "VERIFIKASI_MANUAL" in out["aksi"]


def test_model_ragu_minta_verifikasi(basis):
    out = ma.jalankan(sensor(), [0.40, 0.35, 0.25], basis)
    assert "model_tidak_yakin" in out["fakta"]
    assert "VERIFIKASI_MANUAL" in out["aksi"]


def test_racun_nitrogen_ganti_air_dan_hentikan_pakan(basis):
    out = ma.jalankan(sensor(nh3=0.2, h2s=0.05), GOOD, basis)
    assert {"GANTI_AIR", "HENTIKAN_PAKAN"} <= set(out["aksi"])


def test_ph_tidak_ideal_koreksi_ph(basis):
    assert "KOREKSI_PH" in ma.jalankan(sensor(ph=9.2), GOOD, basis)["aksi"]


def test_ambang_dapat_diubah_dan_berpengaruh(basis):
    s = sensor(do=3.5)
    assert ma.jalankan(s, GOOD, basis)["aerator"] == "AERATOR_SEDANG"
    ketat = ma.ubah_ambang(basis, do_kritis=4.0)
    assert ma.jalankan(s, GOOD, ketat)["aerator"] == "AERATOR_PENUH"


def test_jejak_berisi_aturan_dan_cf(basis):
    out = ma.jalankan(sensor(do=2.0), POOR, basis)
    ids = [j["Aturan"] for j in out["jejak"]]
    assert "A1" in ids and "C1" in ids
    assert ids.index("A1") < ids.index("C1")  # forward chaining: fakta sebelum tindakan


def test_basis_tidak_valid_ditolak(basis):
    import copy
    rusak = copy.deepcopy(basis)
    rusak["aturan"][0]["cf"] = 1.5
    with pytest.raises(ValueError):
        ma.validasi_basis(rusak)
