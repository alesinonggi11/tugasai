"""Tes unit sistem hibrida. Jalankan: pytest -q"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
import kualitas_air as ka


@pytest.fixture(scope="module")
def dataset():
    X, y = ka.muat_data(BASE / "WQD.xlsx")
    return X, y, ka.bagi_data(X, y)


@pytest.fixture(scope="module")
def hybrid_model():
    return ka.joblib.load(BASE / "hasil/model/hybrid_wqd_model.pkl")


def sample(temp=27, ph=7.0, do=6.0):
    row = {f: 1.0 for f in ka.FITUR}
    row.update({"Temp": temp, "pH`": ph, "DO(mg/L)": do})
    return pd.DataFrame([row], columns=ka.FITUR)


def test_dataset_and_split(dataset):
    X, y, split = dataset
    assert X.shape == (4300, 14)
    assert y.value_counts().sort_index().tolist() == [1400, 1400, 1500]
    assert (len(split["X_dev"]), len(split["X_test"])) == (3440, 860)
    assert (len(split["X_train"]), len(split["X_val"])) == (2752, 688)


def test_forward_chaining_parentheses():
    a = ka.aktifkan_aturan(sample(20, 7.5, 6))
    assert a["R1"].iloc[0] and not a["R6"].iloc[0]
    b = ka.aktifkan_aturan(sample(27, 9.0, 6))
    assert b["R4"].iloc[0] and not b["R7"].iloc[0]
    c = ka.aktifkan_aturan(sample(20, 9.0, 6))
    assert c["R8"].iloc[0]


def test_no_rule_active():
    a = ka.aktifkan_aturan(sample(27, 7.0, 6))
    assert not a.any(axis=1).iloc[0]


def test_cf_manual():
    y = pd.Series([0, 0, 0, 1, 1, 2])
    active = pd.DataFrame({"R1": [True, True, False, True, False, False]})
    table, _ = ka.hitung_cf(active, y, alpha=1.0)
    assert table.loc["R1", "Excellent"] == pytest.approx(0.1)
    assert table.loc["R1", "Poor"] == pytest.approx(-0.25)


def test_weighted_fusion_matches_notebook_when_cf_weight_zero():
    pq = np.array([[0.7, 0.2, 0.1]])
    pm = np.array([[0.1, 0.8, 0.1]])
    cf = np.array([[0.2, 0.3, 0.5]])
    result = ka.fusi(pq, pm, cf, (0.35, 0.65, 0.0), 0.05)
    assert np.allclose(result, 0.35 * pq + 0.65 * pm)


def test_hybrid_model_predicts_one_final_class(hybrid_model):
    result = ka.prediksi_hibrida(hybrid_model, sample(27, 7.0, 6))
    assert len(result["prediksi"]) == 1
    assert int(result["prediksi"][0]) in [0, 1, 2]
    assert result["nama_prediksi"][0] in ka.URUTAN_KELAS
    assert result["skor_fusi"].shape == (1, 3)
    assert result["aktivasi"].shape[0] == 1


def test_hybrid_test_accuracy_reference(dataset, hybrid_model):
    split = dataset[2]
    result = ka.prediksi_hibrida(hybrid_model, split["X_test"])
    assert accuracy_score(split["y_test"], result["prediksi"]) == pytest.approx(0.95, abs=0.01)


def test_hybrid_weight_configuration(hybrid_model):
    assert tuple(hybrid_model["bobot_fusi"]) == pytest.approx((0.35, 0.65, 0.0))
    assert hybrid_model["temperature"] == pytest.approx(0.05)
