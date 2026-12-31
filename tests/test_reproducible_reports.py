import json
import zipfile
import numpy as np
import pandas as pd
import pytest

from portafolio.reporting import export_rolling_report


def _result():
    return {
        "summary": pd.DataFrame({"oos_months": [8], "total_net_return": [0.04]}, index=pd.Index(["normal"], name="model")),
        "segment_summary": pd.DataFrame({"oos_months": [4], "total_net_return": [0.02]}, index=pd.MultiIndex.from_tuples([("normal", "rolling_validation")], names=["model", "evaluation_segment"])),
        "monthly": pd.DataFrame({"date": pd.date_range("2020-01-31", periods=8, freq="ME"), "model": ["normal"]*8, "net_return": np.repeat(.005, 8)}),
        "weights": pd.DataFrame({"date": pd.date_range("2020-01-31", periods=8, freq="ME"), "model": ["normal"]*8, "asset_0": np.repeat(.5, 8), "asset_1": np.repeat(.5, 8)}),
        "weight_stability": pd.DataFrame({"mean_weight": [.5, .5]}, index=pd.MultiIndex.from_tuples([("normal", "asset_0"), ("normal", "asset_1")], names=["model", "asset"])),
        "parameter_stability": pd.DataFrame({"fitted_mean_monthly_mean": [.004]}, index=pd.Index(["normal"], name="model")),
        "methodology": pd.DataFrame([{"window_months": 36, "final_holdout_months": 4, "confidence": .95, "student_t_df": 5., "oos_start": "2020-01-31", "oos_end": "2020-08-31", "cost_convention": "explicit", "comparison": "paired", "holdout_policy": "separate"}]),
    }


def test_report_exports_complete_package_and_manifest(tmp_path):
    result = export_rolling_report(_result(), tmp_path, metadata={"symbols": ["AAA", "BBB"], "frequency": "MN1"})
    archive = result["archive"]
    with zipfile.ZipFile(archive) as zf:
        assert zf.testzip() is None
        names = set(zf.namelist())
        assert any(n.endswith("informe.html") for n in names)
        assert any(n.endswith("resultados_mensuales.csv") for n in names)
        manifest_name = next(n for n in names if n.endswith("manifiesto.json"))
        manifest = json.loads(zf.read(manifest_name))
        assert manifest["metadata"]["frequency"] == "MN1"
        assert len(manifest["interpretation_limits"]) >= 4
        hashes_name = next(n for n in names if n.endswith("hashes.json"))
        hashes = json.loads(zf.read(hashes_name))
        assert "informe.html" in hashes


def test_report_rejects_missing_tables(tmp_path):
    with pytest.raises(ValueError, match="Faltan tablas"):
        export_rolling_report({"summary": pd.DataFrame({"x": [1]})}, tmp_path)
