"""Task 1 regression checks."""

# AI-assisted (ChatGPT): temporary inputs and loader checks.
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

import prep


@pytest.fixture
def raw():
    return prep.load_raw("data/customers.csv").head(2).copy()


def test_load_raw(tmp_path):
    path = tmp_path / "input.csv"
    path.write_text("id,fee,speed,label\n001, Rs 699 ,,NA\n")
    assert prep.load_raw(path).iloc[0].tolist() == ["001", " Rs 699 ", "", "NA"]


# AI-assisted (ChatGPT): R1–R3 and input preservation.
def test_strip_and_preserve_input(raw):
    raw = raw.apply(lambda col: "  " + col + "  ")
    before = raw.copy()
    clean = prep.clean_customers(raw)
    pd.testing.assert_frame_equal(raw, before)
    assert clean.columns.equals(raw.columns)
    for col in clean.select_dtypes(include="object"):
        assert clean[col].equals(clean[col].str.strip())


def test_title_case(raw):
    clean = prep.clean_customers(raw.assign(plan=" PLUS ", area_type="rURal"))
    assert clean.plan.tolist() == ["Plus", "Plus"]
    assert clean.area_type.tolist() == ["Rural", "Rural"]


def test_fee(raw):
    clean = prep.clean_customers(raw.assign(monthly_fee=[" Rs 1,099 ", "499"]))
    assert clean.monthly_fee.tolist() == [1099, 499]
    assert pd.api.types.is_integer_dtype(clean.monthly_fee)


# AI-assisted (ChatGPT): R4–R6 and order-sensitive duplicates.
def test_labels(raw):
    clean = prep.clean_customers(raw.assign(churned=[" YeS ", "nO"]))
    assert clean.churned.tolist() == [1, 0]
    assert pd.api.types.is_integer_dtype(clean.churned)


@pytest.mark.parametrize("unknown", ["", "unknown"])
def test_filter_before_dedup(raw, unknown):
    rows = raw.assign(customer_id=[" A ", "A"], churned=[unknown, "yes"])
    clean = prep.clean_customers(rows)
    assert clean.churned.tolist() == [1]
    assert clean.index.tolist() == [0]


def test_first_duplicate_before_tenure(raw):
    rows = raw.assign(customer_id=[" A ", "A"], churned=["no", "yes"])
    assert prep.clean_customers(rows).churned.tolist() == [0]
    assert prep.clean_customers(rows.assign(tenure_months=["0", "3"])).empty


@pytest.mark.parametrize("invalid", ["", "  ", "0", "-3", "1.5", "bad", None])
def test_tenure(raw, invalid):
    clean = prep.clean_customers(raw.assign(tenure_months=[invalid, "1.0"]))
    assert clean.tenure_months.tolist() == [1]
    assert pd.api.types.is_integer_dtype(clean.tenure_months)


# AI-assisted (ChatGPT): R7–R8 and grouped rates.
@pytest.mark.parametrize("missing", ["", "broken"])
def test_speed(raw, missing):
    clean = prep.clean_customers(raw.assign(avg_speed_mbps=[missing, "5.5"]))
    assert pd.isna(clean.avg_speed_mbps[0])
    assert clean.avg_speed_mbps[1] == 5.5


def test_counts(raw):
    clean = prep.clean_customers(raw)
    for col in ["outages_last_3m", "support_calls_last_3m", "late_payments_last_6m"]:
        assert pd.api.types.is_integer_dtype(clean[col])
        assert clean[col].tolist() == raw[col].astype(int).tolist()


def test_group_rates():
    df = pd.DataFrame({"key": list("BAAA"), "churned": [1, 1, 0, 0]})
    assert list(prep.churn_rate_by(df, "key").items()) == [("A", 33.3), ("B", 100.0)]


# AI-assisted (ChatGPT): official assessment reference values.
def test_official_customers():
    clean = prep.clean_customers(prep.load_raw("data/customers.csv"))
    assert clean.shape == (600, 13)
    assert clean.customer_id.iloc[[0, -1]].tolist() == ["MFN1001", "MFN1609"]
    assert clean.churned.sum() == 158
    assert clean.groupby("plan").monthly_fee.mean().round(1).to_dict() == {
        "Basic": 487.5, "Plus": 688.8, "Pro": 991.2
    }
    assert prep.churn_rate_by(clean, "payment_mode").to_dict() == {
        "AutoPay": 15.9, "Cash": 37.9, "UPI": 23.8
    }
    assert prep.churn_rate_by(clean, "area_type").to_dict() == {"Rural": 27.8, "Urban": 25.2}
    calls = prep.churn_rate_by(clean, "support_calls_last_3m")
    assert calls.index.tolist() == list(range(7))
    assert calls.tolist() == [17.5, 20.5, 32.4, 33.9, 58.6, 71.4, 66.7]


# AI-assisted (ChatGPT): CLI default and custom paths, output and file checks.
def test_cli(tmp_path):
    source = Path("data/customers.csv").read_bytes()
    (tmp_path / "data").mkdir()
    path = tmp_path / "data/customers.csv"
    path.write_bytes(source)
    run = subprocess.run([sys.executable, str(Path(prep.__file__).resolve())],
                         cwd=tmp_path, capture_output=True, text=True, check=True)
    assert run.stdout == ("Raw rows: 621\nClean rows: 600\nChurn rate: 26.3%\n"
                          "Missing avg_speed_mbps: 31\n")
    assert path.read_bytes() == source
    out = tmp_path / "out"
    pd.testing.assert_frame_equal(pd.read_csv(out / "customers_clean.csv"),
                                  prep.clean_customers(prep.load_raw(path)))
    for name in ["eda.png", "churn_by_plan.png"]:
        assert (out / name).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


# AI-assisted (ChatGPT): verify dynamic output on a small fixture.
def test_optional_path(raw, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    raw.assign(churned=["yes", "no"], avg_speed_mbps=["", "4"]).to_csv("small.csv", index=False)
    assert prep.main(["small.csv"]) == 0
    assert capsys.readouterr().out == ("Raw rows: 2\nClean rows: 2\nChurn rate: 50.0%\n"
                                       "Missing avg_speed_mbps: 1\n")
