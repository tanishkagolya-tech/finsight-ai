import pandas as pd
import pytest

from fincore import fraud

SAMPLE = "app_data/sample_transactions.csv"


@pytest.fixture(scope="module")
def sample():
    return pd.read_csv(SAMPLE)


def test_probabilities_in_range(sample):
    out = fraud.score(sample)
    assert len(out) == len(sample)
    assert out["fraud_probability"].between(0, 1).all()


def test_alert_matches_threshold(sample):
    out = fraud.score(sample)
    assert ((out["fraud_probability"] >= fraud.threshold()) == out["alert"]).all()


def test_frauds_score_higher_on_average(sample):
    out = fraud.score(sample)
    hi = out.loc[sample["actual_class"] == 1, "fraud_probability"].mean()
    lo = out.loc[sample["actual_class"] == 0, "fraud_probability"].mean()
    assert hi > lo


def test_missing_column_raises(sample):
    with pytest.raises(ValueError):
        fraud.score(sample.drop(columns=["v14"]))


def test_extra_columns_are_ignored(sample):
    a = fraud.score(sample)
    b = fraud.score(sample.assign(junk=1.0))
    assert a["fraud_probability"].equals(b["fraud_probability"])