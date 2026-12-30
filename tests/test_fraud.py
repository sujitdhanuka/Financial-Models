import numpy as np
import pandas as pd

from finmodels.fraud import best_f1_threshold, time_split, xy


def test_split_is_ordered_and_disjoint():
    df = pd.DataFrame({"Time": np.arange(100)[::-1], "V1": np.arange(100.0), "Class": 0})
    tr, va, te = time_split(df)
    assert tr.Time.max() < va.Time.min() <= va.Time.max() < te.Time.min()
    assert len(tr) + len(va) + len(te) == 100
    assert list(xy(tr)[0]) == ["V1"]


def test_threshold_separates_classes():
    assert best_f1_threshold(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == 0.8
