"""Card-fraud classification with a time-ordered split."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.metrics import precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


def time_split(df, train=0.6, valid=0.2):
    """Train on the past, choose the threshold on the middle, test on the future."""
    df = df.drop_duplicates().sort_values("Time", kind="stable")
    a, b = int(len(df) * train), int(len(df) * (train + valid))
    return df.iloc[:a], df.iloc[a:b], df.iloc[b:]


def xy(df):
    # Time only counts seconds since the first row, so it would not generalise.
    return df.drop(columns=["Class", "Time"]), df["Class"]


def best_f1_threshold(y, p):
    precision, recall, thresholds = precision_recall_curve(y, p)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return thresholds[np.argmax(f1[:-1])]


def models(seed=42, n_jobs=4):
    return {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "xgboost": XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.1,
                                 subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                                 random_state=seed, n_jobs=n_jobs),
    }


def evaluate(model, train, valid, test):
    model.fit(*xy(train))
    xv, yv = xy(valid)
    xt, yt = xy(test)
    threshold = best_f1_threshold(yv, model.predict_proba(xv)[:, 1])
    p = model.predict_proba(xt)[:, 1]
    pred = p >= threshold
    return {"pr_auc": average_precision_score(yt, p), "threshold": threshold,
            "precision": precision_score(yt, pred), "recall": recall_score(yt, pred),
            "test_frauds": int(yt.sum()), "test_rows": len(yt)}
