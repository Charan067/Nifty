"""Production-safe ML model for the AI screener.

The model is intentionally conservative about resources and data validation because
it runs inside Streamlit Cloud.  A single-process RandomForest is used instead of
nested joblib/VotingClassifier parallelism.  This avoids worker-level ValueErrors
being swallowed/redacted by Streamlit Cloud while retaining a real trained model.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import streamlit as st

from config import SETTINGS
from modules import indicators as ind  # kept for compatibility with existing imports
from modules import volatility as vol

logger = logging.getLogger("ai_model")

FEATURE_COLUMNS = [
    "rsi_14", "macd_hist", "ema20_vs_ema50_pct", "close_vs_ema200_pct",
    "bb_percent_b", "atr_pct", "rvol", "hv_pct", "momentum_5d_pct",
    "momentum_10d_pct", "momentum_20d_pct", "supertrend_dir", "adx_14",
    "di_spread", "obv_slope_20_pct", "vol_regime_ratio", "dist_from_52w_high_pct",
]


@dataclass
class TrainedModelBundle:
    model: object
    feature_columns: list
    train_rows: int
    test_rows: int
    test_accuracy: float
    test_precision: float
    test_recall: float
    test_f1: float
    test_auc: float
    naive_baseline_accuracy: float
    bullish_base_rate_pct: float
    feature_importances: dict = field(default_factory=dict)
    trained_at: pd.Timestamp = None
    symbols_used: int = 0
    error: str = None
    cv_n_folds: int = 0
    test_accuracy_std: float = float("nan")
    test_auc_std: float = float("nan")
    model_type: str = "RandomForest"


def _empty_bundle(error: str, train_rows: int = 0) -> TrainedModelBundle:
    return TrainedModelBundle(
        model=None,
        feature_columns=FEATURE_COLUMNS,
        train_rows=train_rows,
        test_rows=0,
        test_accuracy=float("nan"),
        test_precision=float("nan"),
        test_recall=float("nan"),
        test_f1=float("nan"),
        test_auc=float("nan"),
        naive_baseline_accuracy=float("nan"),
        bullish_base_rate_pct=float("nan"),
        trained_at=pd.Timestamp.now(),
        error=error,
        model_type="Unavailable",
    )


def build_feature_row(enriched_df: pd.DataFrame) -> pd.DataFrame:
    if enriched_df is None or enriched_df.empty:
        return pd.DataFrame()

    df = enriched_df.copy()
    out = pd.DataFrame(index=df.index)

    out["rsi_14"] = df.get("rsi_14")
    out["macd_hist"] = df.get("histogram")
    out["ema20_vs_ema50_pct"] = (df.get("ema_20") - df.get("ema_50")) / df.get("ema_50") * 100
    out["close_vs_ema200_pct"] = (df["close"] - df.get("ema_200")) / df.get("ema_200") * 100
    bb_range = df.get("bb_upper") - df.get("bb_lower")
    out["bb_percent_b"] = (df["close"] - df.get("bb_lower")) / bb_range.replace(0, np.nan)
    out["atr_pct"] = df.get("atr_14") / df["close"] * 100
    out["rvol"] = vol.relative_volume(df["volume"], period=20) if "volume" in df.columns else np.nan
    out["hv_pct"] = vol.historical_volatility(df["close"], period=20)
    out["momentum_5d_pct"] = df["close"].pct_change(5) * 100
    out["momentum_10d_pct"] = df["close"].pct_change(10) * 100
    out["momentum_20d_pct"] = df["close"].pct_change(20) * 100
    out["supertrend_dir"] = df.get("direction")
    out["adx_14"] = df.get("adx")
    out["di_spread"] = df.get("plus_di") - df.get("minus_di")

    if "obv" in df.columns:
        out["obv_slope_20_pct"] = df["obv"].pct_change(20).replace([np.inf, -np.inf], np.nan) * 100
    else:
        out["obv_slope_20_pct"] = np.nan

    hv_short = vol.historical_volatility(df["close"], period=10)
    hv_long = vol.historical_volatility(df["close"], period=50)
    out["vol_regime_ratio"] = hv_short / hv_long.replace(0, np.nan)
    rolling_52w_high = df["close"].rolling(252, min_periods=60).max()
    out["dist_from_52w_high_pct"] = (df["close"] - rolling_52w_high) / rolling_52w_high * 100

    # Force every feature to numeric and remove non-finite values.  This is
    # critical because sklearn's fit() rejects NaN, +inf and -inf.
    for col in FEATURE_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.replace([np.inf, -np.inf], np.nan)
    return out[FEATURE_COLUMNS]


def build_labels(close: pd.Series, horizon_days: int, threshold_pct: float) -> pd.Series:
    forward_return_pct = (close.shift(-horizon_days) / close - 1) * 100
    return (forward_return_pct > threshold_pct).astype(float).where(forward_return_pct.notna())


def _assemble_pooled_dataset(symbol_daily_frames: dict) -> pd.DataFrame:
    pooled = []
    for symbol, df in (symbol_daily_frames or {}).items():
        try:
            if df is None or df.empty or len(df) < 60 or "close" not in df.columns:
                continue
            features = build_feature_row(df)
            labels = build_labels(
                pd.to_numeric(df["close"], errors="coerce"),
                SETTINGS.ML_FORWARD_HORIZON_DAYS,
                SETTINGS.ML_BULLISH_RETURN_THRESHOLD_PCT,
            )
            combined = features.copy()
            combined["label"] = labels
            combined["_date"] = df.index
            # Exact future observation used by the label. This lets validation
            # purge training rows whose forward horizon overlaps the test set.
            idx_series = pd.Series(df.index, index=df.index)
            combined["_label_end_date"] = idx_series.shift(-SETTINGS.ML_FORWARD_HORIZON_DAYS).to_numpy()
            combined["_symbol"] = str(symbol)
            pooled.append(combined)
        except Exception as exc:
            logger.warning("Skipping %s while assembling ML data: %s", symbol, exc)

    if not pooled:
        return pd.DataFrame()

    full = pd.concat(pooled, ignore_index=True)
    for col in FEATURE_COLUMNS:
        full[col] = pd.to_numeric(full[col], errors="coerce")
    full["label"] = pd.to_numeric(full["label"], errors="coerce")
    full = full.replace([np.inf, -np.inf], np.nan)
    full = full.dropna(subset=FEATURE_COLUMNS + ["label"])
    full = full[full["label"].isin([0.0, 1.0])]
    return full


def _make_model():
    """Create a Cloud-safe classifier: no joblib subprocesses."""
    from sklearn.ensemble import RandomForestClassifier

    return RandomForestClassifier(
        n_estimators=200,
        max_depth=6,
        min_samples_leaf=20,
        class_weight="balanced",
        random_state=42,
        n_jobs=1,
    )


def _safe_arrays(dataset: pd.DataFrame):
    X = dataset[FEATURE_COLUMNS].to_numpy(dtype=np.float64, copy=True)
    y = dataset["label"].to_numpy(dtype=np.int64, copy=True)
    if not np.isfinite(X).all():
        raise ValueError("ML feature matrix still contains non-finite values after cleaning")
    if not np.isfinite(y).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("ML labels contain invalid values")
    return X, y


def train_model(symbol_daily_frames: dict) -> TrainedModelBundle:
    """Train and walk-forward validate the AI screener model safely."""
    try:
        from sklearn.model_selection import TimeSeriesSplit
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
    except ImportError:
        return _empty_bundle("scikit-learn is not installed. Run: pip install scikit-learn")

    try:
        dataset = _assemble_pooled_dataset(symbol_daily_frames)
        if len(dataset) < SETTINGS.ML_MIN_TRAINING_ROWS:
            return _empty_bundle(
                f"Not enough pooled training data ({len(dataset)} rows, need "
                f"{SETTINGS.ML_MIN_TRAINING_ROWS}+). Scan a larger universe or wait for more history.",
                len(dataset),
            )

        dataset = dataset.sort_values("_date", kind="stable").reset_index(drop=True)
        X_all, y_all = _safe_arrays(dataset)

        if np.unique(y_all).size < 2:
            return _empty_bundle("Training data contains only one class; the model needs both bullish and non-bullish rows.", len(dataset))

        n_folds = max(int(SETTINGS.ML_CV_FOLDS), 2)
        # TimeSeriesSplit requires n_splits < n_samples. Clamp it for small deployments.
        n_folds = min(n_folds, max(2, len(dataset) // 50))
        if n_folds >= len(dataset):
            n_folds = len(dataset) - 1
        if n_folds < 2:
            return _empty_bundle("Not enough rows for chronological validation.", len(dataset))

        tscv = TimeSeriesSplit(n_splits=n_folds)
        metrics = {k: [] for k in ("accuracy", "precision", "recall", "f1", "auc", "naive")}
        test_row_counts = []

        for fold_no, (train_idx, test_idx) in enumerate(tscv.split(X_all), 1):
            # Purged walk-forward validation: a training observation is allowed
            # only when its ENTIRE forward-label horizon ends before the first
            # test observation. Plain TimeSeriesSplit is otherwise leaky for
            # forward-return labels because the last training labels can use
            # prices that occur inside the test period.
            test_start_date = dataset.iloc[test_idx]["_date"].min()
            train_dates_end = dataset.iloc[train_idx]["_label_end_date"]
            train_idx = train_idx[train_dates_end.to_numpy() < np.datetime64(test_start_date)]

            X_train, X_test = X_all[train_idx], X_all[test_idx]
            y_train, y_test = y_all[train_idx], y_all[test_idx]
            if len(X_train) < 50 or np.unique(y_train).size < 2:
                logger.info("Skipping ML fold %s: insufficient purged training classes/rows", fold_no)
                continue

            try:
                fold_model = _make_model()
                fold_model.fit(X_train, y_train)
                y_pred = fold_model.predict(X_test)
                metrics["accuracy"].append(float(accuracy_score(y_test, y_pred)))
                metrics["precision"].append(float(precision_score(y_test, y_pred, zero_division=0)))
                metrics["recall"].append(float(recall_score(y_test, y_pred, zero_division=0)))
                metrics["f1"].append(float(f1_score(y_test, y_pred, zero_division=0)))
                metrics["naive"].append(float(max(np.mean(y_test), 1 - np.mean(y_test))))
                if np.unique(y_test).size > 1:
                    proba = fold_model.predict_proba(X_test)[:, 1]
                    metrics["auc"].append(float(roc_auc_score(y_test, proba)))
                test_row_counts.append(len(X_test))
            except Exception as exc:
                # A bad symbol/data slice must never crash the whole Streamlit page.
                logger.exception("ML fold %s failed; continuing with remaining folds", fold_no)
                continue

        if not metrics["accuracy"]:
            return _empty_bundle(
                "The model could not complete a valid walk-forward training fold. "
                "The screener can continue without ML predictions; try a larger universe or more history.",
                len(dataset),
            )

        # Final model is fitted once, in-process, on all clean observations.
        try:
            final_model = _make_model()
            final_model.fit(X_all, y_all)
        except Exception as exc:
            logger.exception("Final ML model training failed")
            return _empty_bundle(
                f"Final ML model training failed safely: {type(exc).__name__}. "
                "Try refreshing the data or reducing the scan universe.",
                len(dataset),
            )

        feature_importances = dict(zip(FEATURE_COLUMNS, np.round(final_model.feature_importances_, 4)))
        naive_baseline = float(max(np.mean(y_all), 1 - np.mean(y_all)))

        return TrainedModelBundle(
            model=final_model,
            feature_columns=FEATURE_COLUMNS,
            train_rows=len(dataset),
            test_rows=int(np.mean(test_row_counts)) if test_row_counts else 0,
            test_accuracy=float(np.mean(metrics["accuracy"])),
            test_accuracy_std=float(np.std(metrics["accuracy"])),
            test_precision=float(np.mean(metrics["precision"])),
            test_recall=float(np.mean(metrics["recall"])),
            test_f1=float(np.mean(metrics["f1"])),
            test_auc=float(np.mean(metrics["auc"])) if metrics["auc"] else float("nan"),
            test_auc_std=float(np.std(metrics["auc"])) if metrics["auc"] else float("nan"),
            naive_baseline_accuracy=float(np.mean(metrics["naive"])) if metrics["naive"] else naive_baseline,
            bullish_base_rate_pct=float(np.mean(y_all) * 100),
            feature_importances=feature_importances,
            trained_at=pd.Timestamp.now(),
            symbols_used=int(dataset["_symbol"].nunique()),
            cv_n_folds=len(metrics["accuracy"]),
            model_type="RandomForest (Cloud-safe single-process)",
        )
    except Exception as exc:
        # Last-resort guard: the AI tab must not take down the complete app.
        logger.exception("AI model training failed unexpectedly")
        return _empty_bundle(
            f"AI model unavailable: {type(exc).__name__}. The rest of the screener remains available.",
        )


@st.cache_resource(ttl=SETTINGS.ML_MODEL_CACHE_TTL, show_spinner=False)
def get_or_train_model(_cache_key: str, symbol_daily_frames: dict) -> TrainedModelBundle:
    return train_model(symbol_daily_frames)


def predict_bullish_probability(bundle: TrainedModelBundle, latest_enriched_row: pd.DataFrame) -> float:
    if bundle is None or bundle.model is None or latest_enriched_row is None or latest_enriched_row.empty:
        return float("nan")
    try:
        row = latest_enriched_row[bundle.feature_columns].copy()
        for col in bundle.feature_columns:
            row[col] = pd.to_numeric(row[col], errors="coerce")
        row = row.replace([np.inf, -np.inf], np.nan)
        if row.isna().any(axis=None):
            return float("nan")
        proba = bundle.model.predict_proba(row.to_numpy(dtype=np.float64))
        classes = list(bundle.model.classes_)
        if 1 not in classes and 1.0 not in classes:
            return float("nan")
        return float(proba[0, classes.index(1 if 1 in classes else 1.0)])
    except Exception as exc:
        logger.warning("ML prediction failed safely: %s", exc)
        return float("nan")


def probability_to_verdict(proba: float) -> str:
    if pd.isna(proba):
        return "N/A (insufficient data)"
    if proba >= 0.65:
        return "Strong Buy"
    if proba >= 0.55:
        return "Buy"
    if proba >= 0.45:
        return "Hold"
    if proba >= 0.35:
        return "Sell"
    return "Strong Sell"
