"""Feature lists and leakage-safe pipelines.

Every transformation that learns something from data (imputation medians,
scaling, under-sampling, SMOTE) sits inside a scikit-learn / imbalanced-learn
Pipeline, so `fit` only ever sees the training period and the validation and
test periods are only `transform`-ed. Samplers in an imblearn Pipeline run
during fit only, never at predict time.
"""
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .config import SEED

# heavy-tailed, non-negative: log-transformed for the linear model
NUMERIC = [
    "amount", "orig_balance_before", "dest_balance_before",
    "amount_to_orig_balance", "amount_vs_orig_avg",
    "orig_n_prev_7d", "orig_n_prev_24h", "orig_amount_prev_24h",
    "dest_n_in_prev_7d", "dest_n_in_prev_1h", "dest_n_in_prev_24h",
    "dest_amount_in_prev_24h", "dest_n_transfer_in_prev_24h", "dest_hours_since_last_in",
    "n_same_amount_transfer_prev_1h",
]
BINARY = ["is_transfer", "is_night", "orig_balance_zero", "dest_balance_zero",
          "drains_full_balance", "is_new_payee"]
HOUR = ["hour_of_day"]
COUNTS = [c for c in NUMERIC if c.startswith(("orig_n_", "dest_n_", "n_same_", "dest_hours_"))]
FEATURES = NUMERIC + BINARY + HOUR
# The dataset's author warns against the balance columns: transactions detected as
# fraud are cancelled, so balances may carry a trace of the label. The "after"
# balances are never used; the "before" balances exist at authorisation time and are
# used, so one reference model leaves out everything built on them to show how much
# the result depends on them.
BALANCE = ["orig_balance_before", "dest_balance_before", "amount_to_orig_balance",
           "orig_balance_zero", "dest_balance_zero", "drains_full_balance"]
# recorded after settlement -> NOT available when the transaction is authorised
LEAKY = ["post_balance_error_orig", "post_balance_error_dest"]

LABELS = {
    "amount": "Amount",
    "orig_balance_before": "Sender balance before",
    "dest_balance_before": "Payee balance before",
    "amount_to_orig_balance": "Amount ÷ sender balance",
    "amount_vs_orig_avg": "Amount ÷ sender's 7-day average",
    "orig_n_prev_7d": "Payments sender made, last 7d",
    "orig_n_prev_24h": "Payments sender made, last 24h",
    "orig_amount_prev_24h": "Amount sender paid, last 24h",
    "dest_n_in_prev_7d": "Payments payee received, last 7d",
    "dest_n_in_prev_1h": "Payments payee received, last 1h",
    "dest_n_in_prev_24h": "Payments payee received, last 24h",
    "dest_amount_in_prev_24h": "Amount payee received, last 24h",
    "dest_n_transfer_in_prev_24h": "Transfers payee received, last 24h",
    "dest_hours_since_last_in": "Hours since payee last received money",
    "n_same_amount_transfer_prev_1h": "Same-amount transfers, last 1h",
    "is_transfer": "Is a TRANSFER (vs CASH_OUT)",
    "is_night": "Between 0 and 6 am",
    "orig_balance_zero": "Sender balance is zero",
    "dest_balance_zero": "Payee balance is zero",
    "drains_full_balance": "Moves the whole balance",
    "is_new_payee": "Payee received nothing in 7 days",
    "hour_of_day": "Hour of day",
    "post_balance_error_orig": "Sender balance mismatch (after settlement)",
    "post_balance_error_dest": "Payee balance mismatch (after settlement)",
}


def _signed_log1p(x):
    x = np.asarray(x, dtype=float)
    return np.sign(x) * np.log1p(np.abs(x))


def _hour_cycle(x):
    h = np.asarray(x, dtype=float) * 2 * np.pi / 24
    return np.column_stack([np.sin(h), np.cos(h)])


def linear_preprocessor():
    return ColumnTransformer([
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
            ("log", FunctionTransformer(_signed_log1p)),
            ("scale", StandardScaler()),
        ]), NUMERIC),
        ("bin", "passthrough", BINARY),
        ("hour", FunctionTransformer(_hour_cycle), HOUR),
    ])


def tree_preprocessor(cols):
    # trees need no scaling and LightGBM handles missing values natively
    return ColumnTransformer([("all", "passthrough", cols)])


class FraudSMOTE(BaseEstimator):
    """SMOTE for this table. Plain SMOTE interpolates everything on the raw scale: flags
    become 0.4, and "nearest" means nearest in amount because amounts are the largest
    numbers. Here neighbours are found on standardised columns, flags and the hour are
    taken from the neighbours instead of averaged (SMOTENC), and counts are rounded.
    Works on the original scale in and out, so the model and SHAP see real units."""

    def __init__(self, columns, sampling_strategy=0.2, random_state=SEED):
        self.columns, self.sampling_strategy, self.random_state = columns, sampling_strategy, random_state

    def fit_resample(self, X, y):
        X, cols = np.asarray(X, dtype=float), list(self.columns)
        category = [i for i, c in enumerate(cols) if c in BINARY + HOUR]
        number = [i for i, c in enumerate(cols) if i not in category]
        scaler = StandardScaler().fit(X[:, number])
        Z = X.copy()
        Z[:, number] = scaler.transform(X[:, number])
        Z, y = SMOTENC(category, sampling_strategy=self.sampling_strategy,
                       random_state=self.random_state).fit_resample(Z, y)
        new = Z[len(X):]
        new[:, number] = scaler.inverse_transform(new[:, number])
        count = [i for i, c in enumerate(cols) if c in COUNTS]
        new[:, count] = np.rint(new[:, count])
        return np.vstack([X, new]), y


LGBM_PARAMS = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=50,
                   subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                   random_state=SEED, n_jobs=-1, verbose=-1)


NO_BALANCE = "LightGBM (no balance fields)"


def build_models():
    """name -> (feature list, unfitted pipeline, description)."""
    cols = FEATURES
    no_balance = [c for c in FEATURES if c not in BALANCE]
    return {
        "LogReg (balanced)": (cols, Pipeline([
            ("prep", linear_preprocessor()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=3000)),
        ]), "Baseline: logistic regression, log-scaled features, class weights"),
        "LightGBM (no weighting)": (cols, Pipeline([
            ("prep", tree_preprocessor(cols)),
            ("clf", LGBMClassifier(**LGBM_PARAMS)),
        ]), "Gradient boosting, raw class balance"),
        "LightGBM (class weight)": (cols, Pipeline([
            ("prep", tree_preprocessor(cols)),
            ("clf", LGBMClassifier(class_weight="balanced", **LGBM_PARAMS)),
        ]), "Gradient boosting, fraud up-weighted to balance the classes"),
        "LightGBM (under-sample 1:20)": (cols, ImbPipeline([
            ("prep", tree_preprocessor(cols)),
            ("under", RandomUnderSampler(sampling_strategy=0.05, random_state=SEED)),
            ("clf", LGBMClassifier(**LGBM_PARAMS)),
        ]), "Genuine transactions under-sampled to 20 per fraud, train only"),
        "LightGBM (under-sample + SMOTE)": (cols, ImbPipeline([
            ("prep", tree_preprocessor(cols)),
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("under", RandomUnderSampler(sampling_strategy=0.05, random_state=SEED)),
            ("smote", FraudSMOTE(cols, sampling_strategy=0.2)),
            ("clf", LGBMClassifier(**LGBM_PARAMS)),
        ]), "Under-sample to 1:20, then SMOTE synthetic fraud to 1:5, train only"),
        NO_BALANCE: (no_balance, Pipeline([
            ("prep", tree_preprocessor(no_balance)),
            ("clf", LGBMClassifier(**LGBM_PARAMS)),
        ]), "Reference only: no feature built on an account balance"),
        "LightGBM + post-settlement fields (LEAKY)": (cols + LEAKY, Pipeline([
            ("prep", tree_preprocessor(cols + LEAKY)),
            ("clf", LGBMClassifier(class_weight="balanced", **LGBM_PARAMS)),
        ]), "Reference only: uses balances recorded after the transaction settled"),
    }


def xy(df: pd.DataFrame, cols):
    return df[cols], df["is_fraud"].to_numpy()
