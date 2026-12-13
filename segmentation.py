"""
Reusable pipeline for credit card customer segmentation.
Used by the Streamlit app (app.py). The notebook walks through the same steps in detail.
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

SEED = 42
N_SEGMENTS = 4

FEATURES = [
    "monthly_purchases", "monthly_cash_advance", "balance", "credit_limit", "limit_usage",
    "payment_to_min", "purchases_freq", "oneoff_share", "cash_adv_freq", "prc_full_payment",
]
LOG_FEATURES = ["monthly_purchases", "monthly_cash_advance", "balance", "credit_limit", "payment_to_min"]

FEATURE_LABELS = {
    "monthly_purchases": "Monthly purchases ($)",
    "monthly_cash_advance": "Monthly cash advance ($)",
    "balance": "Balance ($)",
    "credit_limit": "Credit limit ($)",
    "limit_usage": "Credit limit usage",
    "payment_to_min": "Payments ÷ minimum due",
    "purchases_freq": "Purchase frequency",
    "oneoff_share": "One-off share of purchases",
    "cash_adv_freq": "Cash advance frequency",
    "prc_full_payment": "% months paid in full",
}

PERSONAS = {
    "Transactors": {
        "emoji": "💳",
        "desc": "Use the card often and pay the full balance almost every month. Low risk, but little interest revenue.",
        "action": "Rewards/cashback and premium-card upgrades to grow spend; fee-based products.",
    },
    "Revolvers": {
        "emoji": "🔄",
        "desc": "Spend regularly, carry a high balance and pay close to the minimum. The main source of interest revenue.",
        "action": "Balance-transfer / instalment-plan offers; monitor utilisation for early signs of stress.",
    },
    "Cash-Advance Users": {
        "emoji": "🏧",
        "desc": "Rarely buy with the card; use it mainly for cash advances, with high utilisation. Highest credit risk.",
        "action": "Risk monitoring and limit review; offer a personal loan as a cheaper alternative.",
    },
    "Low-Activity": {
        "emoji": "💤",
        "desc": "Small, occasional purchases and low balances. Under-engaged and at risk of becoming dormant.",
        "action": "Activation campaigns: first-purchase bonuses, category offers, digital-wallet onboarding.",
    },
}


def load_raw(path="data/CC_GENERAL.csv"):
    return pd.read_csv(path)


def clean(raw):
    df = raw.drop(columns="CUST_ID", errors="ignore").copy()
    df["CREDIT_LIMIT"] = df["CREDIT_LIMIT"].fillna(df["CREDIT_LIMIT"].median())
    # Missing minimum payment: assume it is at most what the customer paid (or the median)
    miss = df["MINIMUM_PAYMENTS"].isna()
    df.loc[miss, "MINIMUM_PAYMENTS"] = np.minimum(df.loc[miss, "PAYMENTS"], df["MINIMUM_PAYMENTS"].median())
    return df


def engineer_features(df):
    f = pd.DataFrame(index=df.index)
    f["monthly_purchases"] = df["PURCHASES"] / df["TENURE"]
    f["monthly_cash_advance"] = df["CASH_ADVANCE"] / df["TENURE"]
    f["balance"] = df["BALANCE"]
    f["credit_limit"] = df["CREDIT_LIMIT"]
    f["limit_usage"] = (df["BALANCE"] / df["CREDIT_LIMIT"]).clip(0, 1.5)
    f["payment_to_min"] = (df["PAYMENTS"] / df["MINIMUM_PAYMENTS"].replace(0, np.nan)).fillna(0).clip(0, 50)
    f["purchases_freq"] = df["PURCHASES_FREQUENCY"]
    f["oneoff_share"] = (df["ONEOFF_PURCHASES"] / df["PURCHASES"].replace(0, np.nan)).fillna(0).clip(0, 1)
    f["cash_adv_freq"] = df["CASH_ADVANCE_FREQUENCY"].clip(0, 1)
    f["prc_full_payment"] = df["PRC_FULL_PAYMENT"]
    return f[FEATURES]


def _log_cols(X):
    X = X.copy()
    X[LOG_FEATURES] = np.log1p(X[LOG_FEATURES])
    return X


def build_pipeline(k=N_SEGMENTS):
    return Pipeline([
        ("log", FunctionTransformer(_log_cols)),
        ("scale", StandardScaler()),
        ("kmeans", KMeans(n_clusters=k, n_init=20, random_state=SEED)),
    ])


def name_segments(features, labels):
    """Map cluster ids to persona names using their median profile (cluster ids are arbitrary)."""
    prof = features.assign(cluster=labels).groupby("cluster").median()
    names, left = {}, list(prof.index)
    c = prof.loc[left, "prc_full_payment"].idxmax(); names[c] = "Transactors"; left.remove(c)
    c = prof.loc[left, "cash_adv_freq"].idxmax(); names[c] = "Cash-Advance Users"; left.remove(c)
    c = prof.loc[left, "limit_usage"].idxmax(); names[c] = "Revolvers"; left.remove(c)
    names[left[0]] = "Low-Activity"
    return names
