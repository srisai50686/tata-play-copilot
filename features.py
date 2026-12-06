import pandas as pd

SNAP_DATE = pd.Timestamp("2026-03-31")

NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
]

CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_features(subscribers_df: pd.DataFrame, recharges_df: pd.DataFrame) -> pd.DataFrame:
    """Join recharge behavioral aggregates as of 2026-03-31 onto subscriber rows."""
    df = subscribers_df.copy()
    rech = recharges_df.copy()
    rech["recharge_date"] = pd.to_datetime(rech["recharge_date"])
    rech = rech[rech["recharge_date"] <= SNAP_DATE]

    succ = rech[rech["status"] == "success"]
    fail = rech[rech["status"] == "failed"]

    succ_agg = succ.groupby("subscriber_id").agg(
        n_success_6m=("recharge_id", "count"),
        last_success_date=("recharge_date", "max"),
    )
    fail_agg = fail.groupby("subscriber_id").agg(
        n_failed_6m=("recharge_id", "count"),
    )

    df = df.merge(succ_agg, on="subscriber_id", how="left")
    df = df.merge(fail_agg, on="subscriber_id", how="left")

    df["n_success_6m"] = df["n_success_6m"].fillna(0).astype(int)
    df["n_failed_6m"] = df["n_failed_6m"].fillna(0).astype(int)
    df["recency_days"] = (SNAP_DATE - df["last_success_date"]).dt.days
    df = df.drop(columns=["last_success_date"])
    return df
