import os
import shutil
import sqlite3
import numpy as np
import pandas as pd

RAW_DIR = os.path.join("data", "raw")
CLEAN_DIR = os.path.join("data", "clean")
DB_PATH = os.path.join("data", "tataplay.db")
SQL_PATH = os.path.join("sql", "queries.sql")

os.makedirs(CLEAN_DIR, exist_ok=True)
os.makedirs("sql", exist_ok=True)


def audit_table(df: pd.DataFrame, name: str):
    print(f"\n=== AUDIT: {name} ===")
    print(f"Shape: {df.shape}")
    print("Data types:\n", df.dtypes)
    missing = df.replace(r"^\s*$", np.nan, regex=True).isna().sum()
    pct = (missing / len(df) * 100).round(2)
    audit_df = pd.DataFrame({"missing_count": missing, "missing_pct": pct})
    print("Missing values:\n", audit_df)


def main():
    subs_raw = pd.read_csv(os.path.join(RAW_DIR, "subscribers.csv"), keep_default_na=True)
    rech_raw = pd.read_csv(os.path.join(RAW_DIR, "recharges.csv"), keep_default_na=True)
    plans_raw = pd.read_csv(os.path.join(RAW_DIR, "plans.csv"))

    audit_table(subs_raw, "subscribers.csv")
    print(f"Exact duplicate rows: {subs_raw.duplicated().sum()}")
    print(f"Distinct subscriber_id: {subs_raw['subscriber_id'].nunique()}")
    print(f"Blank age: {subs_raw['age'].isna().sum()}")
    bad_age = subs_raw['age'].notna() & ((subs_raw['age'] < 10) | (subs_raw['age'] > 100))
    print(f"Age values outside 10-100: {bad_age.sum()}")
    print(f"Blank payment_mode: {subs_raw['payment_mode'].isna().sum()}")
    print(f"Distinct raw city spellings: {subs_raw['city'].nunique()}")
    print(f"Distinct raw auto_renew spellings: {subs_raw['auto_renew'].nunique()}")
    print(f"Blank next_cycle_recharge_inr: {subs_raw['next_cycle_recharge_inr'].isna().sum()}")

    audit_table(rech_raw, "recharges.csv")
    print(f"Exact duplicate rows: {rech_raw.duplicated().sum()}")
    print(f"Distinct recharge_id: {rech_raw['recharge_id'].nunique()}")
    non_num_amt = pd.to_numeric(rech_raw["amount_inr"], errors="coerce").isna().sum()
    print(f"Non-numeric amount_inr values: {non_num_amt}")
    print(f"Distinct raw status spellings: {rech_raw['status'].nunique()}")
    orphan_rows = ~rech_raw["subscriber_id"].isin(subs_raw["subscriber_id"])
    print(f"Orphan recharge rows: {orphan_rows.sum()}")

    subs = subs_raw.drop_duplicates().copy()
    print(f"\n[Clean Subscribers] After drop_duplicates: {len(subs)} rows")

    city_map = {
        "chennai": "Chennai", "madras": "Chennai",
        "mumbai": "Mumbai", "bombay": "Mumbai",
        "bengaluru": "Bengaluru", "bangalore": "Bengaluru",
        "delhi": "Delhi", "new delhi": "Delhi",
        "hyderabad": "Hyderabad", "hyd": "Hyderabad",
        "pune": "Pune",
        "kolkata": "Kolkata", "calcutta": "Kolkata",
    }
    raw_city_before = subs["city"].copy()
    subs["city"] = subs["city"].astype(str).str.strip().str.lower().map(city_map)
    print(f"City values standardized: {(raw_city_before != subs['city']).sum()}")

    auto_map = {"yes": "Yes", "y": "Yes", "no": "No", "n": "No"}
    raw_auto_before = subs["auto_renew"].copy()
    subs["auto_renew"] = subs["auto_renew"].astype(str).str.strip().str.lower().map(auto_map)
    print(f"auto_renew values standardized: {(raw_auto_before != subs['auto_renew']).sum()}")

    invalid_age_mask = subs["age"].notna() & ((subs["age"] < 10) | (subs["age"] > 100))
    print(f"Invalid ages replaced with NaN: {invalid_age_mask.sum()}")
    subs.loc[invalid_age_mask, "age"] = np.nan

    print("City distribution:\n", subs["city"].value_counts())
    print("auto_renew distribution:\n", subs["auto_renew"].value_counts())
    print(f"Missing age: {subs['age'].isna().sum()}, Missing payment_mode: {subs['payment_mode'].isna().sum()}")
    print(f"Churned subscribers: {subs['churned'].sum()} ({subs['churned'].mean()*100:.2f}%)")

    rech = rech_raw.drop_duplicates().copy()
    print(f"\n[Clean Recharges] After drop_duplicates: {len(rech)} rows")
    valid_subs = set(subs["subscriber_id"])
    orphan_mask = ~rech["subscriber_id"].isin(valid_subs)
    print(f"Orphan rows removed: {orphan_mask.sum()}")
    rech = rech[~orphan_mask].copy()
    print(f"Remaining recharges: {len(rech)} rows")

    raw_status_before = rech["status"].copy()
    rech["status"] = rech["status"].astype(str).str.strip().str.lower()
    print(f"Status values lowercased/changed: {(raw_status_before != rech['status']).sum()}")

    sub_monthly = subs.set_index("subscriber_id")["monthly_recharge_inr"]
    numeric_amt = pd.to_numeric(rech["amount_inr"], errors="coerce")
    bad_amt_mask = numeric_amt.isna()
    print(f"Amounts rebuilt from monthly_recharge_inr: {bad_amt_mask.sum()}")
    rech["amount_inr"] = numeric_amt
    rech.loc[bad_amt_mask, "amount_inr"] = rech.loc[bad_amt_mask, "subscriber_id"].map(sub_monthly)
    rech["amount_inr"] = rech["amount_inr"].astype(int)
    rech["recharge_date"] = pd.to_datetime(rech["recharge_date"]).dt.strftime("%Y-%m-%d")

    print("Status counts:\n", rech["status"].value_counts())
    print(f"Total successful recharge amount: INR {rech.loc[rech['status'] == 'success', 'amount_inr'].sum():,}")

    subs.to_csv(os.path.join(CLEAN_DIR, "subscribers.csv"), index=False)
    rech.to_csv(os.path.join(CLEAN_DIR, "recharges.csv"), index=False)
    shutil.copyfile(os.path.join(RAW_DIR, "plans.csv"), os.path.join(CLEAN_DIR, "plans.csv"))

    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
    conn = sqlite3.connect(DB_PATH)
    subs.to_sql("subscribers", conn, index=False, if_exists="replace")
    rech.to_sql("recharges", conn, index=False, if_exists="replace")
    plans_raw.to_sql("plans", conn, index=False, if_exists="replace")

    with open(SQL_PATH, "r") as f:
        raw_sql = f.read()
    queries = [q.strip() for q in raw_sql.split(";") if q.strip()]

    for idx, q in enumerate(queries, 1):
        print(f"\n--- SQL Query Q{idx} ---")
        res = pd.read_sql_query(q, conn)
        print(res.to_string(index=False))

    succ_rech = rech[rech["status"] == "success"]
    merged_q1 = plans_raw.merge(subs[["subscriber_id", "plan_id"]], on="plan_id", how="left")
    rev_by_sub = succ_rech.groupby("subscriber_id")["amount_inr"].agg(["sum", "count"]).reset_index()
    merged_q1 = merged_q1.merge(rev_by_sub, on="subscriber_id", how="left")
    pand_q1 = (
        merged_q1.groupby(["plan_id", "plan_name"], as_index=False)
        .agg(total_revenue_inr=("sum", "sum"), total_txns=("count", "sum"), subscriber_count=("subscriber_id", "nunique"))
        .sort_values("total_revenue_inr", ascending=False)
    )
    pand_q1["avg_recharge_inr"] = (pand_q1["total_revenue_inr"] / pand_q1["total_txns"]).round(2)
    print("\n--- Pandas Verification of Q1 (Top Row) ---")
    print(pand_q1.head(1).to_string(index=False))
    conn.close()


if __name__ == "__main__":
    main()
