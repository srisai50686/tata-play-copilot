import json
import os
import sqlite3
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel

from features import ALL_FEATURES, build_features
import llm_client
import mock_llm
from part_d import build_policy_collection, retrieve

DB_PATH = os.path.join("data", "tataplay.db")
OUT_DIR = "outputs"
ALLOWED_POLICIES = {
    "recharge_and_refund_policy.txt",
    "plan_change_policy.txt",
    "retention_offers_policy.txt",
    "technical_support_policy.txt",
    "cancellation_policy.txt",
}


class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def build_brief(subscriber_id: str, conn, model, scores_df, segs_df, policy_col, stats=None):
    sub_df = pd.read_sql_query("SELECT * FROM subscribers WHERE subscriber_id = ?", conn, params=(subscriber_id,))
    rech_df = pd.read_sql_query("SELECT * FROM recharges WHERE subscriber_id = ?", conn, params=(subscriber_id,))
    sub_df = sub_df.replace({None: np.nan})

    feat_df = build_features(sub_df, rech_df)
    tenure_months = int(feat_df["tenure_months"].iloc[0])
    failed_recharges_6m = int(feat_df["n_failed_6m"].iloc[0])

    file_prob = float(scores_df.loc[scores_df["subscriber_id"] == subscriber_id, "churn_probability"].iloc[0])
    model_prob = float(model.predict_proba(feat_df[ALL_FEATURES])[:, 1][0])
    assert round(file_prob, 4) == round(model_prob, 4), f"Probability mismatch for {subscriber_id}: {file_prob} vs {model_prob}"

    if model_prob >= 0.40:
        risk_band = "High"
    elif model_prob >= 0.20:
        risk_band = "Medium"
    else:
        risk_band = "Low"

    segment = str(segs_df.loc[segs_df["subscriber_id"] == subscriber_id, "segment_name"].iloc[0])

    query = f"retention offer for a {risk_band} risk subscriber with {tenure_months} months tenure and {failed_recharges_6m} failed recharges"
    hits = retrieve(policy_col, query, k=3)
    ctx_blocks = "\n\n".join(f"[{src}]\n{doc}" for src, _, doc in hits)

    sys_msg = (
        "RETENTION BRIEF. Reply with one valid JSON object only containing keys "
        "subscriber_id, risk_band, recommended_action, and policy_source, using only the policy context provided."
    )
    usr_msg = (
        f"FACTS:\n"
        f"subscriber_id: {subscriber_id}\n"
        f"risk_band: {risk_band}\n"
        f"tenure_months: {tenure_months}\n"
        f"failed_recharges_6m: {failed_recharges_6m}\n"
        f"segment: {segment}\n\n"
        f"POLICY CONTEXT:\n{ctx_blocks}"
    )

    msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}]

    brief_obj = None
    for attempt in range(1, 4):
        raw = llm_client.call_llm(msgs, stats=stats)
        try:
            data = json.loads(raw)
            obj = RetentionBrief(**data)
            if obj.subscriber_id != subscriber_id:
                raise ValueError(f"subscriber_id mismatch: got {obj.subscriber_id}, expected {subscriber_id}")
            if obj.risk_band != risk_band:
                raise ValueError(f"risk_band mismatch: got {obj.risk_band}, expected {risk_band}")
            if obj.policy_source not in ALLOWED_POLICIES:
                raise ValueError(f"Invalid policy_source: {obj.policy_source}")
            brief_obj = obj
            break
        except Exception as exc:
            msgs.append({"role": "assistant", "content": raw})
            msgs.append({"role": "user", "content": f"VALIDATION ERROR: {exc}"})

    if brief_obj is None:
        raise RuntimeError(f"Failed to produce a valid RetentionBrief for {subscriber_id}")

    facts_out = {
        "subscriber_id": subscriber_id,
        "churn_probability": round(model_prob, 6),
        "risk_band": risk_band,
        "tenure_months": tenure_months,
        "failed_recharges_6m": failed_recharges_6m,
        "segment": segment,
    }
    return facts_out, brief_obj.model_dump()


def main():
    conn = sqlite3.connect(DB_PATH)
    model = joblib.load(os.path.join(OUT_DIR, "churn_model.joblib"))
    scores_df = pd.read_csv(os.path.join(OUT_DIR, "test_scores.csv"))
    segs_df = pd.read_csv(os.path.join(OUT_DIR, "segments.csv"))
    priority_df = pd.read_csv(os.path.join(OUT_DIR, "retention_priority.csv"))
    policy_col = build_policy_collection(size=400, overlap=60, name="policies_400")

    mock_llm.reset()
    stats = {"rate_limits": 0, "total_calls": 0}
    records = []

    for sid in priority_df["subscriber_id"]:
        facts, brief = build_brief(sid, conn, model, scores_df, segs_df, policy_col, stats=stats)
        records.append({"facts": facts, "brief": brief})

    out_path = os.path.join(OUT_DIR, "retention_briefs.jsonl")
    with open(out_path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    conn.close()

    briefs_df = pd.DataFrame([r["brief"] for r in records])
    print(f"Generated and validated {len(briefs_df)} retention briefs (rate_limits recovered: {stats['rate_limits']}).")
    print("\nCounts by risk_band:")
    print(briefs_df["risk_band"].value_counts())
    print("\nCounts by recommended_action:")
    print(briefs_df["recommended_action"].value_counts())
    print("\nAll briefs:")
    print(briefs_df.to_string(index=False))


if __name__ == "__main__":
    main()
