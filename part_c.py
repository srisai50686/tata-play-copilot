import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CLEAN_DIR = os.path.join("data", "clean")
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)


def main():
    subs = pd.read_csv(os.path.join(CLEAN_DIR, "subscribers.csv"))

    cluster_cols = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
    scaler_c = StandardScaler()
    X_clust = scaler_c.fit_transform(subs[cluster_cols])

    print("=== K-Means Elbow & Silhouette Table ===")
    kmeans_models = {}
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X_clust)
        sil = silhouette_score(X_clust, labels)
        kmeans_models[k] = km
        print(f"K={k} | inertia={km.inertia_:.1f} | silhouette={sil:.3f}")

    chosen_k = 4
    km4 = kmeans_models[chosen_k]
    subs["segment_id"] = km4.labels_

    profile = (
        subs.groupby("segment_id")
        .agg(
            size=("subscriber_id", "count"),
            mean_tenure=("tenure_months", "mean"),
            mean_hours=("hours_watched_per_week", "mean"),
            mean_recharge=("monthly_recharge_inr", "mean"),
            churn_rate=("churned", "mean"),
        )
        .reset_index()
    )

    prem_id = int(profile.loc[profile["mean_recharge"].idxmax(), "segment_id"])
    risk_id = int(profile.loc[profile["churn_rate"].idxmax(), "segment_id"])

    seg_names = {}
    for _, row in profile.iterrows():
        sid = int(row["segment_id"])
        if sid == prem_id:
            seg_names[sid] = "Premium"
        elif sid == risk_id:
            seg_names[sid] = "At-Risk"
        elif row["mean_tenure"] >= 20:
            seg_names[sid] = "Steady Family"
        else:
            seg_names[sid] = "Budget Casual"

    profile["segment_name"] = profile["segment_id"].map(seg_names)
    print("\n=== Chosen K=4 Segment Profile ===")
    print(profile.round(3).to_string(index=False))

    new_sub = np.array([[4.0, 15.0, 520.0]])
    new_sub_scaled = (new_sub - scaler_c.mean_) / scaler_c.scale_
    dists = np.linalg.norm(km4.cluster_centers_ - new_sub_scaled, axis=1)
    manual_cluster = int(np.argmin(dists))
    predict_cluster = int(km4.predict(new_sub_scaled)[0])
    assert manual_cluster == predict_cluster
    print("\n=== New Subscriber Assignment (tenure=4, hours=15, recharge=520) ===")
    for cid, d in enumerate(dists):
        print(f"  Cluster {cid} ({seg_names[cid]}): distance = {d:.4f}")
    print(f"Nearest cluster: {manual_cluster} ({seg_names[manual_cluster]}), agrees with km.predict(): {predict_cluster}")

    subs["segment_name"] = subs["segment_id"].map(seg_names)
    subs[["subscriber_id", "segment_id", "segment_name"]].to_csv(
        os.path.join(OUT_DIR, "segments.csv"), index=False
    )

    view_cols = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]
    corr_mat = subs[view_cols].corr()
    print("\n=== Viewing Features Correlation Matrix ===")
    print(corr_mat.round(3))
    print("Pairs with |r| > 0.90:")
    for i in range(len(view_cols)):
        for j in range(i + 1, len(view_cols)):
            r = corr_mat.iloc[i, j]
            if abs(r) > 0.90:
                print(f"  {view_cols[i]} <-> {view_cols[j]}: {r:.3f}")

    active = subs[subs["churned"] == 0].copy()
    spend_features = [
        "monthly_recharge_inr",
        "tenure_months",
        "hours_watched_per_week",
        "hd_hours_per_week",
        "sports_hours_per_week",
        "channels_watched",
        "support_calls_90d",
    ]
    Xs = active[spend_features]
    ys = active["next_cycle_recharge_inr"].values
    Xs_train, Xs_test, ys_train, ys_test = train_test_split(Xs, ys, test_size=0.20, random_state=42)
    print(f"\nSpend model split (churned==0): {len(Xs_train)} train, {len(Xs_test)} test rows")

    alphas = [0.001, 0.01, 0.1, 0.5, 1, 2, 5, 10, 20, 100]

    ols_pipe = Pipeline([("sc", StandardScaler()), ("reg", LinearRegression())])
    ols_pipe.fit(Xs_train, ys_train)

    ridge_grid = GridSearchCV(
        Pipeline([("sc", StandardScaler()), ("reg", Ridge())]),
        param_grid={"reg__alpha": alphas},
        cv=5,
        scoring="r2",
    )
    ridge_grid.fit(Xs_train, ys_train)

    lasso_grid = GridSearchCV(
        Pipeline([("sc", StandardScaler()), ("reg", Lasso(max_iter=10000))]),
        param_grid={"reg__alpha": alphas},
        cv=5,
        scoring="r2",
    )
    lasso_grid.fit(Xs_train, ys_train)

    for name, est, cv_r2, best_a in [
        ("LinearRegression", ols_pipe, None, None),
        ("Ridge", ridge_grid.best_estimator_, ridge_grid.best_score_, ridge_grid.best_params_["reg__alpha"]),
        ("Lasso", lasso_grid.best_estimator_, lasso_grid.best_score_, lasso_grid.best_params_["reg__alpha"]),
    ]:
        preds = est.predict(Xs_test)
        r2 = r2_score(ys_test, preds)
        mae = mean_absolute_error(ys_test, preds)
        rmse = np.sqrt(mean_squared_error(ys_test, preds))
        print(f"{name:16s} | alpha={str(best_a):5s} | CV_R2={str(round(cv_r2, 4)) if cv_r2 else 'N/A':6s} | Test_R2={r2:.4f} | MAE={mae:.2f} | RMSE={rmse:.2f}")

    lasso_coefs = pd.Series(lasso_grid.best_estimator_.named_steps["reg"].coef_, index=spend_features)
    zero_feats = lasso_coefs[lasso_coefs == 0].index.tolist()
    print(f"Lasso exact zero coefficients: {zero_feats}")

    ols_hours_coefs, ridge_hours_coefs = [], []
    h_idx = spend_features.index("hours_watched_per_week")
    for k in range(5):
        sub_idx = Xs_train.sample(frac=0.80, random_state=k).index
        p_ols = Pipeline([("sc", StandardScaler()), ("reg", LinearRegression())]).fit(Xs_train.loc[sub_idx], ys_train[Xs_train.index.get_indexer(sub_idx)])
        p_rdg = Pipeline([("sc", StandardScaler()), ("reg", Ridge(alpha=20))]).fit(Xs_train.loc[sub_idx], ys_train[Xs_train.index.get_indexer(sub_idx)])
        ols_hours_coefs.append(p_ols.named_steps["reg"].coef_[h_idx])
        ridge_hours_coefs.append(p_rdg.named_steps["reg"].coef_[h_idx])

    print(
        f"Stability std (ddof=0) of hours_watched_per_week coef -> "
        f"OLS: {np.std(ols_hours_coefs, ddof=0):.2f} vs Ridge(alpha=20): {np.std(ridge_hours_coefs, ddof=0):.2f}"
    )

    test_scores = pd.read_csv(os.path.join(OUT_DIR, "test_scores.csv"))
    test_full = test_scores.drop(columns=['churned']).merge(subs, on="subscriber_id", how="left")
    best_ridge = ridge_grid.best_estimator_
    test_full["predicted_next_recharge_inr"] = np.round(best_ridge.predict(test_full[spend_features]), 2)
    test_full["revenue_at_risk_inr"] = np.round(
        test_full["churn_probability"] * test_full["predicted_next_recharge_inr"], 2
    )
    test_full["segment_name"] = test_full["subscriber_id"].map(subs.set_index("subscriber_id")["segment_name"])

    top15 = test_full.sort_values("revenue_at_risk_inr", ascending=False).head(15).copy()
    out_cols = ["subscriber_id", "churn_probability", "predicted_next_recharge_inr", "revenue_at_risk_inr", "segment_name", "churned"]
    top15[out_cols].to_csv(os.path.join(OUT_DIR, "retention_priority.csv"), index=False)

    print("\n=== Top 15 Revenue-at-Risk Test Subscribers ===")
    print(top15[out_cols].to_string(index=False))
    print(f"Total revenue at risk (top 15): INR {top15['revenue_at_risk_inr'].sum():,.2f}")
    print(f"Actual churners among top 15: {int(top15['churned'].sum())} of 15")


if __name__ == "__main__":
    main()
