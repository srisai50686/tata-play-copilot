import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from features import ALL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_features

CLEAN_DIR = os.path.join("data", "clean")
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)


def make_preprocessor():
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", num_pipe, NUMERIC_FEATURES),
        ("cat", cat_pipe, CATEGORICAL_FEATURES),
    ])


def eval_cost(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    cost = 1200 * fn + 300 * fp
    return tn, fp, fn, tp, cost


def main():
    subs = pd.read_csv(os.path.join(CLEAN_DIR, "subscribers.csv"))
    rech = pd.read_csv(os.path.join(CLEAN_DIR, "recharges.csv"))

    n_total = len(subs)
    n_churn = int(subs["churned"].sum())
    print(f"Class balance: {n_churn} of {n_total} ({n_churn / n_total * 100:.2f}%)")

    df = build_features(subs, rech)
    print(f"Missing recency_days: {df['recency_days'].isna().sum()}")

    X = df[ALL_FEATURES]
    y = df["churned"].values

    X_temp, X_test, y_temp, y_test, idx_temp, idx_test = train_test_split(
        X, y, df.index, test_size=0.20, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val, idx_train, idx_val = train_test_split(
        X_temp, y_temp, idx_temp, test_size=0.25, stratify=y_temp, random_state=42
    )
    print(f"Split sizes: {len(X_train)} / {len(X_val)} / {len(X_test)} with {y_train.sum()} / {y_val.sum()} / {y_test.sum()} churners")

    leak_num = NUMERIC_FEATURES + ["next_cycle_recharge_inr"]
    leak_cat = CATEGORICAL_FEATURES + ["closure_request_logged"]
    leak_prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), leak_num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), leak_cat),
    ])
    rf_leak = Pipeline([("prep", leak_prep), ("clf", RandomForestClassifier(n_estimators=100, random_state=42))])
    rf_leak.fit(df.loc[idx_train, leak_num + leak_cat], y_train)
    pred_leak = rf_leak.predict(df.loc[idx_val, leak_num + leak_cat])

    rf_clean = Pipeline([("prep", make_preprocessor()), ("clf", RandomForestClassifier(n_estimators=100, random_state=42))])
    rf_clean.fit(X_train, y_train)
    pred_clean = rf_clean.predict(X_val)

    print(f"With leakage -> Val Acc: {accuracy_score(y_val, pred_leak):.3f}, Val F1: {f1_score(y_val, pred_leak):.3f}")
    print(f"Without leakage -> Val Acc: {accuracy_score(y_val, pred_clean):.3f}, Val F1: {f1_score(y_val, pred_clean):.3f}")

    prep = make_preprocessor()
    X_train_tr = prep.fit_transform(X_train)
    print(f"Transformed output columns: {X_train_tr.shape[1]}")
    age_idx = NUMERIC_FEATURES.index("age")
    tenure_idx = NUMERIC_FEATURES.index("tenure_months")
    learned_age_med = prep.named_transformers_["num"].named_steps["imputer"].statistics_[age_idx]
    learned_tenure_mean = prep.named_transformers_["num"].named_steps["scaler"].mean_[tenure_idx]
    full_tenure_mean = df["tenure_months"].mean()
    print(f"Learned median age (train): {learned_age_med:.1f}")
    print(f"Scaler mean tenure_months (train): {learned_tenure_mean:.2f} vs full-data mean: {full_tenure_mean:.2f}")
    assert not np.isnan(X_train_tr).any(), "NaNs remain after transform!"

    maj_pred = np.zeros_like(y_val)
    print(f"\nMajority baseline -> Val Acc: {accuracy_score(y_val, maj_pred):.3f}, Val F1: {f1_score(y_val, maj_pred):.3f}")

    lr_base = Pipeline([("prep", make_preprocessor()), ("clf", LogisticRegression(max_iter=2000))])
    lr_base.fit(X_train, y_train)
    lr_val_pred = lr_base.predict(X_val)
    print(
        f"LogisticRegression -> Val Acc: {accuracy_score(y_val, lr_val_pred):.3f}, "
        f"Prec: {precision_score(y_val, lr_val_pred):.3f}, Rec: {recall_score(y_val, lr_val_pred):.3f}, "
        f"F1: {f1_score(y_val, lr_val_pred):.3f}"
    )

    dt_unlim = Pipeline([("prep", make_preprocessor()), ("clf", DecisionTreeClassifier(random_state=42))])
    dt_unlim.fit(X_train, y_train)
    print(
        f"Unlimited DecisionTree -> Train Acc: {accuracy_score(y_train, dt_unlim.predict(X_train)):.3f}, "
        f"Val F1: {f1_score(y_val, dt_unlim.predict(X_val)):.3f}"
    )

    rf_def = Pipeline([("prep", make_preprocessor()), ("clf", RandomForestClassifier(n_estimators=100, random_state=42))])
    rf_def.fit(X_train, y_train)
    print(
        f"Default RandomForest -> Train Acc: {accuracy_score(y_train, rf_def.predict(X_train)):.3f}, "
        f"Val F1: {f1_score(y_val, rf_def.predict(X_val)):.3f}"
    )

    print("\nDecision Tree depth sweep:")
    for d in range(1, 11):
        dt = Pipeline([("prep", make_preprocessor()), ("clf", DecisionTreeClassifier(max_depth=d, random_state=42))])
        dt.fit(X_train, y_train)
        tr_acc = accuracy_score(y_train, dt.predict(X_train))
        va_f1 = f1_score(y_val, dt.predict(X_val))
        print(f"  depth={d:2d} | train_acc={tr_acc:.3f} | val_f1={va_f1:.3f}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    lr_grid = GridSearchCV(
        Pipeline([("prep", make_preprocessor()), ("clf", LogisticRegression(max_iter=2000))]),
        param_grid={"clf__C": [0.01, 0.1, 1, 10, 100]},
        scoring="f1",
        cv=cv,
    )
    lr_grid.fit(X_train, y_train)
    lr_best_idx = lr_grid.best_index_
    print(
        f"\nLR GridSearch -> combinations={len(lr_grid.cv_results_['params'])}, "
        f"fits={len(lr_grid.cv_results_['params']) * 5}, best_params={lr_grid.best_params_}, "
        f"best_CV_F1={lr_grid.best_score_:.3f} (std {lr_grid.cv_results_['std_test_score'][lr_best_idx]:.3f})"
    )

    rf_grid = GridSearchCV(
        Pipeline([("prep", make_preprocessor()), ("clf", RandomForestClassifier(random_state=42))]),
        param_grid={
            "clf__n_estimators": [50, 100, 200],
            "clf__max_depth": [3, 4, 5, 6, 8],
            "clf__max_features": [3, 4, 5],
        },
        scoring="f1",
        cv=cv,
    )
    rf_grid.fit(X_train, y_train)
    rf_best_idx = rf_grid.best_index_
    print(
        f"RF GridSearch -> combinations={len(rf_grid.cv_results_['params'])}, "
        f"fits={len(rf_grid.cv_results_['params']) * 5}, best_params={rf_grid.best_params_}, "
        f"best_CV_F1={rf_grid.best_score_:.3f} (std {rf_grid.cv_results_['std_test_score'][rf_best_idx]:.3f})"
    )

    thresholds = np.round(np.arange(0.10, 0.91, 0.05), 2)
    best_models = {}
    for name, model in [("random_forest", rf_grid.best_estimator_), ("logistic_regression", lr_grid.best_estimator_)]:
        val_probs = model.predict_proba(X_val)[:, 1]
        best_t, best_c = None, float("inf")
        for t in thresholds:
            _, _, _, _, c = eval_cost(y_val, (val_probs >= t).astype(int))
            if c < best_c:
                best_c, best_t = c, t
        best_models[name] = (model, best_t, best_c)
        print(f"Validation cost optimization [{name}]: best_threshold={best_t:.2f}, val_cost=INR {best_c:,}")

    no_action_test_cost = 1200 * int(y_test.sum())
    offer_all_test_cost = 300 * int((y_test == 0).sum())
    print(f"\nTest Reference Policies -> No action: INR {no_action_test_cost:,} | Offer everybody: INR {offer_all_test_cost:,}")

    for name, (model, thresh, val_cost) in best_models.items():
        test_probs = model.predict_proba(X_test)[:, 1]
        test_preds = (test_probs >= thresh).astype(int)
        tn, fp, fn, tp, test_cost = eval_cost(y_test, test_preds)
        prec = precision_score(y_test, test_preds)
        rec = recall_score(y_test, test_preds)
        f1 = f1_score(y_test, test_preds)
        print(
            f"Test [{name} @ {thresh:.2f}] -> TN={tn}, FP={fp}, FN={fn}, TP={tp} | "
            f"Prec={prec:.3f}, Rec={rec:.3f}, F1={f1:.3f}, Cost=INR {test_cost:,} "
            f"({test_cost / no_action_test_cost * 100:.1f}% of no-action)"
        )

    selected_name = min(best_models, key=lambda k: best_models[k][2])
    selected_model, selected_thresh, _ = best_models[selected_name]
    print(f"\nSelected model (lowest validation cost): {selected_name} (threshold={selected_thresh:.2f})")

    rf_est = rf_grid.best_estimator_.named_steps["clf"]
    feat_names = rf_grid.best_estimator_.named_steps["prep"].get_feature_names_out()
    imp_series = pd.Series(rf_est.feature_importances_, index=feat_names).sort_values(ascending=False)
    print("\nTop 5 Random Forest feature importances:")
    print(imp_series.head(5).round(4))

    lr_est = lr_grid.best_estimator_.named_steps["clf"]
    lr_names = lr_grid.best_estimator_.named_steps["prep"].get_feature_names_out()
    coef_series = pd.Series(lr_est.coef_[0], index=lr_names)
    print("\nSelected Logistic Regression coefficients:")
    for f in ["num__support_calls_90d", "num__tenure_months", "num__n_failed_6m", "cat__auto_renew_No"]:
        print(f"  {f}: {coef_series[f]:+.3f}")

    model_path = os.path.join(OUT_DIR, "churn_model.joblib")
    joblib.dump(selected_model, model_path)
    reloaded = joblib.load(model_path)
    orig_test_probs = selected_model.predict_proba(X_test)[:, 1]
    reloaded_probs = reloaded.predict_proba(X_test)[:, 1]
    assert np.allclose(orig_test_probs, reloaded_probs), "Reloaded predictions do not match!"
    print("Joblib save & reload verified identically.")

    test_scores = pd.DataFrame({
        "subscriber_id": df.loc[idx_test, "subscriber_id"].values,
        "churn_probability": np.round(orig_test_probs, 6),
        "churned": y_test,
    })
    test_scores.to_csv(os.path.join(OUT_DIR, "test_scores.csv"), index=False)
    print(f"Saved outputs/test_scores.csv ({len(test_scores)} rows).")


if __name__ == "__main__":
    main()
