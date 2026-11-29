import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from scipy.optimize import minimize
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import root_mean_squared_log_error
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    OrdinalEncoder,
    QuantileTransformer,
    StandardScaler,
    TargetEncoder,
)
from tqdm import tqdm
from xgboost import XGBRegressor

def add_features(train_df, test_df):
    train = train_df.copy()
    test = test_df.copy()

    lang_loc_med = train.groupby('primary_language')['lines_of_code'].median()
    lang_com_med = train.groupby('primary_language')['num_commits'].median()
    cat_loc_med = train.groupby('project_category')['lines_of_code'].median()

    global_loc_med = train['lines_of_code'].median()
    global_com_med = train['num_commits'].median()

    for df in (train, test):
        df['commits_per_active_day'] = df['num_commits'] / (df['active_commit_days'] + 1)
        df['active_day_ratio'] = df['active_commit_days'] / (df['project_span_days'] + 1)
        df['lines_per_active_day'] = df['lines_added_total'] / (df['active_commit_days'] + 1)
        df['avg_lines_per_commit'] = df['lines_added_total'] / (df['num_commits'] + 1)
        df['burstiness'] = df['max_lines_in_one_commit'] / (df['lines_added_total'] + 1)
        df['weekend_night_intensity'] = (
            df['pct_commits_weekend'].fillna(0) + df['pct_commits_late_night'].fillna(0)
        ) * df['active_commit_days']

        mapped_lang_loc = df['primary_language'].map(lang_loc_med).fillna(global_loc_med)
        mapped_lang_com = df['primary_language'].map(lang_com_med).fillna(global_com_med)
        mapped_cat_loc = df['project_category'].map(cat_loc_med).fillna(global_loc_med)

        df['loc_vs_lang_median'] = df['lines_of_code'] / (mapped_lang_loc + 1)
        df['commits_vs_lang_median'] = df['num_commits'] / (mapped_lang_com + 1)
        df['loc_vs_cat_median'] = df['lines_of_code'] / (mapped_cat_loc + 1)

        for col in ['lines_of_code', 'lines_added_total', 'num_commits', 'stars', 'page_weight_kb']:
            df[f'log1p_{col}'] = np.log1p(df[col].clip(lower=0))

    return train, test

train_data = pd.read_csv("train.csv")
test_data = pd.read_csv("test.csv")

all_cols = [c for c in train_data.columns if c not in ['hours_spent', 'project_id', 'log_hours', 'hours_bucket']]

X_train = train_data[all_cols]
y_train = train_data["hours_spent"]
X_test = test_data[all_cols]
# y_test = test_data["hours_spent"] if "hours_spent" in test_data.columns else None

categorical_cols = [
    'commit_cadence', 'primary_language', 'framework', 'uses_game_engine',
    'has_tests', 'has_ci_config', 'has_dockerfile', 'has_backend',
    'has_database', 'has_custom_art', 'readme_has_install_instructions',
    'has_license', 'has_docs_folder', 'url_is_live', 'hosting_type',
    'is_mobile_responsive', 'has_custom_domain', 'project_category',
    'is_multiplayer', 'mentions_ai_api', 'is_clone_or_tutorial',
    'is_forked_from_template'
]
multi_cat_cols = ['commit_cadence', 'primary_language', 'framework', 'hosting_type', 'project_category']
binary_cat_cols = [c for c in categorical_cols if c not in multi_cat_cols]
prior_projects = ['author_prior_projects']
acc_years = ['author_account_age_years']

# All columns CatBoost should treat as native categoricals
cb_cat_cols = categorical_cols + prior_projects + acc_years

sample_tr, _ = add_features(X_train.iloc[:5], X_test.iloc[:5])
excluded_cols = set(cb_cat_cols)
numerical_cols = [col for col in sample_tr.columns if col not in excluded_cols]

preprocessor = ColumnTransformer(
    transformers=[
        ('num', SimpleImputer(strategy='median'), numerical_cols),
        ('bin', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(drop='if_binary', handle_unknown='ignore'))
        ]), binary_cat_cols),
        ('multi', TargetEncoder(
            target_type="continuous",
            smooth=10.0,
            cv=KFold(n_splits=5, shuffle=True, random_state=42)
        ), multi_cat_cols),
        ('pp', Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OrdinalEncoder(categories=[["0", "1-2", "3-5", "6+"]], handle_unknown='use_encoded_value', unknown_value=-1))
        ]), prior_projects),
        ('ay', Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OrdinalEncoder(categories=[["<1", "1-2", "3-5", "6+"]], handle_unknown='use_encoded_value', unknown_value=-1))
        ]), acc_years),
    ]
)

def prep_for_catboost(df, cat_cols):
    """Converts categorical columns to strings so CatBoost handles NaNs cleanly."""
    df_cb = df.copy()
    for col in cat_cols:
        df_cb[col] = df_cb[col].fillna("Missing").astype(str)
    return df_cb

SEEDS = [42, 2026, 777]
N_SPLITS = 5
y_bins = pd.qcut(np.log1p(y_train), q=15, labels=False, duplicates="drop")

oof_xgb = np.zeros(len(X_train))
oof_lgb = np.zeros(len(X_train))
oof_hgb = np.zeros(len(X_train))
oof_ridge = np.zeros(len(X_train))
oof_cb = np.zeros(len(X_train))

test_xgb = np.zeros(len(X_test))
test_lgb = np.zeros(len(X_test))
test_hgb = np.zeros(len(X_test))
test_ridge = np.zeros(len(X_test))
test_cb = np.zeros(len(X_test))

for seed in SEEDS:
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)

    seed_oof_xgb = np.zeros(len(X_train))
    seed_oof_lgb = np.zeros(len(X_train))
    seed_oof_hgb = np.zeros(len(X_train))
    seed_oof_ridge = np.zeros(len(X_train))
    seed_oof_cb = np.zeros(len(X_train))

    for fold, (train_idx, val_idx) in tqdm(enumerate(skf.split(X_train, y_bins), 1), total=N_SPLITS, desc=f"Seed {seed}"):
        X_tr_raw = X_train.iloc[train_idx]
        X_va_raw = X_train.iloc[val_idx]
        y_tr_log = np.log1p(y_train.iloc[train_idx])
        y_val_log = np.log1p(y_train.iloc[val_idx])

        # Fold-specific group medians
        X_train_subset, X_val_subset = add_features(X_tr_raw, X_va_raw)
        _, X_test_subset = add_features(X_tr_raw, X_test)

        fold_prep = clone(preprocessor)
        fold_prep.set_params(multi__cv=KFold(n_splits=N_SPLITS, shuffle=True, random_state=seed))

        X_tr_proc = fold_prep.fit_transform(X_train_subset, y_tr_log)
        X_val_proc = fold_prep.transform(X_val_subset)
        X_test_proc = fold_prep.transform(X_test_subset)

        # 1. XGBoost
        xgb = XGBRegressor(
            n_estimators=2500,
            learning_rate=0.02,
            max_depth=6,
            min_child_weight=7,
            subsample=0.7290138619461785,
            colsample_bytree=0.6161376880278437,
            reg_alpha=0.2350928920976671,
            reg_lambda=13.266837952247215,
            gamma=0.12159653044843288,
            early_stopping_rounds=50,
            eval_metric="rmse",
            random_state=seed + fold,
            n_jobs=-1
        )
        xgb.fit(X_tr_proc, y_tr_log, eval_set=[(X_val_proc, y_val_log)], verbose=False)
        seed_oof_xgb[val_idx] = xgb.predict(X_val_proc)
        test_xgb += xgb.predict(X_test_proc) / (N_SPLITS * len(SEEDS))

        # 2. LightGBM
        lgb = LGBMRegressor(
            n_estimators=2500,
            learning_rate=0.02,
            num_leaves=27,
            max_depth=7,
            min_child_samples=51,
            subsample=0.7526412515068978,
            subsample_freq=1,
            colsample_bytree=0.515947788827582,
            reg_alpha=0.49678828648440426,
            reg_lambda=11.469264647659724,
            min_split_gain=0.25856951411262663,
            random_state=seed + fold,
            n_jobs=-1,
            verbose=-1
        )
        lgb.fit(
            X_tr_proc, y_tr_log,
            eval_X=X_val_proc, eval_y=y_val_log,
            callbacks=[early_stopping(50, verbose=False), log_evaluation(0)]
        )
        seed_oof_lgb[val_idx] = lgb.predict(X_val_proc)
        test_lgb += lgb.predict(X_test_proc) / (N_SPLITS * len(SEEDS))

        # 3. HistGradientBoosting
        hgb = HistGradientBoostingRegressor(
            max_iter=2500,
            learning_rate=0.02,
            max_leaf_nodes=45,
            max_depth=7,
            min_samples_leaf=14,
            l2_regularization=1.345295695799568,
            early_stopping=True,
            validation_fraction=None,
            n_iter_no_change=50,
            random_state=seed + fold,
            max_features=0.46444082115410507
        )
        hgb.fit(X_tr_proc, y_tr_log, X_val=X_val_proc, y_val=y_val_log)
        seed_oof_hgb[val_idx] = hgb.predict(X_val_proc)
        test_hgb += hgb.predict(X_test_proc) / (N_SPLITS * len(SEEDS))

        # 4. RidgeCV
        ridge_pipe = Pipeline([
            ('qt', QuantileTransformer(n_quantiles=min(500, len(X_tr_proc)), output_distribution='normal', random_state=seed)),
            ('scaler', StandardScaler()),
            ('ridge', RidgeCV(alphas=np.logspace(-1, 4, 30)))
        ])
        ridge_pipe.fit(X_tr_proc, y_tr_log)
        seed_oof_ridge[val_idx] = ridge_pipe.predict(X_val_proc)
        test_ridge += ridge_pipe.predict(X_test_proc) / (N_SPLITS * len(SEEDS))

        # 5. CatBoost (using native categorical features on the engineered DataFrames)
        X_tr_cb = prep_for_catboost(X_train_subset, cb_cat_cols)
        X_va_cb = prep_for_catboost(X_val_subset, cb_cat_cols)
        X_te_cb = prep_for_catboost(X_test_subset, cb_cat_cols)

        cb = CatBoostRegressor(
            iterations=3000,
            learning_rate=0.025,
            depth=6,
            l2_leaf_reg=5.0,
            random_strength=1.0,
            subsample=0.8,
            cat_features=cb_cat_cols,
            loss_function="RMSE",
            eval_metric="RMSE",
            early_stopping_rounds=50,
            random_seed=seed + fold,
            thread_count=-1,
            verbose=False
        )
        cb.fit(X_tr_cb, y_tr_log, eval_set=(X_va_cb, y_val_log), use_best_model=True)
        seed_oof_cb[val_idx] = cb.predict(X_va_cb)
        test_cb += cb.predict(X_te_cb) / (N_SPLITS * len(SEEDS))

    oof_xgb += seed_oof_xgb / len(SEEDS)
    oof_lgb += seed_oof_lgb / len(SEEDS)
    oof_hgb += seed_oof_hgb / len(SEEDS)
    oof_ridge += seed_oof_ridge / len(SEEDS)
    oof_cb += seed_oof_cb / len(SEEDS)

    print(
        f"Seed {seed} OOF | "
        f"XGB: {root_mean_squared_log_error(y_train, np.expm1(seed_oof_xgb).clip(min=0)):.5f} | "
        f"LGB: {root_mean_squared_log_error(y_train, np.expm1(seed_oof_lgb).clip(min=0)):.5f} | "
        f"HGB: {root_mean_squared_log_error(y_train, np.expm1(seed_oof_hgb).clip(min=0)):.5f} | "
        f"Ridge: {root_mean_squared_log_error(y_train, np.expm1(seed_oof_ridge).clip(min=0)):.5f} | "
        f"CB: {root_mean_squared_log_error(y_train, np.expm1(seed_oof_cb).clip(min=0)):.5f}"
    )

print("\n--- Overall OOF RMSLE ---")
print(f"XGBoost : {root_mean_squared_log_error(y_train, np.expm1(oof_xgb).clip(min=0)):.5f}")
print(f"LightGBM: {root_mean_squared_log_error(y_train, np.expm1(oof_lgb).clip(min=0)):.5f}")
print(f"HGB     : {root_mean_squared_log_error(y_train, np.expm1(oof_hgb).clip(min=0)):.5f}")
print(f"Ridge   : {root_mean_squared_log_error(y_train, np.expm1(oof_ridge).clip(min=0)):.5f}")
print(f"CatBoost: {root_mean_squared_log_error(y_train, np.expm1(oof_cb).clip(min=0)):.5f}")

# Optimize 5-model blend weights via SLSQP
oof_matrix = np.column_stack([oof_xgb, oof_lgb, oof_hgb, oof_ridge, oof_cb])
test_matrix = np.column_stack([test_xgb, test_lgb, test_hgb, test_ridge, test_cb])

def blend_loss(weights):
    blend_log = oof_matrix @ weights
    return root_mean_squared_log_error(y_train, np.expm1(blend_log).clip(min=y_train.min()))

res = minimize(
    blend_loss,
    x0=np.ones(5) / 5,
    bounds=[(0, 1)] * 5,
    constraints={'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0},
    method='SLSQP'
)

w_xgb, w_lgb, w_hgb, w_ridge, w_cb = res.x
print(f"\nOptimal Weights -> XGB: {w_xgb:.3f}, LGB: {w_lgb:.3f}, HGB: {w_hgb:.3f}, Ridge: {w_ridge:.3f}, CB: {w_cb:.3f}")
print(f"5-Model Ensemble OOF RMSLE: {res.fun:.5f}")

# Calculate final test predictions
final_test_log = test_matrix @ res.x
preds = np.expm1(final_test_log).clip(min=y_train.min())
# if y_test is not None:
#     print(f"Test RMSLE: {root_mean_squared_log_error(y_test, preds):.5f}")

predictions = pd.DataFrame({"hours_spent": preds}, index=test_data.project_id)
predictions.to_csv("predictions.csv")