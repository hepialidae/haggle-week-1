import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from xgboost import XGBRegressor
from sklearn.metrics import root_mean_squared_log_error
from sklearn.base import clone
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, QuantileTransformer, StandardScaler, TargetEncoder
from tqdm import tqdm

# base RMSLE: 0.71048
def add_features(train_df, test_df):
    train = train_df.copy()
    test = test_df.copy()

    # medians: 0.002 less RMSLE
    lang_loc_med = train.groupby('primary_language')['lines_of_code'].median()
    lang_com_med = train.groupby('primary_language')['num_commits'].median()
    cat_loc_med = train.groupby('project_category')['lines_of_code'].median()

    global_loc_med = train['lines_of_code'].median()
    global_com_med = train['num_commits'].median()

    for df in (train, test):
        # 0.005 less RMSLE
        df['commits_per_active_day'] = df['num_commits'] / (df['active_commit_days'] + 1)
        df['active_day_ratio'] = df['active_commit_days'] / (df['project_span_days'] + 1)
        df['lines_per_active_day'] = df['lines_added_total'] / (df['active_commit_days'] + 1)
        df['avg_lines_per_commit'] = df['lines_added_total'] / (df['num_commits'] + 1)
        df['burstiness'] = df['max_lines_in_one_commit'] / (df['lines_added_total'] + 1)
        df['weekend_night_intensity'] = (
            df['pct_commits_weekend'].fillna(0) + df['pct_commits_late_night'].fillna(0)
        ) * df['active_commit_days']

        # 0.0029 more RMSLE
        df['net_lines'] = df['lines_added_total'] - df['lines_deleted_total']
        df['rewrite_intensity'] = (
            df['lines_added_total'] + df['lines_deleted_total']
        ) / (df['lines_of_code'] + 1)
        df['non_first_commit_loc'] = df['lines_of_code'] * (
            1.0 - df['pct_code_in_first_commit'].fillna(0)
        )
        df['effective_human_lines'] = (
            df['lines_added_total']
            * (1.0 - df['pct_code_in_first_commit'].fillna(0))
            * (1.0 - df['pct_generic_commit_msgs'].fillna(0))
        )
        df['human_written_code_proxy'] = df['lines_added_total'] / (df['num_dependencies'] + 1)
        df['loc_per_file'] = df['lines_of_code'] / (df['num_source_files'] + 1)

        mapped_lang_loc = df['primary_language'].map(lang_loc_med).fillna(global_loc_med)
        mapped_lang_com = df['primary_language'].map(lang_com_med).fillna(global_com_med)
        mapped_cat_loc = df['project_category'].map(cat_loc_med).fillna(global_loc_med)

        df['loc_vs_lang_median'] = df['lines_of_code'] / (mapped_lang_loc + 1)
        df['commits_vs_lang_median'] = df['num_commits'] / (mapped_lang_com + 1)
        df['loc_vs_cat_median'] = df['lines_of_code'] / (mapped_cat_loc + 1)

        # 0.0073 more RMSLE
        df['total_media_files'] = (
            df['num_image_files'].fillna(0)
            + df['num_audio_files'].fillna(0)
            + df['num_3d_model_files'].fillna(0)
        )
        df['test_to_source_ratio'] = df['num_test_files'] / (df['num_source_files'] + 1)
        df['readme_to_loc_ratio'] = df['readme_word_count'] / (df['lines_of_code'] + 1)
        df['maintenance_activity'] = (
            df['num_issues'].fillna(0)
            + df['num_pull_requests'].fillna(0)
            + df['num_releases'].fillna(0)
        )

        # lowers RMSLE by 0.002
        for col in ['lines_of_code', 'lines_added_total', 'num_commits', 'stars', 'page_weight_kb']:
            df[f'log1p_{col}'] = np.log1p(df[col].clip(lower=0))

    return train, test

train_data = pd.read_csv("train.csv")
test_data = pd.read_csv("test.csv")

all_cols = [c for c in train_data.columns if c not in ['hours_spent', 'project_id', 'log_hours', 'hours_bucket']]

X_train = train_data[all_cols]
y_train = train_data["hours_spent"]
X_test = test_data[all_cols]
y_test = test_data["hours_spent"]

categorical_cols = [
    'commit_cadence', 'primary_language', 'framework', 'uses_game_engine',
    'has_tests', 'has_ci_config', 'has_dockerfile', 'has_backend',
    'has_database', 'has_custom_art', 'readme_has_install_instructions',
    'has_license', 'has_docs_folder', 'url_is_live', 'hosting_type',
    'is_mobile_responsive', 'has_custom_domain', 'project_category',
    'is_multiplayer', 'mentions_ai_api', 'is_clone_or_tutorial',
    'is_forked_from_template'
]
multi_cat_cols = ['commit_cadence', 'primary_language', 'framework', 'hosting_type', 'project_category'] # columns with string categories
binary_cat_cols = [c for c in categorical_cols if c not in multi_cat_cols] # true/false columns
# two special columns with string categories that increase in magnitude
prior_projects = ['author_prior_projects']
acc_years = ['author_account_age_years']
sample_tr, _ = add_features(X_train.iloc[:5], X_test.iloc[:5])
excluded_cols = set(categorical_cols + prior_projects + acc_years)
numerical_cols = [col for col in sample_tr.columns if col not in excluded_cols] # columns with numbers

# preprocessor for data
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
            cv=KFold(n_splits=10, shuffle=True, random_state=42)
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

SEEDS = [42, 2026, 777]
N_SPLITS = 10
y_bins = pd.qcut(np.log1p(y_train), q=15, labels=False, duplicates="drop")

# create empty variables, results will be averaged across all seeds
oof_xgb = np.zeros(len(X_train))
oof_lgb = np.zeros(len(X_train))
oof_hgb = np.zeros(len(X_train))
oof_ridge = np.zeros(len(X_train))

test_xgb = np.zeros(len(X_test))
test_lgb = np.zeros(len(X_test))
test_hgb = np.zeros(len(X_test))
test_ridge = np.zeros(len(X_test))

for seed in SEEDS:
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)

    seed_oof_xgb = np.zeros(len(X_train))
    seed_oof_lgb = np.zeros(len(X_train))
    seed_oof_hgb = np.zeros(len(X_train))
    seed_oof_ridge = np.zeros(len(X_train))

    for fold, (train_idx, val_idx) in tqdm(enumerate(skf.split(X_train, y_bins), 1), desc=f"Seed {seed}: "):
        X_tr_raw = X_train.iloc[train_idx]
        X_va_raw = X_train.iloc[val_idx]
        y_tr_log = np.log1p(y_train.iloc[train_idx])
        y_val_log = np.log1p(y_train.iloc[val_idx])

        # fold-specific group medians
        X_train_subset, X_val_subset = add_features(X_tr_raw, X_va_raw)
        _, X_test_subset = add_features(X_tr_raw, X_test)

        fold_prep = clone(preprocessor)
        fold_prep.set_params(multi__cv=KFold(n_splits=N_SPLITS, shuffle=True, random_state=seed))

        X_tr_proc = fold_prep.fit_transform(X_train_subset, y_tr_log)
        X_val_proc = fold_prep.transform(X_val_subset)
        X_test_proc = fold_prep.transform(X_test_subset)

        fold_prep = clone(preprocessor)
        # update TargetEncoder to match the outer seed, just in case
        fold_prep.set_params(multi__cv=KFold(n_splits=N_SPLITS, shuffle=True, random_state=seed))

        X_tr_proc = fold_prep.fit_transform(X_train_subset, y_tr_log)
        X_val_proc = fold_prep.transform(X_val_subset)
        X_test_proc = fold_prep.transform(X_test_subset)

        # xgboost model
        xgb = XGBRegressor(
            n_estimators=2500,
            learning_rate=0.02,
            max_depth=6,
            min_child_weight=15,
            subsample=0.7093830572339139,
            colsample_bytree=0.47095831546896155,
            reg_alpha=0.8140744605356925,
            reg_lambda=0.6914249573530974,
            gamma=0.07496789947467897,
            early_stopping_rounds=50,
            eval_metric="rmse",
            random_state=seed + fold,
            n_jobs=-1
        )
        xgb.fit(X_tr_proc, y_tr_log, eval_set=[(X_val_proc, y_val_log)], verbose=False)
        seed_oof_xgb[val_idx] = xgb.predict(X_val_proc)
        test_xgb += xgb.predict(X_test_proc) / (N_SPLITS * len(SEEDS))

        # lightgbm model
        lgb = LGBMRegressor(
            n_estimators=2500,
            learning_rate=0.02,
            num_leaves=37,
            max_depth=7,
            min_child_samples=10,
            subsample=0.6547188170267949,
            subsample_freq=1,
            colsample_bytree=0.5528289608785577,
            reg_alpha=0.09464400686024346,
            reg_lambda=0.6909427452748969,
            min_split_gain=0.15725257144563679,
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

        # hgb model
        hgb = HistGradientBoostingRegressor(
            max_iter=2500,
            learning_rate=0.02,
            max_leaf_nodes=37,
            max_depth=8,
            min_samples_leaf=18,
            l2_regularization=5.123709210267449,
            early_stopping=True,
            validation_fraction=None,
            n_iter_no_change=50,
            random_state=seed + fold,
            max_features=0.40849830537553133
        )
        hgb.fit(X_tr_proc, y_tr_log, X_val=X_val_proc, y_val=y_val_log)
        seed_oof_hgb[val_idx] = hgb.predict(X_val_proc)
        test_hgb += hgb.predict(X_test_proc) / (N_SPLITS * len(SEEDS))

        # ridgeCV model
        ridge_pipe = Pipeline([
            ('qt', QuantileTransformer(n_quantiles=min(500, len(X_tr_proc)), output_distribution='normal', random_state=seed)),
            ('scaler', StandardScaler()),
            ('ridge', RidgeCV(alphas=np.logspace(-1, 4, 30)))
        ])
        ridge_pipe.fit(X_tr_proc, y_tr_log)
        seed_oof_ridge[val_idx] = ridge_pipe.predict(X_val_proc)
        test_ridge += ridge_pipe.predict(X_test_proc) / (N_SPLITS * len(SEEDS))

    oof_xgb += seed_oof_xgb / len(SEEDS)
    oof_lgb += seed_oof_lgb / len(SEEDS)
    oof_hgb += seed_oof_hgb / len(SEEDS)
    oof_ridge += seed_oof_ridge / len(SEEDS)

    print(
        f"Seed {seed} OOF | "
        f"XGB: {root_mean_squared_log_error(y_train, np.expm1(seed_oof_xgb).clip(min=0)):.5f} | "
        f"LGB: {root_mean_squared_log_error(y_train, np.expm1(seed_oof_lgb).clip(min=0)):.5f} | "
        f"HGB: {root_mean_squared_log_error(y_train, np.expm1(seed_oof_hgb).clip(min=0)):.5f} | "
        f"Ridge: {root_mean_squared_log_error(y_train, np.expm1(seed_oof_ridge).clip(min=0)):.5f}"
    )

print("\n--- Multi-Seed Overall OOF RMSLE ---")
print(f"XGBoost : {root_mean_squared_log_error(y_train, np.expm1(oof_xgb).clip(min=0)):.5f}")
print(f"LightGBM: {root_mean_squared_log_error(y_train, np.expm1(oof_lgb).clip(min=0)):.5f}")
print(f"HGB     : {root_mean_squared_log_error(y_train, np.expm1(oof_hgb).clip(min=0)):.5f}")
print(f"Ridge   : {root_mean_squared_log_error(y_train, np.expm1(oof_ridge).clip(min=0)):.5f}")

# calculate weighting for model results
best_score = float("inf")
best_weights = (1.0, 0.0, 0.0, 0.0)

steps = np.linspace(0, 1, 51)
for w1 in steps:
    for w2 in steps:
        if w1 + w2 > 1.0:
            break
        for w3 in steps:
            if w1 + w2 + w3 > 1.0:
                break
            w4 = max(0.0, 1.0 - w1 - w2 - w3)
            blend_log = w1 * oof_xgb + w2 * oof_lgb + w3 * oof_hgb + w4 * oof_ridge
            score = root_mean_squared_log_error(y_train, np.expm1(blend_log).clip(min=y_train.min()))
            if score < best_score:
                best_score = score
                best_weights = (w1, w2, w3, w4)

w_xgb, w_lgb, w_hgb, w_ridge = best_weights
print(f"\nOptimal Weights - XGB: {w_xgb:.2f}, LGB: {w_lgb:.2f}, HGB: {w_hgb:.2f}, Ridge: {w_ridge:.2f}")
print(f"4-Model Ensemble OOF RMSLE: {best_score:.5f}")

# calculate test predictions
final_test_log = (
    w_xgb * test_xgb
    + w_lgb * test_lgb
    + w_hgb * test_hgb
    + w_ridge * test_ridge
)
preds = np.expm1(final_test_log).clip(min=y_train.min())
if y_test is not None:
    print(f"Test RMSLE: {root_mean_squared_log_error(y_test, preds):.5f}")