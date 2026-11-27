import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from xgboost import XGBRegressor
from sklearn.metrics import root_mean_squared_log_error
from sklearn.base import clone
from sklearn.preprocessing import TargetEncoder, OrdinalEncoder, OneHotEncoder
from sklearn.model_selection import KFold
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor

def add_features(df):
    df = df.copy()
    df['commits_per_active_day'] = df['num_commits'] / (df['active_commit_days'] + 1)
    df['active_day_ratio'] = df['active_commit_days'] / (df['project_span_days'] + 1)
    df['lines_per_active_day'] = df['lines_added_total'] / (df['active_commit_days'] + 1)
    
    df['net_lines'] = df['lines_added_total'] - df['lines_deleted_total']
    df['non_first_commit_loc'] = df['lines_of_code'] * (1.0 - df['pct_code_in_first_commit'].fillna(0))
    df['loc_per_file'] = df['lines_of_code'] / (df['num_source_files'] + 1)
    
    df['total_media_files'] = (
        df['num_image_files'].fillna(0) + 
        df['num_audio_files'].fillna(0) + 
        df['num_3d_model_files'].fillna(0)
    )
    df['test_to_source_ratio'] = df['num_test_files'] / (df['num_source_files'] + 1)
    return df

train_data = add_features(pd.read_csv("train.csv"))
test_data = add_features(pd.read_csv("test.csv"))

all_cols = [c for c in train_data.columns if c not in ['hours_spent', 'project_id', 'log_hours', 'hours_bucket']]

X_train = train_data[all_cols]
y_train = train_data["hours_spent"]
X_test = test_data[all_cols]
# y_test = test_data["hours_spent"]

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
excluded_cols = set(categorical_cols + prior_projects + acc_years)
numerical_cols = [col for col in X_train.columns if col not in excluded_cols]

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

kf = KFold(n_splits=10, shuffle=True, random_state=42)

# creates "empty" oof and test preds first
oof_xgb = np.zeros(len(X_train))
oof_lgb = np.zeros(len(X_train))
oof_hgb = np.zeros(len(X_train))

test_xgb = np.zeros(len(X_test))
test_lgb = np.zeros(len(X_test))
test_hgb = np.zeros(len(X_test))

for fold, (train_idx, val_idx) in enumerate(kf.split(X_train, y_train), 1):
    X_train_subset, y_train_subset = X_train.iloc[train_idx], y_train.iloc[train_idx]
    X_val_subset, y_val_subset = X_train.iloc[val_idx], y_train.iloc[val_idx]

    y_tr_log = np.log1p(y_train_subset)
    y_val_log = np.log1p(y_val_subset)

    fold_prep = clone(preprocessor)
    X_tr_proc = fold_prep.fit_transform(X_train_subset, y_tr_log)
    X_val_proc = fold_prep.transform(X_val_subset)
    X_test_proc = fold_prep.transform(X_test)

    # xgboost model
    xgb = XGBRegressor(
        n_estimators=2500,
        learning_rate=0.03,
        max_depth=6,
        min_child_weight=10,
        subsample=0.7044451261223164,
        colsample_bytree=0.5966864800913498,
        reg_alpha=1.5731152675025417,
        reg_lambda=3.187100422401212,
        gamma=0.32392812116706515,
        early_stopping_rounds=50,
        eval_metric="rmse",
        random_state=42 + fold,
        n_jobs=-1
    )
    xgb.fit(X_tr_proc, y_tr_log, eval_set=[(X_val_proc, y_val_log)], verbose=False)
    oof_xgb[val_idx] = xgb.predict(X_val_proc)
    test_xgb += xgb.predict(X_test_proc) / kf.n_splits

    # lightgbm model
    lgb = LGBMRegressor(
        n_estimators=2500,
        learning_rate=0.03,
        num_leaves=34,
        max_depth=8,
        min_child_samples=15,
        subsample=0.7345974726252293,
        subsample_freq=1,
        colsample_bytree=0.6380294987468372,
        reg_alpha=0.8048789579299498,
        reg_lambda=0.7040111764449503,
        min_split_gain=0.003861879366506991,
        random_state=42 + fold,
        n_jobs=-1,
        verbose=-1
    )
    lgb.fit(
        X_tr_proc, y_tr_log,
        eval_X=X_val_proc, eval_y=y_val_log,
        callbacks=[early_stopping(50, verbose=False), log_evaluation(0)]
    )
    oof_lgb[val_idx] = lgb.predict(X_val_proc)
    test_lgb += lgb.predict(X_test_proc) / kf.n_splits

    # hgb model
    hgb = HistGradientBoostingRegressor(
        max_iter=2000,
        learning_rate=0.03,
        max_leaf_nodes=34,
        max_depth=8,
        min_samples_leaf=60,
        l2_regularization=14.096697905345273,
        early_stopping=True,
        validation_fraction=0.1,  # uses n_iter_no_change on training or pass custom val
        n_iter_no_change=50,
        random_state=42 + fold,
        max_features=0.6234229685371419
    )
    hgb.fit(X_tr_proc, y_tr_log)
    oof_hgb[val_idx] = hgb.predict(X_val_proc)
    test_hgb += hgb.predict(X_test_proc) / kf.n_splits

    print(
        f"Fold {fold} | "
        f"XGB: {root_mean_squared_log_error(y_val_subset, np.expm1(oof_xgb[val_idx]).clip(min=0)):.5f} | "
        f"LGB: {root_mean_squared_log_error(y_val_subset, np.expm1(oof_lgb[val_idx]).clip(min=0)):.5f} | "
        f"HGB: {root_mean_squared_log_error(y_val_subset, np.expm1(oof_hgb[val_idx]).clip(min=0)):.5f}"
    )

print("\n--- Overall OOF RMSLE ---")
print(f"XGBoost : {root_mean_squared_log_error(y_train, np.expm1(oof_xgb).clip(min=0)):.5f}")
print(f"LightGBM: {root_mean_squared_log_error(y_train, np.expm1(oof_lgb).clip(min=0)):.5f}")
print(f"HGB: {root_mean_squared_log_error(y_train, np.expm1(oof_hgb).clip(min=0)):.5f}")

best_score = float("inf")
best_weights = (1.0, 0.0, 0.0)

for w1 in np.linspace(0, 1, 51):
    for w2 in np.linspace(0, 1 - w1, 51):
        w3 = max(0.0, 1.0 - w1 - w2)
        blend_log = w1 * oof_xgb + w2 * oof_lgb + w3 * oof_hgb
        score = root_mean_squared_log_error(y_train, np.expm1(blend_log).clip(min=0))
        if score < best_score:
            best_score = score
            best_weights = (w1, w2, w3)

w_xgb, w_lgb, w_hgb = best_weights
print(f"\nOptimal Weights -> XGB: {w_xgb:.2f}, LGB: {w_lgb:.2f}, HGB: {w_hgb:.2f}")
print(f"Ensemble OOF RMSLE: {best_score:.5f}")

# calcualate final test preds
final_test_log = w_xgb * test_xgb + w_lgb * test_lgb + w_hgb * test_hgb
preds = np.expm1(final_test_log).clip(min=0)
# if y_test is not None:
#     print(f"Test RMSLE: {root_mean_squared_log_error(y_test, preds):.5f}")

predictions = pd.DataFrame({"hours_spent" : preds},
                            index=test_data.project_id)
predictions.to_csv("predictions.csv")