import optuna
import pandas as pd
import numpy as np
from sklearn.metrics import root_mean_squared_log_error
from xgboost import XGBRegressor
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.preprocessing import TargetEncoder, OrdinalEncoder, OneHotEncoder
from sklearn.model_selection import KFold
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from sklearn.ensemble import HistGradientBoostingRegressor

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

        for col in ['lines_of_code', 'lines_added_total', 'num_commits', 'stars', 'page_weight_kb']:
            df[f'log1p_{col}'] = np.log1p(df[col].clip(lower=0))

    return train, test

train_data = pd.read_csv("train.csv")
test_data = pd.read_csv("test.csv")
train_data, test_data = add_features(train_data, test_data)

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

# shut up optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

# precompute and cache preprocessed fold matrices
cached_folds = []
for fold, (train_idx, val_idx) in enumerate(kf.split(X_train, y_train), 1):
    X_tr = X_train.iloc[train_idx]
    y_tr_log = np.log1p(y_train.iloc[train_idx])
    X_va = X_train.iloc[val_idx]
    y_va_log = np.log1p(y_train.iloc[val_idx])

    prep = clone(preprocessor)
    X_tr_p = prep.fit_transform(X_tr, y_tr_log)
    X_va_p = prep.transform(X_va)

    cached_folds.append((fold, val_idx, X_tr_p, y_tr_log, X_va_p, y_va_log))

def objective_xgb(trial):
    params = {
        "n_estimators": 3000,
        "learning_rate": 0.02,
        "max_depth": trial.suggest_int("max_depth", 3, 6),
        "min_child_weight": trial.suggest_int("min_child_weight", 2, 25),
        "subsample": trial.suggest_float("subsample", 0.6, 0.95),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 0.85),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-2, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 25.0, log=True),
        "gamma": trial.suggest_float("gamma", 0.0, 0.5),
        "early_stopping_rounds": 50,
        "eval_metric": "rmse",
        "n_jobs": -1,
    }

    oof = np.zeros(len(X_train))
    for fold, (train_idx, val_idx) in enumerate(kf.split(X_train, y_train), 1):
        # reuse pre-computed fold matrices if cached for speed
        X_tr, y_tr = X_train.iloc[train_idx], np.log1p(y_train.iloc[train_idx])
        X_va, y_va = X_train.iloc[val_idx], np.log1p(y_train.iloc[val_idx])

        prep = clone(preprocessor)
        X_tr_p = prep.fit_transform(X_tr, y_tr)
        X_va_p = prep.transform(X_va)

        model = XGBRegressor(**params, random_state=42 + fold)
        model.fit(X_tr_p, y_tr, eval_set=[(X_va_p, y_va)], verbose=False)
        oof[val_idx] = model.predict(X_va_p)

    return root_mean_squared_log_error(y_train, np.expm1(oof).clip(min=0))

study = optuna.create_study(direction="minimize")
study.optimize(objective_xgb, n_trials=40)
print("Best XGB OOF RMSLE:", study.best_value)
print("Best Params:", study.best_params)

def objective_lgb(trial):
    params = {
        "n_estimators": 3000,
        "learning_rate": 0.02,
        "num_leaves": trial.suggest_int("num_leaves", 7, 45),
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 60),
        "subsample": trial.suggest_float("subsample", 0.6, 0.95),
        "subsample_freq": 1,
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 0.85),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-2, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 25.0, log=True),
        "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 0.3),
        "n_jobs": -1,
        "verbose": -1,
    }

    oof = np.zeros(len(X_train))
    for fold, val_idx, X_tr_p, y_tr_log, X_va_p, y_va_log in cached_folds:
        model = LGBMRegressor(**params, random_state=42 + fold)
        model.fit(
            X_tr_p, y_tr_log,
            eval_X=X_va_p, eval_y=y_va_log,
            callbacks=[early_stopping(50, verbose=False), log_evaluation(0)]
        )
        oof[val_idx] = model.predict(X_va_p)

    return root_mean_squared_log_error(y_train, np.expm1(oof).clip(min=0))

study_lgb = optuna.create_study(direction="minimize")
study_lgb.optimize(objective_lgb, n_trials=40)
print("Best LGB OOF RMSLE:", study_lgb.best_value)
print("Best LGB Params:", study_lgb.best_params)

def objective_hgb(trial):
    params = {
        "max_iter": 3000,
        "learning_rate": 0.02,
        "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 7, 45),
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 60),
        "max_features": trial.suggest_float("max_features", 0.4, 0.9),
        "l2_regularization": trial.suggest_float("l2_regularization", 0.5, 25.0, log=True),
        "early_stopping": True,
        "validation_fraction": 0.1,
        "n_iter_no_change": 50,
    }

    oof = np.zeros(len(X_train))
    for fold, val_idx, X_tr_p, y_tr_log, X_va_p, y_va_log in cached_folds:
        model = HistGradientBoostingRegressor(**params, random_state=42 + fold)
        model.fit(X_tr_p, y_tr_log)
        oof[val_idx] = model.predict(X_va_p)

    return root_mean_squared_log_error(y_train, np.expm1(oof).clip(min=0))

study_hgb = optuna.create_study(direction="minimize")
study_hgb.optimize(objective_hgb, n_trials=40)
print("Best HGB OOF RMSLE:", study_hgb.best_value)
print("Best HGB Params:", study_hgb.best_params)