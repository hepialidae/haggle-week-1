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
from sklearn.model_selection import KFold, StratifiedKFold
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import PolynomialFeatures, PowerTransformer, QuantileTransformer, RobustScaler, StandardScaler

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

# Register engineered feature column names without leaking full dataset stats
sample_tr, _ = add_features(X_train.iloc[:5], X_test.iloc[:5])
excluded_cols = set(categorical_cols + prior_projects + acc_years)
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

y_bins = pd.qcut(np.log1p(y_train), q=15, labels=False, duplicates="drop")
skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

optuna.logging.set_verbosity(optuna.logging.WARNING)

# Precompute and cache leak-free StratifiedKFold matrices once
cached_folds = []
for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_bins), 1):
    X_tr_raw = X_train.iloc[train_idx]
    X_va_raw = X_train.iloc[val_idx]
    y_tr_log = np.log1p(y_train.iloc[train_idx])
    y_va_log = np.log1p(y_train.iloc[val_idx])

    X_tr_fe, X_va_fe = add_features(X_tr_raw, X_va_raw)
    prep = clone(preprocessor)
    X_tr_p = prep.fit_transform(X_tr_fe, y_tr_log)
    X_va_p = prep.transform(X_va_fe)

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
    for fold, val_idx, X_tr_p, y_tr_log, X_va_p, y_va_log in cached_folds:
        model = XGBRegressor(**params, random_state=42 + fold)
        model.fit(X_tr_p, y_tr_log, eval_set=[(X_va_p, y_va_log)], verbose=False)
        oof[val_idx] = model.predict(X_va_p)

    return root_mean_squared_log_error(y_train, np.expm1(oof).clip(min=y_train.min()))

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

    return root_mean_squared_log_error(y_train, np.expm1(oof).clip(min=y_train.min()))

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
        "validation_fraction": None,
        "n_iter_no_change": 50,
    }

    oof = np.zeros(len(X_train))
    for fold, val_idx, X_tr_p, y_tr_log, X_va_p, y_va_log in cached_folds:
        model = HistGradientBoostingRegressor(**params, random_state=42 + fold)
        model.fit(X_tr_p, y_tr_log, X_val=X_va_p, y_val=y_va_log)
        oof[val_idx] = model.predict(X_va_p)

    return root_mean_squared_log_error(y_train, np.expm1(oof).clip(min=y_train.min()))

study_hgb = optuna.create_study(direction="minimize")
study_hgb.optimize(objective_hgb, n_trials=40)
print("Best HGB OOF RMSLE:", study_hgb.best_value)
print("Best HGB Params:", study_hgb.best_params)

def objective_ridge(trial):
    scaler_type = trial.suggest_categorical("scaler_type", ["quantile_normal", "quantile_uniform", "power", "robust"])
    use_poly = trial.suggest_categorical("use_poly", [False, True])
    alpha_min = trial.suggest_float("alpha_min", 1e-3, 1.0, log=True)
    alpha_max = trial.suggest_float("alpha_max", 10.0, 1e5, log=True)
    fit_intercept = trial.suggest_categorical("fit_intercept", [True, False])

    # Build the preprocessing steps for the linear pipeline
    steps = []
    if scaler_type == "quantile_normal":
        n_quantiles = trial.suggest_int("n_quantiles", 50, 1000)
        steps.append(("norm", QuantileTransformer(n_quantiles=n_quantiles, output_distribution="normal", random_state=42)))
    elif scaler_type == "quantile_uniform":
        n_quantiles = trial.suggest_int("n_quantiles", 50, 1000)
        steps.append(("norm", QuantileTransformer(n_quantiles=n_quantiles, output_distribution="uniform", random_state=42)))
    elif scaler_type == "power":
        steps.append(("norm", PowerTransformer(method="yeo-johnson")))
    elif scaler_type == "robust":
        steps.append(("norm", RobustScaler()))

    steps.append(("scaler", StandardScaler()))

    if use_poly:
        steps.append(("poly", PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)))
        steps.append(("post_scaler", StandardScaler()))

    steps.append(("ridge", RidgeCV(alphas=np.logspace(np.log10(alpha_min), np.log10(alpha_max), 50), fit_intercept=fit_intercept)))

    oof = np.zeros(len(X_train))
    for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_bins), 1):
        X_tr_raw = X_train.iloc[train_idx]
        X_va_raw = X_train.iloc[val_idx]
        y_tr = np.log1p(y_train.iloc[train_idx])

        # Compute fold-specific engineered features & preprocessor without leakage
        X_tr_fe, X_va_fe = add_features(X_tr_raw, X_va_raw)
        prep = clone(preprocessor)
        X_tr_p = prep.fit_transform(X_tr_fe, y_tr)
        X_va_p = prep.transform(X_va_fe)

        # Cap n_quantiles to training fold row count to avoid scikit-learn warnings
        model = Pipeline(clone(steps))
        if scaler_type.startswith("quantile"):
            model.set_params(norm__n_quantiles=min(model.named_steps["norm"].n_quantiles, len(X_tr_p)))

        model.fit(X_tr_p, y_tr)
        oof[val_idx] = model.predict(X_va_p)

    return root_mean_squared_log_error(y_train, np.expm1(oof).clip(min=y_train.min()))

study_ridge = optuna.create_study(direction="minimize")
study_ridge.optimize(objective_ridge, n_trials=40)
print("Best Ridge OOF RMSLE:", study_ridge.best_value)
print("Best Ridge Params:", study_ridge.best_params)