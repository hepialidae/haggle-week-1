import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from xgboost import XGBRegressor
from sklearn.metrics import root_mean_squared_log_error
import numpy as np
from sklearn.preprocessing import TargetEncoder, OrdinalEncoder
from sklearn.model_selection import KFold
from sklearn.base import clone

model = XGBRegressor(
    n_estimators=2000,
    learning_rate=0.03,
    max_depth=5,
    min_child_weight=5,
    subsample=0.8,
    colsample_bytree=0.7,
    reg_alpha=1.0,
    reg_lambda=5.0,
    early_stopping_rounds=50,
    eval_metric="rmse",
    random_state=42,
    n_jobs=-1
)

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

categorical_cols = ['commit_cadence', 'primary_language', 'framework', 'uses_game_engine', 'has_tests', 'has_ci_config', 'has_dockerfile', 'has_backend', 'has_database', 'has_custom_art', 'readme_has_install_instructions', 'has_license', 'has_docs_folder', 'url_is_live', 'hosting_type', 'is_mobile_responsive', 'has_custom_domain', 'project_category', 'is_multiplayer', 'mentions_ai_api', 'is_clone_or_tutorial', 'is_forked_from_template']
prior_projects = ['author_prior_projects']
acc_years = ['author_account_age_years']
excluded_cols = set(categorical_cols + prior_projects + acc_years)
numerical_cols = [col for col in X_train.columns if col not in excluded_cols]

preprocessor = ColumnTransformer(
    transformers=[
        ('num', SimpleImputer(strategy='median'), numerical_cols),
        ('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', TargetEncoder(target_type="continuous", smooth="auto", 
                                     cv=KFold(n_splits=10, shuffle=True, random_state=42))
        )
        ]), categorical_cols),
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
oof_log_preds = np.zeros(len(X_train))
test_log_preds = np.zeros(len(X_test))

for fold, (train_idx, val_idx) in enumerate(kf.split(X_train, y_train), 1):
    X_train_subset, y_train_subset = X_train.iloc[train_idx], y_train.iloc[train_idx]
    X_val_subset, y_val_subset = X_train.iloc[val_idx], y_train.iloc[val_idx]

    # prevents data leakage
    fold_prep = clone(preprocessor)
    fold_model = clone(model)
    fold_model.set_params(random_state=42 + fold)

    # trains preprocessor, then processes X_val_subset
    X_val_proc = fold_prep.fit(X_train_subset, np.log1p(y_train_subset)).transform(X_val_subset)

    fold_pipeline = Pipeline(steps=[
        ('preprocessor', fold_prep),
        ('model', fold_model)
    ])

    fold_pipeline.fit(
        X_train_subset, np.log1p(y_train_subset), # a little edit to y_train_subset first
        model__eval_set=[(X_val_proc, np.log1p(y_val_subset))],
        model__verbose=False
    )

    oof_log_preds[val_idx] = fold_pipeline.predict(X_val_subset) # runs models on the validation subset in this fold
    test_log_preds += fold_pipeline.predict(X_test) / kf.n_splits # adds this fold's model's preds to test preds

    fold_rmsle = root_mean_squared_log_error(y_val_subset, np.expm1(oof_log_preds[val_idx]).clip(min=0))
    print(f"Fold {fold} RMSLE: {fold_rmsle:.5f} (best iteration: {fold_model.best_iteration})")

oof_preds = np.expm1(oof_log_preds).clip(min=0)
print(f"\nOverall OOF RMSLE: {root_mean_squared_log_error(y_train, oof_preds):.5f}")

preds = np.expm1(test_log_preds).clip(min=0)
# if y_test is not None:
#     print(f"Test RMSLE: {root_mean_squared_log_error(y_test, preds):.5f}")

predictions = pd.DataFrame({"hours_spent" : preds},
                            index=test_data.project_id)
predictions.to_csv("predictions.csv")