import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from xgboost import XGBRegressor
from sklearn.metrics import root_mean_squared_log_error
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import RidgeCV
import numpy as np
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, QuantileTransformer, StandardScaler

model = RidgeCV(alphas=np.logspace(-2, 4, 50))

train_data = pd.read_csv("train.csv")
test_data = pd.read_csv("test.csv")

all_cols = ['num_commits', 'active_commit_days', 'project_span_days',
       'commit_cadence', 'pct_commits_weekend', 'pct_commits_late_night',
       'lines_added_total', 'lines_deleted_total', 'churn_ratio',
       'median_lines_per_commit', 'max_lines_in_one_commit',
       'pct_code_in_first_commit', 'num_commit_authors',
       'avg_commit_msg_length', 'pct_generic_commit_msgs', 'num_branches',
       'num_merge_commits', 'lines_of_code', 'num_source_files',
       'num_directories', 'max_dir_depth', 'num_languages', 'primary_language',
       'pct_primary_language', 'num_dependencies', 'framework',
       'uses_game_engine', 'has_tests', 'num_test_files', 'has_ci_config',
       'has_dockerfile', 'has_backend', 'has_database', 'avg_file_length',
       'comment_line_ratio', 'num_image_files', 'num_audio_files',
       'num_3d_model_files', 'num_font_files', 'asset_size_mb',
       'has_custom_art', 'readme_word_count', 'readme_num_headings',
       'readme_num_images', 'readme_num_code_blocks',
       'readme_has_install_instructions', 'has_license', 'has_docs_folder',
       'url_is_live', 'hosting_type', 'page_weight_kb', 'num_js_files_loaded',
       'num_internal_pages', 'is_mobile_responsive', 'has_custom_domain',
       'load_time_ms', 'description_word_count', 'project_category',
       'is_multiplayer', 'mentions_ai_api', 'is_clone_or_tutorial', 'stars',
       'forks', 'num_issues', 'num_pull_requests', 'num_releases',
       'is_forked_from_template', 'author_prior_projects',
       'author_account_age_years']

x_train = train_data[all_cols]
y_train = train_data["hours_spent"]
x_test = test_data[all_cols]
y_test = test_data["hours_spent"]

categorical_cols = ['commit_cadence', 'primary_language', 'framework', 'uses_game_engine', 'has_tests', 'has_ci_config', 'has_dockerfile', 'has_backend', 'has_database', 'has_custom_art', 'readme_has_install_instructions', 'has_license', 'has_docs_folder', 'url_is_live', 'hosting_type', 'is_mobile_responsive', 'has_custom_domain', 'project_category', 'is_multiplayer', 'mentions_ai_api', 'is_clone_or_tutorial', 'is_forked_from_template']
prior_projects = ['author_prior_projects']
acc_years = ['author_account_age_years']
excluded_cols = set(categorical_cols + prior_projects + acc_years)
numerical_cols = [col for col in x_train.columns if col not in excluded_cols]

# Preprocessing for numerical data
numerical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant')),
    ('transformer', QuantileTransformer(n_quantiles=900, output_distribution="normal"))
])

# Preprocessing for categorical data
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

prior_projects_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('ordinal', OrdinalEncoder(categories=[["0", "1-2", "3-5", "6+"]])),
    ('scaler', StandardScaler())
])

acc_years_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('ordinal', OrdinalEncoder(categories=[["<1", "1-2", "3-5", "6+"]])),
    ('scaler', StandardScaler())
])

# Bundle preprocessing for numerical and categorical data
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, numerical_cols),
        ('cat', categorical_transformer, categorical_cols),
        ('pp', prior_projects_transformer, prior_projects),
        ('ay', acc_years_transformer, acc_years)
    ])

# Bundle preprocessing and modeling code in a pipeline
my_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                              ('model', model)
                             ])

ridge_cv_with_trans_target = TransformedTargetRegressor(
    regressor=my_pipeline, func=np.log1p, inverse_func=np.expm1, 
).fit(x_train, y_train)

preds = ridge_cv_with_trans_target.predict(x_test).clip(min=0)

print("Error: " + str(root_mean_squared_log_error(y_test, preds)))

# predictions = pd.DataFrame({"hours_spent" : preds},
#                             index=test_data.project_id)
# predictions.to_csv("predictions.csv")