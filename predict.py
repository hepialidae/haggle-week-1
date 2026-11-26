import pandas as pd
from sklearn.tree import DecisionTreeRegressor

train_data = pd.read_csv("train.csv", index_col="project_id")
X = train_data[['num_commits', 'active_commit_days', 'project_span_days',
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
       'author_account_age_years']]
y = train_data["hours_spent"]

model = DecisionTreeRegressor(random_state=42)
model.fit(X, y)
print(model.predict(X.head()))