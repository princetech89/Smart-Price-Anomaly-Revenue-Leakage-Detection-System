mkdir -p config
touch config/layer.yaml
touch config/canvas.yaml

# ---------------- DATA ----------------
mkdir -p data/raw
mkdir -p data/processed
mkdir -p data/generated

# ---------------- MODELS ----------------
mkdir -p models
touch models/isolation_forest.pkl
touch models/scaler.pkl

# ---------------- SRC ROOT ----------------
mkdir -p src
touch src/__init__.py

# ---------------- DATA GENERATION ----------------
mkdir -p src/data_generation
touch src/data_generation/__init__.py
touch src/data_generation/generate_synthetic_retail_data.py

# ---------------- FEATURE ENGINEERING ----------------
mkdir -p src/feature_engineering
touch src/feature_engineering/__init__.py
touch src/feature_engineering/engineer_features.py
touch src/feature_engineering/api_feature_engineering_module.py

# ---------------- MODELS (ML) ----------------
mkdir -p src/models
touch src/models/__init__.py
touch src/models/isolation_forest_detection.py
touch src/models/zscore_baseline_detection.py

# ---------------- ENSEMBLE RISK ----------------
mkdir -p src/ensemble_risk
touch src/ensemble_risk/__init__.py
touch src/ensemble_risk/risk_classification_and_impact.py

# ---------------- VALIDATION ----------------
mkdir -p src/validation
touch src/validation/__init__.py
touch src/validation/temporal_validation_and_metrics.py

# ---------------- API ----------------
mkdir -p src/api
touch src/api/__init__.py
touch src/api/api_detect_price_anomaly.py
touch src/api/api_batch_scan.py
touch src/api/api_business_rules_engine.py
touch src/api/api_dashboard_metrics.py
touch src/api/web_app_backend_api_data.py

# ---------------- WORKFLOWS ----------------
mkdir -p src/workflows
touch src/workflows/__init__.py
touch src/workflows/daily_monitoring_workflow.py

# ---------------- VISUALIZATION ----------------
mkdir -p src/visualization
touch src/visualization/__init__.py
touch src/visualization/visualize_dataset_analysis.py
touch src/visualization/comprehensive_dashboard_visualizations.py

# ---------------- FRONTEND ----------------
mkdir -p src/frontend
touch src/frontend/__init__.py
touch src/frontend/web_app_frontend.py

# ---------------- ROOT FILES ----------------
touch main.py
touch requirements.txt

echo "Project structure created successfully."