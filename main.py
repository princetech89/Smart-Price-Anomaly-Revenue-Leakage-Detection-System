# main.py
# MASTER ORCHESTRATION FILE

import sys
import os
import builtins


# ---------------------------------------
# ENSURE PROJECT ROOT IS IN PYTHON PATH
# ---------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

# =======================================
# STEP 1: DATA GENERATION
# =======================================
from src.data_generation.generate_synthetic_retail_data import retail_data

# 🔥 REGISTER IMMEDIATELY
builtins.retail_data = retail_data

# =======================================
# STEP 2: FEATURE ENGINEERING (BATCH)
# =======================================
from src.feature_engineering.engineer_features import feature_df

# 🔥 REGISTER IMMEDIATELY
builtins.feature_df = feature_df

# =======================================
# STEP 2.1: FEATURE ENGINEERING (API HELPERS)
# 🔑 IMPORTANT: LOAD BEFORE APIs
# =======================================
from src.feature_engineering.api_feature_engineering_module import (
    engineer_features_single_record,
    engineer_features_batch,
    get_anomaly_detection_features,
)

# =======================================
# STEP 3: MODEL TRAINING
# =======================================
from src.models.isolation_forest_detection import (
    isolation_forest,
    iso_scaler,
    isolation_scores,
    isolation_results,
)

# 🔥 REGISTER IMMEDIATELY
builtins.isolation_forest = isolation_forest
builtins.iso_scaler = iso_scaler
builtins.isolation_scores = isolation_scores
builtins.isolation_results = isolation_results

from src.models.zscore_baseline_detection import zscore_results

# 🔥 REGISTER IMMEDIATELY
builtins.zscore_results = zscore_results

# =======================================
# STEP 4: ENSEMBLE + RISK
# =======================================
from src.ensemble_risk.risk_classification_and_impact import combined_results

# 🔥 REGISTER IMMEDIATELY
builtins.combined_results = combined_results

# =======================================
# STEP 5: VALIDATION
# =======================================
from src.validation.temporal_validation_and_metrics import *

# =======================================
# STEP 6: APIs
# =======================================
from src.api.api_detect_price_anomaly import *
from src.api.api_batch_scan import *
from src.api.api_business_rules_engine import *
from src.api.api_dashboard_metrics import *
from src.api.web_app_backend_api_data import *

# ------------------------------------------------------------------
# 🔥🔥🔥 CRITICAL FIX: SHARE BACKEND DATA WITH FRONTEND
# ------------------------------------------------------------------
builtins.dashboard_kpis = dashboard_kpis
builtins.daily_trends_json = daily_trends_json
builtins.top_products_json = top_products_json
builtins.risk_distribution_json = risk_distribution_json
builtins.anomaly_explorer_json = anomaly_explorer_json
builtins.anomaly_details_lookup = anomaly_details_lookup
builtins.model_performance = model_performance

# =======================================
# STEP 7: WORKFLOWS
# =======================================
from src.workflows.daily_monitoring_workflow import *

# =======================================
# STEP 8: VISUALIZATION
# =======================================
from src.visualization.visualize_dataset_analysis import *
from src.visualization.comprehensive_dashboard_visualizations import *

# =======================================
# STEP 9: FRONTEND SIMULATION
# =======================================
from src.frontend.web_app_frontend import *

print("\n✅ FULL REVENUE LEAKAGE PLATFORM RUN SUCCESSFULLY")
