"""
Central configuration file for Data Collection Pipeline
Modify these paths to match your system setup
"""

import os
from pathlib import Path

# ===============================================================
# 🔧 MAIN CONFIGURATION - MODIFY THESE PATHS FOR YOUR SYSTEM
# ===============================================================

# Base directories
BASE_DIR = "/home/yuan"
RISK_DIR = f"{BASE_DIR}/Risk"
DATASET_DIR = f"{BASE_DIR}/Dataset"

# Input data paths
XML_SCENARIOS_DIR = f"{RISK_DIR}/collision"          # XML scenario files
JSON_SCENARIOS_DIR = f"{RISK_DIR}/json_scenarios"    # Converted JSON files

# Processing and output paths  
LOGS_DIR = f"{RISK_DIR}/logs_new"                    # Main processing directory
OUTPUT_DIR = f"{LOGS_DIR}"                           # Output directory
VLM_DATASET_DIR = f"{RISK_DIR}/qwen_finetune_888"    # VLM dataset output

# ===============================================================
# 🚀 PERFORMANCE SETTINGS
# ===============================================================

# Parallel processing
NUM_CPUS = 2                    # Number of CPU cores to use
MAX_WORKERS = NUM_CPUS          # Max parallel workers

# Memory management
ENABLE_GC_CLEANUP = True        # Enable garbage collection between scenarios
BATCH_SIZE = 100               # Process scenarios in batches (for large datasets)

# ===============================================================
# 📊 RISK ASSESSMENT PARAMETERS  
# ===============================================================

# Risk score thresholds (meters)
DISTANCE_THRESHOLDS = {
    'collision': 0.3,      # < 0.3m = Collision risk
    'extreme': 0.8,        # < 0.8m = Extreme risk  
    'high': 1.3,           # < 1.3m = High risk
    'medium': 3.0,         # < 3.0m = Medium risk
    'low': 5.0,            # < 5.0m = Low risk
    # > 5.0m = Negligible risk
}

# TTC thresholds (seconds)
TTC_THRESHOLDS = {
    'collision': 0.15,     # < 0.15s = Collision risk
    'extreme': 0.65,       # < 0.65s = Extreme risk
    'high': 1.15,          # < 1.15s = High risk  
    'medium': 3.0,         # < 3.0s = Medium risk
    'low': 5.0,            # < 5.0s = Low risk
    # > 5.0s = Negligible risk
}

# Vehicle dimensions (meters)
EGO_LENGTH = 4.508
EGO_WIDTH = 1.610

# ===============================================================
# 🎯 FILE NAMING CONVENTIONS
# ===============================================================

# Standard output filenames
OUTPUT_FILES = {
    'ego_trajectory': 'ego_trajectory_positions_with_lanelets.csv',
    'dynamic_obstacles': 'dynamic_obstacles_with_lanelets.csv', 
    'relative_metrics': 'relative_metrics.csv',
    'close_obstacles': 'close_dynamic_obstacles.csv',
    'close_metrics': 'close_relative_metrics.csv',
    'risk_scores': 'risk_scores_output_enhanced.json',
    'risk_scores_csv': 'risk_scores_close_relative_metrics_enhanced.csv',
    'risk_summary': 'risk_score_summary_enhanced.csv',
    'groundtruth': 'groundtruth.json',
    'sequential_groundtruth': 'sequential_groundtruth.json'
}

# ===============================================================
# 🔍 VALIDATION SETTINGS
# ===============================================================

# Data validation thresholds
VALIDATION = {
    'min_trajectory_points': 10,     # Minimum trajectory points per scenario
    'max_distance_threshold': 100,   # Maximum reasonable distance (m)
    'max_velocity_threshold': 50,    # Maximum reasonable velocity (m/s)
    'min_timestep_interval': 0.05,   # Minimum timestep interval (s)
    'max_timestep_interval': 0.2,    # Maximum timestep interval (s)
}

# ===============================================================
# 🎨 VISUALIZATION SETTINGS
# ===============================================================

VISUALIZATION = {
    'figure_size': (12, 8),
    'dpi': 100,
    'color_ego': '#FF0000',        # Red for ego vehicle
    'color_obstacle': '#0000FF',   # Blue for obstacles  
    'color_safe': '#00FF00',       # Green for safe areas
    'color_danger': '#FF0000',     # Red for danger areas
}

# ===============================================================
# 🛠️ UTILITY FUNCTIONS
# ===============================================================

def ensure_dir_exists(path):
    """Ensure directory exists, create if necessary"""
    Path(path).mkdir(parents=True, exist_ok=True)
    return path

def get_scenario_dirs():
    """Get list of all scenario directories"""
    if os.path.exists(LOGS_DIR):
        return [d for d in os.listdir(LOGS_DIR) 
                if os.path.isdir(os.path.join(LOGS_DIR, d))]
    return []

def validate_paths():
    """Validate that required directories exist"""
    required_dirs = [XML_SCENARIOS_DIR, LOGS_DIR]
    missing_dirs = [d for d in required_dirs if not os.path.exists(d)]
    
    if missing_dirs:
        print(f"⚠️  Missing required directories: {missing_dirs}")
        return False
    return True

def print_config():
    """Print current configuration"""
    print("📋 DATA COLLECTION PIPELINE CONFIGURATION")
    print("=" * 60)
    print(f"📁 XML Scenarios: {XML_SCENARIOS_DIR}")
    print(f"📁 Processing Dir: {LOGS_DIR}")
    print(f"📁 Output Dir: {OUTPUT_DIR}")
    print(f"📁 VLM Dataset: {VLM_DATASET_DIR}")
    print(f"🚀 CPU Cores: {NUM_CPUS}")
    print(f"💾 GC Cleanup: {ENABLE_GC_CLEANUP}")
    print(f"📊 Batch Size: {BATCH_SIZE}")
    print("=" * 60)

# Initialize directories
if __name__ == "__main__":
    print_config()
    if validate_paths():
        print("✅ Configuration validated successfully!")
        # Ensure output directories exist
        ensure_dir_exists(OUTPUT_DIR)
        ensure_dir_exists(VLM_DATASET_DIR)
        print("✅ Output directories created/verified!")
    else:
        print("❌ Configuration validation failed!")
