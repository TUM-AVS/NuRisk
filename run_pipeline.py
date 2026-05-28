#!/usr/bin/env python3
"""
Unified Pipeline Runner for Data Collection
Executes the complete risk assessment and VLM dataset creation pipeline

Usage:
    python run_pipeline.py --stage all                    # Run complete pipeline
    python run_pipeline.py --stage safety                 # Run only safety metrics
    python run_pipeline.py --stage risk                   # Run only risk calculation
    python run_pipeline.py --stage vml                    # Run only VLM dataset creation
    python run_pipeline.py --stage close                  # Run only close obstacle identification
"""

import os
import sys
import time
import argparse
import subprocess
from pathlib import Path

# Import our central configuration
from config import *

def run_command(command, stage_name, work_dir=None):
    """Execute a command with proper error handling and logging"""
    print(f"\n🚀 STARTING: {stage_name}")
    print(f"📂 Working Directory: {work_dir or os.getcwd()}")
    print(f"⚡ Command: {command}")
    print("=" * 60)
    
    start_time = time.time()
    
    try:
        # Change to working directory if specified
        original_dir = os.getcwd()
        if work_dir:
            os.chdir(work_dir)
        
        # Execute command
        result = subprocess.run(command, shell=True, check=True, 
                               capture_output=False, text=True)
        
        elapsed_time = time.time() - start_time
        print(f"\n✅ COMPLETED: {stage_name}")
        print(f"⏱️  Time: {elapsed_time:.1f} seconds")
        print("=" * 60)
        
        return True
        
    except subprocess.CalledProcessError as e:
        elapsed_time = time.time() - start_time
        print(f"\n❌ FAILED: {stage_name}")
        print(f"⏱️  Time: {elapsed_time:.1f} seconds")
        print(f"🚫 Error: {e}")
        print("=" * 60)
        return False
        
    except KeyboardInterrupt:
        print(f"\n🛑 INTERRUPTED: {stage_name}")
        print("User cancelled execution")
        return False
        
    finally:
        # Restore original directory
        if work_dir:
            os.chdir(original_dir)

def check_prerequisites():
    """Check if required directories and files exist"""
    print("🔍 CHECKING PREREQUISITES")
    print("=" * 60)
    
    # Check configuration
    if not validate_paths():
        print("❌ Configuration validation failed!")
        return False
    
    # Check Python packages
    required_packages = ['pandas', 'numpy', 'concurrent.futures']
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"✅ {package}: Available")
        except ImportError:
            missing_packages.append(package)
            print(f"❌ {package}: Missing")
    
    if missing_packages:
        print(f"\n❌ Missing packages: {missing_packages}")
        print("Install with: pip install " + " ".join(missing_packages))
        return False
    
    print("\n✅ All prerequisites satisfied!")
    return True

def run_safety_metrics():
    """Run safety metrics collection"""
    stage_dir = os.path.join(os.path.dirname(__file__), "Safety_metrics_collection")
    command = f"python safety_multi.py"
    return run_command(command, "Safety Metrics Collection", stage_dir)

def run_close_obstacle_identification():
    """Run close obstacle identification"""
    stage_dir = os.path.join(os.path.dirname(__file__), "CloesdID_identification")
    command = f"python extract_close_metrics_multi.py"
    return run_command(command, "Close Obstacle Identification", stage_dir)

def run_risk_calculation():
    """Run risk score calculation"""
    stage_dir = os.path.join(os.path.dirname(__file__), "Riskscore_calculation")
    command = f"python risk_score_calculator_multi_enhanced.py"
    return run_command(command, "Risk Score Calculation", stage_dir)

def run_vlm_dataset_creation():
    """Run VLM dataset creation pipeline"""
    stage_dir = os.path.join(os.path.dirname(__file__), "finetune_preprocess")
    
    # Run all VLM preprocessing steps in sequence
    stages = [
        ("python create_groundtruth_dataset.py", "Groundtruth Dataset Creation"),
        ("python prepare_sequential_dataset.py", "Sequential Dataset Preparation"),
        ("python create_sequential_groundtruth_dataset.py", "Sequential Groundtruth Creation"),
        ("python create_qwen_finetune_dataset.py", "Qwen Finetune Dataset Creation")
    ]
    
    for command, stage_name in stages:
        if not run_command(command, stage_name, stage_dir):
            return False
    
    return True

def run_complete_pipeline():
    """Run the complete pipeline in correct order"""
    print("🚀 STARTING COMPLETE PIPELINE")
    print("=" * 60)
    
    pipeline_start = time.time()
    
    # Define pipeline stages in correct order
    stages = [
        ("Safety Metrics Collection", run_safety_metrics),
        ("Close Obstacle Identification", run_close_obstacle_identification), 
        ("Risk Score Calculation", run_risk_calculation),
        ("VLM Dataset Creation", run_vlm_dataset_creation)
    ]
    
    completed_stages = []
    failed_stage = None
    
    for stage_name, stage_func in stages:
        print(f"\n📋 Pipeline Stage: {stage_name}")
        
        if stage_func():
            completed_stages.append(stage_name)
            print(f"✅ Stage completed: {stage_name}")
        else:
            failed_stage = stage_name
            print(f"❌ Stage failed: {stage_name}")
            break
    
    # Final summary
    total_time = time.time() - pipeline_start
    print(f"\n🎉 PIPELINE SUMMARY")
    print("=" * 60)
    print(f"⏱️  Total Time: {total_time/60:.1f} minutes")
    print(f"✅ Completed Stages: {len(completed_stages)}")
    
    for stage in completed_stages:
        print(f"   ✅ {stage}")
    
    if failed_stage:
        print(f"\n❌ Failed at: {failed_stage}")
        print(f"⚠️  Remaining stages not executed")
        return False
    else:
        print(f"\n🎉 ALL STAGES COMPLETED SUCCESSFULLY!")
        print(f"📁 Final VLM Dataset: {VLM_DATASET_DIR}/qwen_finetune_dataset.json")
        return True

def main():
    """Main execution function"""
    parser = argparse.ArgumentParser(description="Data Collection Pipeline Runner")
    parser.add_argument('--stage', choices=['all', 'safety', 'close', 'risk', 'vlm'], 
                       default='all', help='Pipeline stage to run')
    parser.add_argument('--check-only', action='store_true', 
                       help='Only check prerequisites, don\'t run pipeline')
    
    args = parser.parse_args()
    
    print("📊 DATA COLLECTION PIPELINE RUNNER")
    print_config()
    
    # Check prerequisites
    if not check_prerequisites():
        sys.exit(1)
    
    if args.check_only:
        print("✅ Prerequisites check completed!")
        sys.exit(0)
    
    # Ensure output directories exist
    ensure_dir_exists(OUTPUT_DIR)
    ensure_dir_exists(VLM_DATASET_DIR)
    
    # Run selected stage(s)
    success = False
    
    if args.stage == 'all':
        success = run_complete_pipeline()
    elif args.stage == 'safety':
        success = run_safety_metrics()
    elif args.stage == 'close':
        success = run_close_obstacle_identification()
    elif args.stage == 'risk':
        success = run_risk_calculation()
    elif args.stage == 'vlm':
        success = run_vlm_dataset_creation()
    
    # Exit with appropriate code
    if success:
        print("\n🎉 Pipeline execution completed successfully!")
        sys.exit(0)
    else:
        print("\n❌ Pipeline execution failed!")
        sys.exit(1)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n🛑 Pipeline interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n💥 Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
