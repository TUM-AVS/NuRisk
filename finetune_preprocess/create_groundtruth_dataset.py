"""
Create comprehensive ground truth dataset linking images with risk assessments
Combines resampled images from logs_2 with their corresponding risk scores

Location: Data_collection/finetune_preprocess/
"""

import os
import json
import glob
import re
from pathlib import Path

# ===============================================================
# 🔧 CONFIGURATION
# ===============================================================
# Input and output paths
LOGS_DIR = "/home/yuan/Risk/logs_new"  # <-- CHANGE THIS PATH TO YOUR LOGS DIRECTORY
# ===============================================================

def get_image_timestep(image_path):
    """Extract timestep from image filename"""
    filename = os.path.basename(image_path)
    # Extract number after last underscore and before .png
    # e.g., ARG_Carcarana-1_8_T-1_4.png -> timestep 4
    parts = filename.replace('.png', '').split('_')
    try:
        timestep = int(parts[-1])
        return timestep
    except:
        return None

def get_sequential4_timesteps(image_path):
    """Extract timesteps from sequential4 image filename"""
    filename = os.path.basename(image_path)
    # Extract timestep range from sequential4 filename
    # e.g., ARG_Carcarana-1_8_T-1_seq4_3-18.png -> timesteps [3, 4, 5, 6]
    match = re.search(r'seq4_(\d+)-(\d+)', filename)
    if match:
        start_timestep = int(match.group(1))
        end_timestep = int(match.group(2))
        # Return list of 4 consecutive timesteps
        return list(range(start_timestep, start_timestep + 4))
    return None

def load_risk_scores(scenario_path):
    """Load risk scores for a scenario"""
    # Try enhanced version first, fall back to basic version
    enhanced_file = os.path.join(scenario_path, "risk_scores_output_enhanced.json")
    basic_file = os.path.join(scenario_path, "risk_scores_output.json")
    
    if os.path.exists(enhanced_file):
        print(f"   📋 Using enhanced risk scores with explanations")
        with open(enhanced_file, 'r') as f:
            return json.load(f)
    elif os.path.exists(basic_file):
        print(f"   📋 Using basic risk scores (no explanations)")
        with open(basic_file, 'r') as f:
            return json.load(f)
    else:
        return None

def find_matching_risk_data(risk_data, timestep):
    """Find risk data for a specific timestep"""
    # Convert timestep to time format used in JSON
    time_seconds = timestep * 0.1
    # Round to 1 decimal place to avoid floating-point precision issues
    time_seconds = round(time_seconds, 1)
    time_key = f"At {time_seconds} seconds"
    
    return risk_data.get(time_key, None)

def create_image_groundtruth_entry(image_path, risk_data_entry, scenario_name, is_sequential4=False, timesteps=None):
    """Create a ground truth entry for a single image or sequential4 image"""
    
    filename = os.path.basename(image_path)
    
    if is_sequential4 and timesteps:
        # For sequential4 images, use the middle timestep as reference
        reference_timestep = timesteps[1]  # Use second timestep (index 1) as reference
        time_seconds = reference_timestep * 0.1
        timestep_range = f"{timesteps[0]}-{timesteps[-1]}"
    else:
        # For single images
        reference_timestep = get_image_timestep(image_path)
        time_seconds = reference_timestep * 0.1
        timestep_range = str(reference_timestep)
    
    # Create relative path from project root (since we're in Data_collection/finetune_preprocess/ folder)
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    relative_image_path = os.path.relpath(image_path, project_root)
    
    entry = {
        "image": relative_image_path,
        "scenario": scenario_name,
        "timestep": timestep_range,
        "time_seconds": time_seconds,
        "agents": []
    }
    
    # Add metadata
    entry["metadata"] = {
        "original_filename": filename,
        "absolute_path": image_path,
        "total_agents": len(risk_data_entry) if risk_data_entry else 0,
        "data_source": "resampled_2hz",
        "image_type": "sequential4" if is_sequential4 else "single"
    }
    
    # Process each agent/obstacle
    if risk_data_entry:
        for agent_id, agent_data in risk_data_entry.items():
            agent_entry = {
                "agent_id": agent_id,
                "position": {
                    "relative_direction": agent_data.get("Relative Direction", "Unknown"),
                    "distance_to_collision": agent_data.get("Distance to Collision", {}),
                    "time_to_collision": agent_data.get("Time to Collision", {})
                },
                "risk_assessment": {
                    "overall_risk_score": agent_data.get("Risk Analysis", {}).get("Overall Risk Score", -1),
                    "risk_level": agent_data.get("Risk Analysis", {}).get("Risk Level", "Unknown"),
                    "distance_risk_scores": agent_data.get("Risk Analysis", {}).get("Distance Risk Scores", {}),
                    "ttc_risk_scores": agent_data.get("Risk Analysis", {}).get("TTC Risk Scores", {}),
                    "dominant_weight": agent_data.get("Risk Analysis", {}).get("Weighting Logic", {}).get("Weight", 0.0)
                },
                "motion": {
                    "description": agent_data.get("Motion Description", "Unknown"),
                    "relative_velocity": agent_data.get("Relative Velocity", {}),
                    "relative_acceleration": agent_data.get("Relative Acceleration", {})
                }
            }
            
            # Add detailed explanations if available (from enhanced version)
            risk_analysis = agent_data.get("Risk Analysis", {})
            if "Weighting Logic" in risk_analysis or "Distance Risk Scores" in risk_analysis:
                explanations = {}
                
                # Extract weighting logic explanation
                if "Weighting Logic" in risk_analysis:
                    weighting = risk_analysis["Weighting Logic"]
                    explanations["dominant_weight_explanation"] = weighting.get("Explanation", "")
                
                # Extract distance risk explanations
                if "Distance Risk Scores" in risk_analysis:
                    distance_scores = risk_analysis["Distance Risk Scores"]
                    if "Longitudinal" in distance_scores and "Explanation" in distance_scores["Longitudinal"]:
                        explanations["longitudinal_distance_explanation"] = distance_scores["Longitudinal"]["Explanation"]
                    if "Lateral" in distance_scores and "Explanation" in distance_scores["Lateral"]:
                        explanations["lateral_distance_explanation"] = distance_scores["Lateral"]["Explanation"]
                
                # Extract TTC risk explanations
                if "TTC Risk Scores" in risk_analysis:
                    ttc_scores = risk_analysis["TTC Risk Scores"]
                    if "Longitudinal" in ttc_scores and "Explanation" in ttc_scores["Longitudinal"]:
                        explanations["longitudinal_ttc_explanation"] = ttc_scores["Longitudinal"]["Explanation"]
                    if "Lateral" in ttc_scores and "Explanation" in ttc_scores["Lateral"]:
                        explanations["lateral_ttc_explanation"] = ttc_scores["Lateral"]["Explanation"]
                
                # Extract overall risk explanation
                if "Calculation Process" in risk_analysis:
                    explanations["overall_risk_explanation"] = risk_analysis["Calculation Process"]
                
                if explanations:
                    agent_entry["explanations"] = explanations
            
            entry["agents"].append(agent_entry)
    
    # Add summary statistics
    if entry["agents"]:
        risk_scores = [agent["risk_assessment"]["overall_risk_score"] 
                      for agent in entry["agents"] 
                      if agent["risk_assessment"]["overall_risk_score"] != -1]
        
        entry["summary"] = {
            "avg_risk_score": sum(risk_scores) / len(risk_scores) if risk_scores else 0,
            "min_risk_score": min(risk_scores) if risk_scores else 0,
            "max_risk_score": max(risk_scores) if risk_scores else 0,
            "risk_distribution": {i: risk_scores.count(i) for i in range(6)},
            "most_dangerous_agent": min(entry["agents"], 
                                      key=lambda x: x["risk_assessment"]["overall_risk_score"])["agent_id"] if entry["agents"] else None,
            "safest_agent": max(entry["agents"], 
                              key=lambda x: x["risk_assessment"]["overall_risk_score"])["agent_id"] if entry["agents"] else None
        }
    else:
        entry["summary"] = {
            "avg_risk_score": 0,
            "min_risk_score": 0,
            "max_risk_score": 0,
            "risk_distribution": {i: 0 for i in range(6)},
            "most_dangerous_agent": None,
            "safest_agent": None
        }
    
    return entry

def process_scenario(scenario_path):
    """Process a single scenario to create ground truth entries"""
    
    scenario_name = os.path.basename(scenario_path)
    plots_resampled_dir = os.path.join(scenario_path, "plots_resampled")
    
    print(f"📁 Processing scenario: {scenario_name}")
    
    # Check if plots_resampled directory exists
    if not os.path.exists(plots_resampled_dir):
        print(f"   ⚠️  No plots_resampled directory found")
        return []
    
    # Load risk scores
    risk_data = load_risk_scores(scenario_path)
    if not risk_data:
        print(f"   ⚠️  No risk scores found")
        return []
    
    # Get all resized single images
    image_files = glob.glob(os.path.join(plots_resampled_dir, "*.png"))
    
    # Sort by actual timestep number, not alphabetically
    def sort_by_timestep(image_path):
        timestep = get_image_timestep(image_path)
        return timestep if timestep is not None else 999999
    
    image_files.sort(key=sort_by_timestep)
    
    print(f"   📸 Found {len(image_files)} resized single images")
    
    ground_truth_entries = []
    matched_count = 0
    
    for image_path in image_files:
        # Extract timestep from single image filename
        timestep = get_image_timestep(image_path)
        
        if timestep is not None:
            # Find matching risk data for this exact timestep
            risk_data_entry = find_matching_risk_data(risk_data, timestep)
            
            if risk_data_entry is not None:
                # Create ground truth entry for single resized image
                entry = create_image_groundtruth_entry(image_path, risk_data_entry, scenario_name, 
                                                    is_sequential4=False, timesteps=None)
                ground_truth_entries.append(entry)
                matched_count += 1
            else:
                print(f"   ❌ No risk data for timestep {timestep}")
        else:
            print(f"   ❌ Could not extract timestep from {os.path.basename(image_path)}")
    
    print(f"   ✅ Created {matched_count} ground truth entries")
    return ground_truth_entries

def create_individual_groundtruth_files(logs_dir=LOGS_DIR):
    """Create individual ground truth JSON files for each scenario"""
    
    print("🚀 Creating Individual Ground Truth Files for Each Scenario")
    print("=" * 60)
    
    # Find all scenarios
    scenarios = [d for d in os.listdir(logs_dir) if os.path.isdir(os.path.join(logs_dir, d))]
    scenarios.sort()
    
    print(f"📊 Found {len(scenarios)} scenarios to process")
    
    total_files_created = 0
    total_images = 0
    total_agents = 0
    
    for scenario in scenarios:
        scenario_path = os.path.join(logs_dir, scenario)
        scenario_entries = process_scenario(scenario_path)
        
        if scenario_entries:
            # Create individual dataset structure for this scenario
            scenario_dataset = {
                "metadata": {
                    "description": f"Ground truth dataset for scenario {scenario} using resized single images",
                    "scenario": scenario,
                    "version": "1.0",
                    "created_from": scenario_path,
                    "total_images": len(scenario_entries),
                    "total_agents": sum(len(entry["agents"]) for entry in scenario_entries),
                    "avg_agents_per_image": sum(len(entry["agents"]) for entry in scenario_entries) / len(scenario_entries),
                    "sampling_rate": "2Hz (resampled from 10Hz)",
                    "image_type": "resized single images (optimized for Qwen VL)",
                    "risk_scale": {
                        "0": "Collision Risk (most dangerous)",
                        "1": "Extreme Risk",
                        "2": "High Risk", 
                        "3": "Medium Risk",
                        "4": "Low Risk",
                        "5": "Negligible Risk (safest)"
                    }
                },
                "entries": scenario_entries
            }
            
            # Save individual JSON file in the scenario directory
            output_file = os.path.join(scenario_path, "groundtruth.json")
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(scenario_dataset, f, indent=2, ensure_ascii=False)
            
            total_files_created += 1
            total_images += len(scenario_entries)
            total_agents += sum(len(entry["agents"]) for entry in scenario_entries)
            
            print(f"   ✅ {scenario}: {len(scenario_entries)} images, {sum(len(entry['agents']) for entry in scenario_entries)} agents")
        else:
            print(f"   ❌ {scenario}: No valid entries")
    
    print(f"\n💾 Individual ground truth files created!")
    print(f"📈 Summary:")
    print(f"   • Scenarios processed: {len(scenarios)}")
    print(f"   • Files created: {total_files_created}")
    print(f"   • Total images: {total_images}")
    print(f"   • Total agents: {total_agents}")
    print(f"   • Avg agents per image: {total_agents / total_images:.1f}" if total_images > 0 else "")
    
    return total_files_created

def create_sample_entries(dataset, sample_file="sample_groundtruth.json", num_samples=5):
    """Create a sample file with a few entries for inspection"""
    
    sample_entries = dataset["entries"][:num_samples]
    
    sample_dataset = {
        "description": f"Sample of {num_samples} entries from the complete ground truth dataset",
        "total_available": len(dataset["entries"]),
        "risk_scale": dataset["metadata"]["risk_scale"],
        "sample_entries": sample_entries
    }
    
    with open(sample_file, 'w') as f:
        json.dump(sample_dataset, f, indent=2)
    
    print(f"📋 Sample dataset saved to: {sample_file}")

if __name__ == "__main__":
    # Create individual ground truth files for each scenario
    files_created = create_individual_groundtruth_files()
    
    print(f"\n✅ Individual ground truth files creation completed!")
    print(f"📁 Each scenario in {os.path.basename(LOGS_DIR)}/ now has its own groundtruth.json file")