"""
Create sequential ground truth dataset for sequential5 images
Combines distance data from first 4 frames with complete data from the last frame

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
LOGS_DIR = "/home/yuan/Risk/logs_new"
# ===============================================================

def get_sequential5_timesteps(image_path):
    """Extract timesteps from sequential5 image filename"""
    filename = os.path.basename(image_path)
    # Extract timestep range from sequential5 filename
    # e.g., seq5_1-21.png -> timesteps [1, 6, 11, 16, 21] (5-timestep intervals)
    match = re.search(r'seq5_(\d+)-(\d+)', filename)
    if match:
        start_timestep = int(match.group(1))
        end_timestep = int(match.group(2))
        # Return list of 5 timesteps with 5-timestep intervals
        timesteps = [start_timestep + (i * 5) for i in range(5)]
        print(f"      🔍 Extracted timesteps: {timesteps} from {filename}")
        return timesteps
    else:
        print(f"      ❌ Regex failed for: {filename}")
        print(f"         Pattern: seq5_(\\d+)-(\\d+)")
        print(f"         Filename: {filename}")
    return None

def load_groundtruth_data(scenario_path):
    """Load groundtruth.json for a scenario"""
    groundtruth_file = os.path.join(scenario_path, "groundtruth.json")
    
    if os.path.exists(groundtruth_file):
        print(f"   📋 Loading groundtruth.json")
        with open(groundtruth_file, 'r') as f:
            return json.load(f)
    else:
        print(f"   ❌ No groundtruth.json found")
        return None

def find_timestep_data(groundtruth_data, timestep):
    """Find groundtruth data for a specific timestep"""
    for entry in groundtruth_data['entries']:
        if entry['timestep'] == str(timestep):
            return entry
    return None

def create_sequential_groundtruth_entry(sequential_image_path, groundtruth_data, scenario_name, timesteps):
    """Create a sequential ground truth entry with agent-centric structure"""
    
    filename = os.path.basename(sequential_image_path)
    
    # Create relative path from project root (since we're in Data_collection/finetune_preprocess/ folder)
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    relative_image_path = os.path.relpath(sequential_image_path, project_root)
    
    entry = {
        "image": relative_image_path,
        "scenario": scenario_name,
        "timestep_range": f"{timesteps[0]}-{timesteps[-1]}",
        "frame_count": 5,
        "agents": {}
    }
    
    # Get all unique agent IDs from the last frame (most complete data)
    last_frame_data = find_timestep_data(groundtruth_data, timesteps[-1])
    if not last_frame_data:
        print(f"   ⚠️  No data found for last timestep {timesteps[-1]}")
        return entry
    
    # Initialize agents structure
    for agent in last_frame_data['agents']:
        agent_id = agent['agent_id']
        entry["agents"][agent_id] = {}
    
    # Process each frame for each agent
    for i, timestep in enumerate(timesteps):
        frame_key = f"frame_{i+1}"
        timestep_data = find_timestep_data(groundtruth_data, timestep)
        
        if timestep_data:
            if i < 4:  # First 4 frames: only distance data
                # Add distance data for each agent
                for agent in timestep_data['agents']:
                    agent_id = agent['agent_id']
                    if agent_id in entry["agents"]:
                        entry["agents"][agent_id][frame_key] = {
                            "distance_to_collision": agent['position']['distance_to_collision']
                        }
                    else:
                        # Agent not in last frame, add with distance only
                        entry["agents"][agent_id] = {
                            frame_key: {
                                "distance_to_collision": agent['position']['distance_to_collision']
                            }
                        }
                        
            else:  # Last frame (5th): complete data
                # Add complete data for each agent
                for agent in timestep_data['agents']:
                    agent_id = agent['agent_id']
                    if agent_id in entry["agents"]:
                        entry["agents"][agent_id][frame_key] = agent  # Full agent data
                    else:
                        # Agent not in last frame, add with complete data
                        entry["agents"][agent_id] = {
                            frame_key: agent  # Full agent data
                        }
        else:
            print(f"   ⚠️  No data found for timestep {timestep}")
            # Mark missing data for all agents
            for agent_id in entry["agents"]:
                entry["agents"][agent_id][frame_key] = {
                    "data_status": "missing",
                    "timestep": timestep
                }
    
    # Add metadata
    entry["metadata"] = {
        "original_filename": filename,
        "absolute_path": sequential_image_path,
        "total_frames": 5,
        "data_source": "sequential5_images",
        "image_type": "sequential5",
        "processing_note": "First 4 frames: distance only, Last frame: complete data",
        "structure": "agent-centric: each agent shows data across all 5 frames"
    }
    
    # Add summary statistics from last frame
    if entry["agents"]:
        # Get risk scores from last frame data
        risk_scores = []
        for agent_id, agent_data in entry["agents"].items():
            if "frame_5" in agent_data and isinstance(agent_data["frame_5"], dict):
                if "risk_assessment" in agent_data["frame_5"]:
                    risk_score = agent_data["frame_5"]["risk_assessment"].get("overall_risk_score", -1)
                    if risk_score != -1:
                        risk_scores.append(risk_score)
        
        if risk_scores:
            entry["summary"] = {
                "avg_risk_score": sum(risk_scores) / len(risk_scores),
                "min_risk_score": min(risk_scores),
                "max_risk_score": max(risk_scores),
                "risk_distribution": {i: risk_scores.count(i) for i in range(6)},
                "total_agents": len(entry["agents"])
            }
        else:
            entry["summary"] = {
                "avg_risk_score": 0,
                "min_risk_score": 0,
                "max_risk_score": 0,
                "risk_distribution": {i: 0 for i in range(6)},
                "total_agents": len(entry["agents"])
            }
    else:
        entry["summary"] = {
            "avg_risk_score": 0,
            "min_risk_score": 0,
            "max_risk_score": 0,
            "risk_distribution": {i: 0 for i in range(6)},
            "total_agents": 0
        }
    
    return entry

def process_scenario_sequential(scenario_path):
    """Process a single scenario to create sequential ground truth entries"""
    
    scenario_name = os.path.basename(scenario_path)
    sequential5_dir = os.path.join(scenario_path, "sequential5")
    
    print(f"📁 Processing scenario: {scenario_name}")
    
    # Check if sequential5 directory exists
    if not os.path.exists(sequential5_dir):
        print(f"   ⚠️  No sequential5 directory found")
        return []
    
    # Load groundtruth data
    groundtruth_data = load_groundtruth_data(scenario_path)
    if not groundtruth_data:
        print(f"   ⚠️  No groundtruth data found")
        return []
    
    # Get all sequential5 images
    image_files = glob.glob(os.path.join(sequential5_dir, "*seq5*.png"))
    
    # Sort by timestep range
    def sort_by_timestep_range(image_path):
        timesteps = get_sequential5_timesteps(image_path)
        return timesteps[0] if timesteps else 999999
    
    image_files.sort(key=sort_by_timestep_range)
    
    print(f"   📸 Found {len(image_files)} sequential5 images")
    
    sequential_entries = []
    processed_count = 0
    
    for image_path in image_files:
        # Extract timesteps from sequential5 image filename
        timesteps = get_sequential5_timesteps(image_path)
        
        if timesteps and len(timesteps) == 5:
            # Create sequential ground truth entry
            entry = create_sequential_groundtruth_entry(image_path, groundtruth_data, scenario_name, timesteps)
            sequential_entries.append(entry)
            processed_count += 1
        else:
            print(f"   ❌ Could not extract 5 timesteps from {os.path.basename(image_path)}")
    
    print(f"   ✅ Created {processed_count} sequential ground truth entries")
    return sequential_entries

def create_sequential_groundtruth_files(logs_dir=LOGS_DIR):
    """Create sequential ground truth JSON files for each scenario"""
    
    print("🚀 Creating Sequential Ground Truth Files for Each Scenario")
    print("=" * 70)
    
    # Find all scenarios
    scenarios = [d for d in os.listdir(logs_dir) if os.path.isdir(os.path.join(logs_dir, d))]
    scenarios.sort()
    
    print(f"📊 Found {len(scenarios)} scenarios to process")
    
    total_files_created = 0
    total_sequences = 0
    
    for scenario in scenarios:
        scenario_path = os.path.join(logs_dir, scenario)
        sequential_entries = process_scenario_sequential(scenario_path)
        
        if sequential_entries:
            # Create sequential dataset structure for this scenario
            sequential_dataset = {
                "metadata": {
                    "description": f"Sequential ground truth dataset for scenario {scenario} using sequential5 images",
                    "scenario": scenario,
                    "version": "1.0",
                    "created_from": scenario_path,
                    "total_sequences": len(sequential_entries),
                    "frame_structure": "First 4 frames: distance only, Last frame: complete data",
                    "sampling_rate": "2Hz (resampled from 10Hz)",
                    "image_type": "sequential5 images (5-frame sequences)",
                    "risk_scale": {
                        "0": "Collision Risk (most dangerous)",
                        "1": "Extreme Risk",
                        "2": "High Risk", 
                        "3": "Medium Risk",
                        "4": "Low Risk",
                        "5": "Negligible Risk (safest)"
                    }
                },
                "entries": sequential_entries
            }
            
            # Save sequential JSON file in the scenario directory
            output_file = os.path.join(scenario_path, "sequential_groundtruth.json")
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(sequential_dataset, f, indent=2, ensure_ascii=False)
            
            total_files_created += 1
            total_sequences += len(sequential_entries)
            
            print(f"   ✅ {scenario}: {len(sequential_entries)} sequences")
        else:
            print(f"   ❌ {scenario}: No valid sequences")
    
    print(f"\n💾 Sequential ground truth files created!")
    print(f"📈 Summary:")
    print(f"   • Scenarios processed: {len(scenarios)}")
    print(f"   • Files created: {total_files_created}")
    print(f"   • Total sequences: {total_sequences}")
    
    return total_files_created

if __name__ == "__main__":
    # Create sequential ground truth files for each scenario
    files_created = create_sequential_groundtruth_files()
    
    print(f"\n✅ Sequential ground truth files creation completed!")
    print(f"📁 Each scenario in {os.path.basename(LOGS_DIR)}/ now has its own sequential_groundtruth.json file")
    print(f"🎯 Format: First 4 frames (distance only) + Last frame (complete data)")
