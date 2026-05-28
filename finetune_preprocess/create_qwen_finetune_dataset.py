"""
Create Qwen finetune dataset from sequential groundtruth data
Converts sequential_groundtruth.json files into conversation format for VLM training

Location: Data_collection/finetune_preprocess/
"""

import os
import json
import glob
from pathlib import Path

# ===============================================================
# 🔧 CONFIGURATION
# ===============================================================
LOGS_DIR = "/home/yuan/Risk/logs_new"
OUTPUT_DIR = "/home/yuan/Risk/qwen_finetune_888"
# ===============================================================

def create_conversation_pair(sequential_entry, agent_id):
    """Create a conversation pair for a specific agent in a sequential image"""
    
    # Extract agent data
    agent_data = sequential_entry["agents"][agent_id]
    
    # Get per-timestep distances for frames 1-4
    per_timestep_distances = []
    for i in range(1, 5):
        frame_key = f"frame_{i}"
        if frame_key in agent_data and "distance_to_collision" in agent_data[frame_key]:
            dist_data = agent_data[frame_key]["distance_to_collision"]
            per_timestep_distances.append({
                "frame": i,
                "longitudinal": dist_data.get("Longitudinal", 0.0),
                "lateral": dist_data.get("Lateral", 0.0)
            })
    
    # Add frame 5 distance data for completeness
    frame_5_data = agent_data.get("frame_5", {})
    if "position" in frame_5_data and "distance_to_collision" in frame_5_data["position"]:
        dist_data = frame_5_data["position"]["distance_to_collision"]
        per_timestep_distances.append({
            "frame": 5,
            "longitudinal": dist_data.get("Longitudinal", 0.0),
            "lateral": dist_data.get("Lateral", 0.0)
        })
    
    # Get complete data from frame 5
    frame_5_data = agent_data.get("frame_5", {})
    
    # Extract final position data
    final_rel_position = {
        "relative_direction": frame_5_data.get("position", {}).get("relative_direction", "Unknown"),
        "distance_to_collision": frame_5_data.get("position", {}).get("distance_to_collision", {}),
        "time_to_collision": frame_5_data.get("position", {}).get("time_to_collision", {})
    }
    
    # Extract velocity from last frame
    velocity_last = frame_5_data.get("motion", {}).get("relative_velocity", {})
    
    # Extract risk assessment
    risk_analysis = frame_5_data.get("risk_assessment", {})
    risk_assessment = {
        "dominant_weight": risk_analysis.get("dominant_weight", 0.0),
        "risk_level": risk_analysis.get("risk_level", "Unknown"),
        "distance_risk_scores": {
            "longitudinal": risk_analysis.get("distance_risk_scores", {}).get("Longitudinal", {}).get("Score", -1),
            "lateral": risk_analysis.get("distance_risk_scores", {}).get("Lateral", {}).get("Score", -1),
            "weighted": risk_analysis.get("distance_risk_scores", {}).get("Weighted", 0.0)
        },
        "ttc_risk_scores": {
            "longitudinal": risk_analysis.get("ttc_risk_scores", {}).get("Longitudinal", {}).get("Score", -1),
            "lateral": risk_analysis.get("ttc_risk_scores", {}).get("Lateral", {}).get("Score", -1),
            "weighted": risk_analysis.get("ttc_risk_scores", {}).get("Weighted", 0.0)
        },
        "overall_risk_score": risk_analysis.get("overall_risk_score", -1),
    }
    
    # Extract explanations
    explanations = frame_5_data.get("explanations", {})
    detailed_explanations = {
        "dominant_weight_explanation": explanations.get("dominant_weight_explanation", ""),
        "longitudinal_distance_explanation": explanations.get("longitudinal_distance_explanation", ""),
        "lateral_distance_explanation": explanations.get("lateral_distance_explanation", ""),
        "longitudinal_ttc_explanation": explanations.get("longitudinal_ttc_explanation", ""),
        "lateral_ttc_explanation": explanations.get("lateral_ttc_explanation", ""),
        "overall_risk_explanation": explanations.get("overall_risk_explanation", "")
    }
    
    # Create reasoning summary
    reasoning_summary = create_reasoning_summary(
        agent_id, final_rel_position, velocity_last, 
        risk_assessment, per_timestep_distances, detailed_explanations
    )
    
    # Create the complete response JSON
    response_data = {
        "agent_id": agent_id,
        "final_timestep": 5,
        "per_timestep_distances": per_timestep_distances,
        "final_rel_position": final_rel_position,
        "velocity_last": velocity_last,
        "risk_assessment": risk_assessment,
        "explanations": detailed_explanations,
        "reasoning_summary": reasoning_summary
    }
    
    # Create conversation pair
    conversation = {
        "from": "human",
        "value": f"<image>\nAnalyze the 5-frame sequence (left→right = early→late). Ego is the blue car. Provide the final-timestep risk analysis for agent id: {agent_id}. Return JSON only."
    }
    
    response = {
        "from": "gpt",
        "value": json.dumps(response_data, indent=2, ensure_ascii=False)
    }
    
    return [conversation, response]

def create_reasoning_summary(agent_id, final_rel_position, velocity_last, 
                           risk_assessment, per_timestep_distances, detailed_explanations):
    """Create a natural language reasoning summary using detailed explanations"""
    
    direction = final_rel_position.get("relative_direction", "Unknown")
    long_dist = final_rel_position.get("distance_to_collision", {}).get("Longitudinal", 0.0)
    lat_dist = final_rel_position.get("distance_to_collision", {}).get("Lateral", 0.0)
    
    # Get velocity components
    long_vel = velocity_last.get("Longitudinal", 0.0)
    lat_vel = velocity_last.get("Lateral", 0.0)
    
    # Get risk score and level
    risk_score = risk_assessment.get("overall_risk_score", -1)
    risk_level = risk_assessment.get("risk_level", "Unknown")
    
    # Get explanations
    dominant_weight_explanation = detailed_explanations.get("dominant_weight_explanation", "")
    longitudinal_distance_explanation = detailed_explanations.get("longitudinal_distance_explanation", "")
    lateral_distance_explanation = detailed_explanations.get("lateral_distance_explanation", "")
    longitudinal_ttc_explanation = detailed_explanations.get("longitudinal_ttc_explanation", "")
    lateral_ttc_explanation = detailed_explanations.get("lateral_ttc_explanation", "")
    overall_risk_explanation = detailed_explanations.get("overall_risk_explanation", "")
    
    # Create detailed reasoning summary
    summary = f"Agent {agent_id} is {direction} so the dominant_weight is {risk_assessment.get('dominant_weight', 0.0)}, "
    
    # Add distance analysis
    summary += f"with {longitudinal_distance_explanation}, {lateral_distance_explanation}. "
    
    # Add velocity information
    if long_vel != 0 or lat_vel != 0:
        summary += f"Relative Velocity: longitudinal {long_vel:.2f} m/s, lateral {lat_vel:.2f} m/s. "
    
    # Add TTC analysis
    summary += f"So Longitudinal time_to_collision is {final_rel_position.get('time_to_collision', {}).get('Longitudinal', 'Unknown')}, "
    summary += f"and Lateral time_to_collision is {final_rel_position.get('time_to_collision', {}).get('Lateral', 'Unknown')} "
    
    # Add TTC explanations
    summary += f"{longitudinal_ttc_explanation} and {lateral_ttc_explanation} "
    
    # Add overall risk explanation
    summary += f"so the weighted ttc_risk_scores is {risk_assessment.get('ttc_risk_scores', {}).get('weighted', 0.0)} "
    
    # Add final risk assessment
    summary += f"Overall risk assessment is {risk_level} (score {risk_score}), since {overall_risk_explanation}"
    
    return summary

def process_scenario_sequential(scenario_path):
    """Process a single scenario to create Qwen finetune entries"""
    scenario_name = os.path.basename(scenario_path)
    sequential_file = os.path.join(scenario_path, "sequential_groundtruth.json")
    
    print(f"📁 Processing scenario: {scenario_name}")
    
    if not os.path.exists(sequential_file):
        print(f"   ⚠️  No sequential_groundtruth.json found")
        return []
    
    # Load sequential groundtruth data
    try:
        with open(sequential_file, 'r', encoding='utf-8') as f:
            sequential_data = json.load(f)
    except Exception as e:
        print(f"   ❌ Error loading {sequential_file}: {e}")
        return []
    
    entries = sequential_data.get("entries", [])
    print(f"   📋 Found {len(entries)} sequential entries")
    
    qwen_entries = []
    
    for entry in entries:
        original_image_path = entry["image"]
        agents = entry.get("agents", {})
        
        # Convert image path from logs_new/SCENARIO/sequential5/image.png to images/SCENARIO/sequential5/image.png
        if original_image_path.startswith("logs_new/"):
            # Replace logs_new/ with images/ while keeping the full directory structure
            image_path = original_image_path.replace("logs_new/", "logs_new/")
        else:
            image_path = original_image_path
        
        # Create an entry for each agent
        for agent_id in agents:
            conversation_pair = create_conversation_pair(entry, agent_id)
            
            qwen_entry = {
                "image": image_path,
                "conversations": conversation_pair
            }
            
            qwen_entries.append(qwen_entry)
    
    print(f"   ✅ Created {len(qwen_entries)} Qwen finetune entries")
    return qwen_entries

def create_qwen_finetune_dataset(logs_dir=LOGS_DIR, output_dir=OUTPUT_DIR):
    """Create Qwen finetune dataset from all scenarios"""
    
    print("🚀 Creating Qwen Finetune Dataset from Sequential Groundtruth")
    print("=" * 70)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Find all scenarios
    scenarios = [d for d in os.listdir(logs_dir) if os.path.isdir(os.path.join(logs_dir, d))]
    scenarios.sort()
    
    print(f"📊 Found {len(scenarios)} scenarios to process")
    
    all_entries = []
    total_scenarios_processed = 0
    
    for scenario in scenarios:
        scenario_path = os.path.join(logs_dir, scenario)
        scenario_entries = process_scenario_sequential(scenario_path)
        
        if scenario_entries:
            all_entries.extend(scenario_entries)
            total_scenarios_processed += 1
            print(f"   ✅ {scenario}: {len(scenario_entries)} entries")
        else:
            print(f"   ❌ {scenario}: No valid entries")
    
    if all_entries:
        # Create the complete dataset
        dataset = {
            "metadata": {
                "description": "Qwen finetune dataset for sequential image risk analysis",
                "total_conversations": len(all_entries),
                "scenarios_processed": total_scenarios_processed,
                "format": "conversation pairs with image paths",
                "task": "sequential image risk assessment",
                "risk_scale": {
                    "0": "Collision Risk (most dangerous)",
                    "1": "Extreme Risk",
                    "2": "High Risk",
                    "3": "Medium Risk",
                    "4": "Low Risk",
                    "5": "Negligible Risk (safest)"
                }
            },
            "entries": all_entries
        }
        
        # Save complete dataset
        output_file = os.path.join(output_dir, "qwen_finetune_dataset.json")
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(dataset, f, indent=2, ensure_ascii=False)
        
        # Save individual scenario files
        for scenario in scenarios:
            scenario_path = os.path.join(logs_dir, scenario)
            scenario_entries = process_scenario_sequential(scenario_path)
            
            if scenario_entries:
                scenario_dataset = {
                    "metadata": {
                        "description": f"Qwen finetune dataset for scenario {scenario}",
                        "scenario": scenario,
                        "total_conversations": len(scenario_entries),
                        "format": "conversation pairs with image paths"
                    },
                    "entries": scenario_entries
                }
                
                scenario_output_file = os.path.join(output_dir, f"{scenario}_qwen_finetune.json")
                with open(scenario_output_file, 'w', encoding='utf-8') as f:
                    json.dump(scenario_dataset, f, indent=2, ensure_ascii=False)
        
        print(f"\n💾 Qwen finetune dataset created!")
        print(f"📈 Summary:")
        print(f"   • Scenarios processed: {total_scenarios_processed}")
        print(f"   • Total conversations: {len(all_entries)}")
        print(f"   • Output directory: {output_dir}")
        print(f"   • Main dataset: qwen_finetune_dataset.json")
        print(f"   • Individual scenario files also created")
        
        return len(all_entries)
    else:
        print("❌ No valid entries found")
        return 0

def create_sample_conversation():
    """Create a sample conversation for testing"""
    sample_entry = {
        "image": "logs_new/BEL_Antwerp-1_14_T-1/sequential5/BEL_Antwerp-1_14_T-1_seq5_3-23.png",
        "conversations": [
            {
                "from": "human",
                "value": "<image>\nAnalyze the 5-frame sequence (left→right = early→late). Ego is the blue car. Provide the final-timestep risk analysis for agent id: Obstacle 30755. Return JSON only."
            },
            {
                "from": "gpt",
                "value": "{\n  \"agent_id\": \"Obstacle 30755\",\n  \"final_timestep\": 5,\n  \"per_timestep_distances\": [\n    { \"frame\": 1, \"longitudinal\": 8.99, \"lateral\": -4.19 },\n    { \"frame\": 2, \"longitudinal\": 9.26, \"lateral\": -7.65 },\n    { \"frame\": 3, \"longitudinal\": 10.51, \"lateral\": -10.19 },\n    { \"frame\": 4, \"longitudinal\": 11.64, \"lateral\": -12.53 },\n    { \"frame\": 5, \"longitudinal\": 11.93, \"lateral\": -14.95 }\n  ],\n  \"final_rel_position\": {\n    \"relative_direction\": \"Front-right\",\n    \"distance_to_collision\": {\"longitudinal\": 11.93, \"lateral\": -14.95},\n    \"time_to_collision\": {\"longitudinal\": \"Infinity\", \"lateral\": \"Infinity\"}\n  },\n  \"velocity_last\": {\"longitudinal\": 0.14, \"lateral\": -4.27},\n  \"risk_assessment\": {\n    \"overall_risk_score\": 5,\n    \"risk_level\": \"Negligible Risk\",\n    \"distance_risk_scores\": {\"longitudinal\": 5, \"lateral\": 5, \"weighted\": 5.0},\n    \"ttc_risk_scores\": {\"longitudinal\": 5, \"lateral\": 5, \"weighted\": 5.0},\n    \"dominant_weight\": 0.5\n  },\n  \"explanations\": {\n    \"dominant_weight_explanation\": \"Front-right direction: wdominant = 0.5(balanced focus)\",\n    \"longitudinal_distance_explanation\": \"long_dsc = 5 (Negligible Risk: 11.93m > 5.0m)\",\n    \"lateral_distance_explanation\": \"lat_dsc = 5 (Negligible Risk: 14.95m > 5.0m)\",\n    \"longitudinal_ttc_explanation\": \"long_tsc = 5 (Negligible Risk: TTC = Infinity)\",\n    \"lateral_ttc_explanation\": \"lat_tsc = 5 (Negligible Risk: TTC = Infinity)\",\n    \"overall_risk_explanation\": \"DSC = 0.5 * 5 + 0.5 * 5 = 5.0; TSC = 0.5 * 5 + 0.5 * 5 = 5.0; Risk = floor((5.0 + 5.0) / 2) = 5\"\n  },\n  \"reasoning_summary\": \"Agent 30755 is front-right, increasing both longitudinal and rightward lateral distance. Both TTCs are infinite; with large separations and small longitudinal speed (0.14 m/s) but strong rightward motion (-4.27 m/s), overall risk is negligible (score 5).\"\n}"
            }
        ]
    }
    
    return sample_entry

if __name__ == "__main__":
    # Create Qwen finetune dataset
    total_entries = create_qwen_finetune_dataset()
    
    if total_entries > 0:
        print(f"\n✅ Qwen finetune dataset creation completed!")
        print(f"📁 Dataset saved to: {OUTPUT_DIR}")
        print(f"🎯 Ready for VLM training with {total_entries} conversation pairs")
    else:
        print("\n❌ Failed to create dataset")
