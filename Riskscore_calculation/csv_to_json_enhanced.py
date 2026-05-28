import pandas as pd
import json
import os
import concurrent.futures


def convert_csv_to_json_single_scenario_enhanced(base_dir, scenario_name, output_dir=None):
    """
    Convert enhanced risk_scores CSV to JSON format with detailed explanations.
    
    Args:
        base_dir (str): Base directory containing scenario folders
        scenario_name (str): Name of the scenario folder
        output_dir (str): Directory to save JSON results (optional, defaults to same as input)
    
    Returns:
        bool: True if successful, False otherwise
    """
    try:
        # Set output directory
        if output_dir is None:
            output_dir = base_dir
            
        # Construct file paths
        csv_path = os.path.join(base_dir, scenario_name, 'risk_scores_close_relative_metrics_enhanced.csv')
        json_path = os.path.join(output_dir, scenario_name, 'risk_scores_output_enhanced.json')
        
        # Check if enhanced CSV file exists
        if not os.path.exists(csv_path):
            print(f"  {scenario_name}: Skipping - enhanced CSV not found")
            return False
        
        # Read CSV file
        print(f"  {scenario_name}: Reading enhanced CSV file...")
        df = pd.read_csv(csv_path)
        
        # Create JSON structure
        print(f"  {scenario_name}: Converting to enhanced JSON structure...")
        output_data = {}
        
        # Group by timestep
        for timestep in sorted(df['timestep'].unique()):
            # Convert timestep to real time (assuming 0.1 second intervals)
            time_key = f"At {timestep * 0.1:.1f} seconds"
            output_data[time_key] = {}
            
            # Get all obstacles for this timestep
            timestep_data = df[df['timestep'] == timestep]
            
            for _, row in timestep_data.iterrows():
                obstacle_key = f"Obstacle {int(row['obstacle_id'])}"
                
                # Handle infinity values for JSON serialization
                ttc_long = row['ttc_long'] if row['ttc_long'] != float('inf') else "Infinity"
                ttc_lat = row['ttc_lat'] if row['ttc_lat'] != float('inf') else "Infinity"
                
                output_data[time_key][obstacle_key] = {
                    "Relative Direction": row['relative_direction'],
                    "Distance to Collision": {
                        "Longitudinal": round(float(row['adjusted_d_long']), 2),
                        "Lateral": round(float(row['adjusted_d_lat']), 2)
                    },
                    "Relative Velocity": {
                        "Longitudinal": round(float(row['v_rel_long']), 2),
                        "Lateral": round(float(row['v_rel_lat']), 2)
                    },
                    "Relative Acceleration": {
                        "Longitudinal": round(float(row['a_rel_long']), 2),
                        "Lateral": round(float(row['a_rel_lat']), 2)
                    },
                    "Time to Collision": {
                        "Longitudinal": round(float(ttc_long), 2) if ttc_long != "Infinity" else ttc_long,
                        "Lateral": round(float(ttc_lat), 2) if ttc_lat != "Infinity" else ttc_lat
                    },
                    "Motion Description": row['motion_description'],
                    "Risk Analysis": {
                        "Weighting Logic": {
                            "Weight": row['wdominant'],
                            "Explanation": row['wdominant_explanation']
                        },
                        "Distance Risk Scores": {
                            "Longitudinal": {
                                "Score": int(row['long_dsc']),
                                "Explanation": row['long_dsc_explanation']
                            },
                            "Lateral": {
                                "Score": int(row['lat_dsc']),
                                "Explanation": row['lat_dsc_explanation']
                            },
                            "Weighted": round(float(row['dsc']), 1)
                        },
                        "TTC Risk Scores": {
                            "Longitudinal": {
                                "Score": int(row['long_tsc']),
                                "Explanation": row['long_tsc_explanation']
                            },
                            "Lateral": {
                                "Score": int(row['lat_tsc']),
                                "Explanation": row['lat_tsc_explanation']
                            },
                            "Weighted": round(float(row['tsc']), 1)
                        },
                        "Overall Risk Score": int(row['risk_score']),
                        "Risk Level": get_risk_level(int(row['risk_score'])),
                        "Calculation Process": row['risk_score_explanation']
                    }
                }
        
        # Create output directory if it doesn't exist
        scenario_output_dir = os.path.join(output_dir, scenario_name)
        os.makedirs(scenario_output_dir, exist_ok=True)
        
        # Write JSON file
        print(f"  {scenario_name}: Saving enhanced JSON file...")
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=4, ensure_ascii=False)
        
        print(f"  {scenario_name}: Successfully converted -> {json_path}")
        return True
        
    except Exception as e:
        print(f"  {scenario_name}: Error converting enhanced CSV to JSON - {str(e)}")
        return False


def get_risk_level(risk_score):
    """
    Convert numerical risk score to descriptive risk level.
    
    Args:
        risk_score (int): Risk score from 0-5
    
    Returns:
        str: Descriptive risk level
    """
    risk_levels = {
        0: "Collision Risk",
        1: "Extreme Risk", 
        2: "High Risk",
        3: "Medium Risk",
        4: "Low Risk",
        5: "Negligible Risk"
    }
    return risk_levels.get(risk_score, "Unknown Risk")


def main():
    """
    Main function to convert multiple enhanced scenarios in parallel
    """
    CONFIG = {
        "base_dir": "/home/yuan/Risk/logs_new",
        "output_dir": "/home/yuan/Risk/logs_new",  # Set to None to use same as base_dir
        "process_all": True,  # Set to True to process all scenarios, False to process specific ones
        "scenarios": ["BEL_Antwerp-1_14_T-1"],  # Only used if process_all is False
        "num_cpus": 12  # Number of parallel workers
    }

    base_dir = CONFIG["base_dir"]
    output_dir = CONFIG["output_dir"]   
    process_all = CONFIG["process_all"]
    scenarios = CONFIG["scenarios"]
    num_cpus = CONFIG["num_cpus"]

    # Create output directory if it doesn't exist
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    # Get list of scenarios to process
    if process_all:
        scenarios = [d for d in os.listdir(base_dir) 
                    if os.path.isdir(os.path.join(base_dir, d))]
        print(f"Found {len(scenarios)} scenarios to process")
    else:
        print(f"Processing {len(scenarios)} specified scenarios")

    print(f"Starting parallel processing with {num_cpus} workers...")

    # Process scenarios in parallel
    with concurrent.futures.ThreadPoolExecutor(max_workers=num_cpus) as executor:
        results = list(executor.map(lambda scenario: convert_csv_to_json_single_scenario_enhanced(base_dir, scenario, output_dir), scenarios))

    # Print summary
    successful = sum(1 for result in results if result)
    total = len(results)
    print(f"\nConversion complete!")
    print(f"Successfully converted: {successful}/{total} scenarios")
    print(f"Failed/Skipped: {total - successful}/{total} scenarios")


if __name__ == "__main__":
    main()
