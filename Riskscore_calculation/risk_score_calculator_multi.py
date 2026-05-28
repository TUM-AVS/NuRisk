import os
import pandas as pd
import numpy as np
import glob
import concurrent.futures


def get_dominant_weight(relative_direction):
    """
    Determine weight based on relative direction
    - Front/Back: wdominant = 1
    - Left/Right: wdominant = 0
    - Other directions: wdominant = 0.5
    """
    direction = relative_direction.lower()
    
    if direction == 'front' or direction == 'rear':
        return 1.0
    elif direction == 'left' or direction == 'right':
        return 0.0
    else:
        return 0.5


def calculate_distance_risk(d):
    """
    Calculate risk score based on absolute distance
    d: distance in meters (positive or negative)
    Returns: risk score (0-5)
    """
    d_abs = abs(d)
    if d_abs < 0.3:  # Collision risk within 0.3m
        return 0
    elif d_abs < 0.8:
        return 1
    elif d_abs < 1.3:
        return 2
    elif d_abs < 3:
        return 3
    elif d_abs < 5:
        return 4
    else:
        return 5  # Negligible risk beyond 2m


def calculate_ttc_risk(ttc):
    """
    Calculate risk score based on TTC using the correct 0-5 scale
    - Collision Risk (0): TTC = 0
    - Extreme Risk (1): 0 < TTC ≤ 0.5
    - High Risk (2): 0.5 < TTC ≤ 1
    - Medium Risk (3): 1 < TTC ≤ 3
    - Low Risk (4): 3 < TTC ≤ 5
    - Negligible Risk (5): TTC > 5 or TTC = inf
    """
    if ttc < 0.15:
        return 0  # Collision Risk
    elif pd.isna(ttc) or ttc == float('inf'):
        return 5  # Negligible Risk (no collision projected)
    elif ttc <= 0.65:
        return 1  # Extreme Risk
    elif ttc <= 1.15:
        return 2  # High Risk
    elif ttc <= 3:
        return 3  # Medium Risk
    elif ttc <= 5:
        return 4  # Low Risk
    else:
        return 5  # Negligible Risk


def calculate_overall_risk(dsc, tsc):
    """
    Calculate overall risk score based on distance and time risk scores
    
    Parameters:
        dsc (float): Distance-based safety score (0-5)
        tsc (float): Time-based safety score (0-5)
        
    Returns:
        float: Overall risk score (0-5)
    """
    # Calculate the average of distance and time risk scores
    return (dsc + tsc) / 2


def calculate_risk_scores(df):
    """
    Calculate risk scores for each row in the dataframe
    """
    # Create new columns for scores
    df['wdominant'] = df['relative_direction'].apply(get_dominant_weight)
    
    # Calculate distance risk scores
    df['long_dsc'] = df['adjusted_d_long'].apply(calculate_distance_risk)
    df['lat_dsc'] = df['adjusted_d_lat'].apply(calculate_distance_risk)
    
    # Calculate weighted distance score
    df['dsc'] = df['long_dsc'] * df['wdominant'] + df['lat_dsc'] * (1 - df['wdominant'])
    
    # Calculate TTC risk scores
    df['long_tsc'] = df['ttc_long'].apply(calculate_ttc_risk)
    df['lat_tsc'] = df['ttc_lat'].apply(calculate_ttc_risk)
    
    # Calculate weighted TTC score
    df['tsc'] = df['long_tsc'] * df['wdominant'] + df['lat_tsc'] * (1 - df['wdominant'])
    
    # Calculate overall risk score using int() to truncate decimal values
    df['risk_score'] = df.apply(lambda row: int(calculate_overall_risk(row['dsc'], row['tsc'])), axis=1)
    
    return df


def calculate_scenario_risk(df_with_scores):
    """
    Calculate overall risk for a scenario based on maximum risk at each timestep
    """
    # Group by timestep and get minimum risk score for each (lower score = higher risk)
    timestep_min_risk = df_with_scores.groupby('timestep')['risk_score'].min().reset_index()
    
    # Overall scenario risk is the minimum risk score across all timesteps
    scenario_risk = timestep_min_risk['risk_score'].min()
    
    return timestep_min_risk, scenario_risk


def process_single_scenario(base_dir, scenario_name, output_dir):
    """
    Process a single scenario and calculate risk scores
    
    Parameters:
        base_dir (str): Base directory containing scenario folders
        scenario_name (str): Name of the scenario folder
        output_dir (str): Directory to save results
    """
    try:
        # Look for close_relative_metrics.csv in the scenario directory
        csv_path = os.path.join(base_dir, scenario_name, 'close_relative_metrics.csv')
        
        if not os.path.exists(csv_path):
            print(f"Warning: {csv_path} not found, skipping scenario {scenario_name}")
            return None
        
        # Read CSV file
        df = pd.read_csv(csv_path)
        
        # Calculate risk scores
        df_with_scores = calculate_risk_scores(df)
        
        # Create output directory for this scenario
        scenario_output_dir = os.path.join(output_dir, scenario_name)
        os.makedirs(scenario_output_dir, exist_ok=True)
        
        # Save results
        output_path = os.path.join(scenario_output_dir, 'risk_scores_close_relative_metrics.csv')
        df_with_scores.to_csv(output_path, index=False)
        
        print(f"Processed scenario: {scenario_name} -> {output_path}")
        
        return df_with_scores
    
    except Exception as e:
        print(f"Error processing scenario {scenario_name}: {e}")
        return None


def generate_summary_report(base_dir, scenarios, output_dir):
    """
    Generate a summary report of risk scores for all processed scenarios
    """
    summary_data = []
    
    for scenario in scenarios:
        csv_path = os.path.join(base_dir, scenario, 'close_relative_metrics.csv')
        
        if not os.path.exists(csv_path):
            continue
            
        try:
            df = pd.read_csv(csv_path)
            df_with_scores = calculate_risk_scores(df)
            
            _, scenario_risk = calculate_scenario_risk(df_with_scores)
            
            summary_data.append({
                'scenario': scenario,
                'min_risk_score': scenario_risk,  # Lower score = higher risk
                'num_obstacles': df['obstacle_id'].nunique(),
                'num_timesteps': df['timestep'].nunique()
            })
        except Exception as e:
            print(f"Error processing {scenario} for summary: {e}")
            continue
    
    if summary_data:
        summary_df = pd.DataFrame(summary_data)
        summary_df.sort_values('min_risk_score', ascending=True, inplace=True)  # Sort by risk (ascending)
        
        summary_path = os.path.join(output_dir, 'risk_score_summary.csv')
        summary_df.to_csv(summary_path, index=False)
        print(f"Summary report saved to {summary_path}")


def main():
    """
    Main function to process multiple scenarios in parallel
    """
    CONFIG = {
        "base_dir": "/home/yuan/Risk/logs_new",
        "output_dir": "/home/yuan/Risk/logs_new",
        "process_all": True,  # Set to True to process all scenarios, False to process specific ones
        "scenarios": ["ARG_Carcarana-1_8_T-1"],  # Only used if process_all is False
        "num_cpus": 12,  # Number of parallel workers
        "generate_summary": True  # Set to True to generate summary report
    }

    base_dir = CONFIG["base_dir"]
    output_dir = CONFIG["output_dir"]
    process_all = CONFIG["process_all"]
    scenarios = CONFIG["scenarios"]
    num_cpus = CONFIG["num_cpus"]
    generate_summary = CONFIG["generate_summary"]

    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Get list of scenarios to process
    if process_all:
        scenarios = [d for d in os.listdir(base_dir) 
                    if os.path.isdir(os.path.join(base_dir, d))]
        print(f"Found {len(scenarios)} scenarios to process")
    else:
        print(f"Processing {len(scenarios)} specified scenarios")

    # Process scenarios in parallel
    print(f"Starting parallel processing with {num_cpus} workers...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=num_cpus) as executor:
        executor.map(lambda scenario: process_single_scenario(base_dir, scenario, output_dir), scenarios)

    print("All scenarios processed!")

    # Generate summary report if requested
    if generate_summary:
        print("Generating summary report...")
        generate_summary_report(base_dir, scenarios, output_dir)


if __name__ == "__main__":
    main()