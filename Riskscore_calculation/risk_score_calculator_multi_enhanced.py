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


def get_dominant_weight_explanation(relative_direction):
    """Get explanation for dominant weight assignment"""
    direction = relative_direction.lower()
    
    if direction == 'front' or direction == 'rear':
        return f"Front/Rear direction: wdominant = 1.0 (longitudinal focus)"
    elif direction == 'left' or direction == 'right':
        return f"Left/Right direction: wdominant = 0.0 (lateral focus)"
    else:
        return f"{relative_direction} direction: wdominant = 0.5(balanced focus)"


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
        return 5  # Negligible risk beyond 5m


def get_distance_risk_explanation(d, direction="long"):
    """Get explanation for distance risk score with direction specification"""
    d_abs = abs(d)
    direction_prefix = "long" if direction == "long" else "lat"
    
    if d_abs < 0.3:
        return f"{direction_prefix}_dsc = 0 (Collision Risk: {d_abs:.2f}m < 0.3m)"
    elif d_abs < 0.8:
        return f"{direction_prefix}_dsc = 1 (Extreme Risk: 0.3m ≤ {d_abs:.2f}m < 0.8m)"
    elif d_abs < 1.3:
        return f"{direction_prefix}_dsc = 2 (High Risk: 0.8m ≤ {d_abs:.2f}m < 1.3m)"
    elif d_abs < 3:
        return f"{direction_prefix}_dsc = 3 (Medium Risk: 1.3m ≤ {d_abs:.2f}m < 3.0m)"
    elif d_abs < 5:
        return f"{direction_prefix}_dsc = 4 (Low Risk: 3.0m ≤ {d_abs:.2f}m < 5.0m)"
    else:
        return f"{direction_prefix}_dsc = 5 (Negligible Risk: {d_abs:.2f}m > 5.0m)"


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


def get_ttc_risk_explanation(ttc, direction="long"):
    """Get explanation for TTC risk score with direction specification"""
    direction_prefix = "long" if direction == "long" else "lat"
    
    if ttc < 0.15:
        return f"{direction_prefix}_tsc = 0 (Collision Risk: TTC = {ttc:.2f}s < 0.15s)"
    elif pd.isna(ttc) or ttc == float('inf'):
        return f"{direction_prefix}_tsc = 5 (Negligible Risk: TTC = Infinity)"
    elif ttc <= 0.65:
        return f"{direction_prefix}_tsc = 1 (Extreme Risk: 0.15s ≤ TTC = {ttc:.2f}s ≤ 0.65s)"
    elif ttc <= 1.15:
        return f"{direction_prefix}_tsc = 2 (High Risk: 0.65s < TTC = {ttc:.2f}s ≤ 1.15s)"
    elif ttc <= 3:
        return f"{direction_prefix}_tsc = 3 (Medium Risk: 1.15s < TTC = {ttc:.2f}s ≤ 3.0s)"
    elif ttc <= 5:
        return f"{direction_prefix}_tsc = 4 (Low Risk: 3.0s < TTC = {ttc:.2f}s ≤ 5.0s)"
    else:
        return f"{direction_prefix}_tsc = 5 (Negligible Risk: TTC = {ttc:.2f}s > 5.0s)"


def calculate_overall_risk(dsc, tsc):
    """
    Calculate overall risk score based on weighted distance and time risk scores
    
    Parameters:
        dsc (float): Weighted distance-based safety score (0-5)
        tsc (float): Weighted time-based safety score (0-5)
        
    Returns:
        float: Overall risk score (0-5)
    """
    # Calculate the average of weighted distance and time risk scores
    return (dsc + tsc) / 2


def get_overall_risk_explanation(dsc, tsc, wdominant, long_dsc, lat_dsc, long_tsc, lat_tsc):
    """Get explanation for overall risk calculation using weighted averages"""
    # Show the weighted calculation process
    weighted_dsc = f"DSC = {wdominant:.1f} * {long_dsc} + {1-wdominant:.1f} * {lat_dsc} = {dsc:.1f}"
    weighted_tsc = f"TSC = {wdominant:.1f} * {long_tsc} + {1-wdominant:.1f} * {lat_tsc} = {tsc:.1f}"
    overall_calc = f"Risk = floor(({dsc:.1f} + {tsc:.1f}) / 2) = {int((dsc + tsc) / 2)}"
    
    return f"{weighted_dsc}; {weighted_tsc}; {overall_calc}"


def calculate_risk_scores_enhanced(df):
    """
    Calculate risk scores for each row in the dataframe with detailed explanations
    """
    # Create new columns for scores and explanations
    df['wdominant'] = df['relative_direction'].apply(get_dominant_weight)
    df['wdominant_explanation'] = df['relative_direction'].apply(get_dominant_weight_explanation)
    
    # Calculate distance risk scores with explanations
    df['long_dsc'] = df['adjusted_d_long'].apply(calculate_distance_risk)
    df['long_dsc_explanation'] = df['adjusted_d_long'].apply(lambda x: get_distance_risk_explanation(x, "long"))
    
    df['lat_dsc'] = df['adjusted_d_lat'].apply(calculate_distance_risk)
    df['lat_dsc_explanation'] = df['adjusted_d_lat'].apply(lambda x: get_distance_risk_explanation(x, "lat"))
    
    # Calculate weighted distance score
    df['dsc'] = df['long_dsc'] * df['wdominant'] + df['lat_dsc'] * (1 - df['wdominant'])
    
    # Calculate TTC risk scores with explanations
    df['long_tsc'] = df['ttc_long'].apply(calculate_ttc_risk)
    df['long_tsc_explanation'] = df['ttc_long'].apply(lambda x: get_ttc_risk_explanation(x, "long"))
    
    df['lat_tsc'] = df['ttc_lat'].apply(calculate_ttc_risk)
    df['lat_tsc_explanation'] = df['ttc_lat'].apply(lambda x: get_ttc_risk_explanation(x, "lat"))
    
    # Calculate weighted TTC score
    df['tsc'] = df['long_tsc'] * df['wdominant'] + df['lat_tsc'] * (1 - df['wdominant'])
    
    # Calculate overall risk score using the original intuitive approach
    df['risk_score'] = df.apply(lambda row: int(calculate_overall_risk(row['dsc'], row['tsc'])), axis=1)
    
    # Add overall risk explanation
    df['risk_score_explanation'] = df.apply(
        lambda row: get_overall_risk_explanation(
            row['dsc'], row['tsc'], row['wdominant'], 
            row['long_dsc'], row['lat_dsc'], row['long_tsc'], row['lat_tsc']
        ), axis=1
    )
    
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
    Process a single scenario and calculate risk scores with detailed explanations
    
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
        
        # Calculate risk scores with enhanced explanations
        df_with_scores = calculate_risk_scores_enhanced(df)
        
        # Create output directory for this scenario
        scenario_output_dir = os.path.join(output_dir, scenario_name)
        os.makedirs(scenario_output_dir, exist_ok=True)
        
        # Save results
        output_path = os.path.join(scenario_output_dir, 'risk_scores_close_relative_metrics_enhanced.csv')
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
            df_with_scores = calculate_risk_scores_enhanced(df)
            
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
        
        summary_path = os.path.join(output_dir, 'risk_score_summary_enhanced.csv')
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
        "scenarios": ["BEL_Antwerp-1_14_T-1"],  # Only used if process_all is False
        "num_cpus": 2,  # Number of parallel workers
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
