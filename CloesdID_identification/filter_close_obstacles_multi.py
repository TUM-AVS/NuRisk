import pandas as pd
import numpy as np
import os
import concurrent.futures


def filter_close_obstacles(ego_df, obstacles_df, length_range=(-30, 40), width_range=(-30, 30)):
    """
    Filter obstacles based on rectangular proximity to the ego vehicle.
    
    This function creates a rectangular "window" around the ego vehicle that matches
    the visualization plot dimensions. The coordinate system is:
    - x_position: longitudinal direction (forward/backward relative to ego)
    - y_position: lateral direction (left/right relative to ego)
    
    Args:
        ego_df (pd.DataFrame): DataFrame containing ego vehicle trajectory
        obstacles_df (pd.DataFrame): DataFrame containing obstacle trajectories
        length_range (tuple): Range for longitudinal distance (behind, ahead) from ego
                             Default: (-30, 40) means 30 units behind to 40 units ahead
        width_range (tuple): Range for lateral distance (left, right) from ego
                            Default: (-30, 30) means 30 units left to 30 units right
    
    Returns:
        pd.DataFrame: Filtered DataFrame containing only obstacles within the rectangular area
    """
    # Create a list to store filtered data
    filtered_data = []
    
    # Get unique timesteps
    timesteps = sorted(ego_df['timestep'].unique())
    
    print(f"    Processing {len(timesteps)} timesteps...")
    print(f"    Using rectangular filter: length {length_range}, width {width_range}")
    
    # Process each timestep
    for timestep in timesteps:
        # Get ego position for this timestep
        ego_data = ego_df[ego_df['timestep'] == timestep]
        if len(ego_data) == 0:
            continue
            
        ego_x = ego_data['x_position'].iloc[0]
        ego_y = ego_data['y_position'].iloc[0]
        
        # Get obstacles for this timestep
        timestep_obstacles = obstacles_df[obstacles_df['timestep'] == timestep].copy()
        
        if len(timestep_obstacles) == 0:
            continue
        
        # Calculate relative positions (longitudinal and lateral distances)
        timestep_obstacles['longitudinal_distance'] = timestep_obstacles['x_position'] - ego_x
        timestep_obstacles['lateral_distance'] = timestep_obstacles['y_position'] - ego_y
        
        # Filter obstacles within the rectangular area
        close_obstacles = timestep_obstacles[
            (timestep_obstacles['longitudinal_distance'] >= length_range[0]) &
            (timestep_obstacles['longitudinal_distance'] <= length_range[1]) &
            (timestep_obstacles['lateral_distance'] >= width_range[0]) &
            (timestep_obstacles['lateral_distance'] <= width_range[1])
        ]
        
        # Add to filtered data
        if len(close_obstacles) > 0:
            filtered_data.append(close_obstacles)
        
        # Print progress for longer runs
        if timestep % 50 == 0:
            print(f"    Processed timestep {timestep}, found {len(close_obstacles)} close obstacles")
    
    # Combine all filtered data
    if filtered_data:
        filtered_df = pd.concat(filtered_data, ignore_index=True)
        # Sort by timestep and obstacle_id
        filtered_df = filtered_df.sort_values(['timestep', 'obstacle_id'])
        return filtered_df
    else:
        # Return empty DataFrame with same columns as obstacles_df
        return pd.DataFrame(columns=obstacles_df.columns)


def process_single_scenario(base_dir, scenario_name, length_range, width_range):
    """
    Process a single scenario to filter close obstacles.
    
    Args:
        base_dir (str): Base directory containing scenario folders
        scenario_name (str): Name of the scenario folder
        length_range (tuple): Range for longitudinal distance (behind, ahead) from ego
        width_range (tuple): Range for lateral distance (left, right) from ego
    
    Returns:
        bool: True if successful, False otherwise
    """
    print(f"  {scenario_name}: Starting processing...")
    
    # Construct file paths
    ego_path = os.path.join(base_dir, scenario_name, "ego_trajectory.csv")
    obstacles_path = os.path.join(base_dir, scenario_name, "dynamic_obstacles.csv")
    output_path = os.path.join(base_dir, scenario_name, "close_dynamic_obstacles.csv")
    
    # Check if files exist
    if not os.path.exists(ego_path) or not os.path.exists(obstacles_path):
        print(f"  {scenario_name}: Skipping - Required files not found")
        return False
    
    try:
        # Read CSV files
        print(f"  {scenario_name}: Reading trajectory files...")
        ego_df = pd.read_csv(ego_path)
        obstacles_df = pd.read_csv(obstacles_path)
        
        # Filter obstacles
        print(f"  {scenario_name}: Filtering obstacles within rectangular area...")
        filtered_df = filter_close_obstacles(ego_df, obstacles_df, length_range, width_range)
        
        # Save filtered data
        print(f"  {scenario_name}: Saving filtered data...")
        filtered_df.to_csv(output_path, index=False)
        
        # Print statistics
        total_obstacles = len(obstacles_df['obstacle_id'].unique())
        filtered_obstacles = len(filtered_df['obstacle_id'].unique()) if len(filtered_df) > 0 else 0
        reduction = ((total_obstacles - filtered_obstacles) / total_obstacles * 100) if total_obstacles > 0 else 0
        
        print(f"  {scenario_name}: Original obstacles: {total_obstacles}")
        print(f"  {scenario_name}: Filtered obstacles: {filtered_obstacles}")
        print(f"  {scenario_name}: Reduction: {reduction:.1f}%")
        
        return True
        
    except Exception as e:
        print(f"  {scenario_name}: Error processing - {str(e)}")
        return False


def main():
    """
    Main function to process multiple scenarios in parallel
    """
    CONFIG = {
        "base_dir": "/home/yuan/Risk/logs",
        "length_range": (-30, 40),  # Longitudinal range: behind (-30) to ahead (+40) of ego
        "width_range": (-30, 30),   # Lateral range: left (-30) to right (+30) of ego
        "process_all": True,  # Set to True to process all scenarios, False to process specific ones
        "scenarios": ["ARG_Carcarana-1_8_T-1"],  # Only used if process_all is False
        "num_cpus": 12  # Number of parallel workers
    }

    base_dir = CONFIG["base_dir"]
    length_range = CONFIG["length_range"]
    width_range = CONFIG["width_range"]
    process_all = CONFIG["process_all"]
    scenarios = CONFIG["scenarios"]
    num_cpus = CONFIG["num_cpus"]

    # Get list of scenarios to process
    if process_all:
        scenarios = [d for d in os.listdir(base_dir) 
                    if os.path.isdir(os.path.join(base_dir, d))]
        print(f"Found {len(scenarios)} scenarios to process")
    else:
        print(f"Processing {len(scenarios)} specified scenarios")

    print(f"Using rectangular filter: length {length_range}, width {width_range}")
    print(f"Starting parallel processing with {num_cpus} workers...")

    # Process scenarios in parallel
    with concurrent.futures.ThreadPoolExecutor(max_workers=num_cpus) as executor:
        results = list(executor.map(lambda scenario: process_single_scenario(base_dir, scenario, length_range, width_range), scenarios))

    # Print summary
    successful = sum(1 for result in results if result)
    total = len(results)
    print(f"\nProcessing complete!")
    print(f"Successfully processed: {successful}/{total} scenarios")
    print(f"Failed/Skipped: {total - successful}/{total} scenarios")


if __name__ == "__main__":
    main()