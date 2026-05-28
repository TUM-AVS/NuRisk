import pandas as pd
import os
import concurrent.futures


def extract_close_metrics_single_scenario(base_dir, scenario_name):
    """
    Extract relative metrics for obstacles that are in close_dynamic_obstacles.csv for a single scenario.
    
    Args:
        base_dir (str): Base directory containing scenario folders
        scenario_name (str): Name of the scenario folder
    """
    scenario_dir = os.path.join(base_dir, scenario_name)
    
    # Construct file paths
    close_obstacles_path = os.path.join(scenario_dir, "close_dynamic_obstacles.csv")
    relative_metrics_path = os.path.join(scenario_dir, "relative_metrics.csv")
    output_path = os.path.join(scenario_dir, "close_relative_metrics.csv")
    
    # Check if required files exist
    if not os.path.exists(close_obstacles_path):
        print(f"  {scenario_name}: Skipping - close_dynamic_obstacles.csv not found")
        return False
    if not os.path.exists(relative_metrics_path):
        print(f"  {scenario_name}: Skipping - relative_metrics.csv not found")
        return False
    
    try:
        # Read the CSV files
        print(f"  {scenario_name}: Reading CSV files...")
        close_obstacles_df = pd.read_csv(close_obstacles_path)
        relative_metrics_df = pd.read_csv(relative_metrics_path)
        
        # Print initial data info
        print(f"  {scenario_name}: Close obstacles shape: {close_obstacles_df.shape}")
        print(f"  {scenario_name}: Relative metrics shape: {relative_metrics_df.shape}")
        
        # Convert obstacle_id to integer in both dataframes
        close_obstacles_df['obstacle_id'] = close_obstacles_df['obstacle_id'].astype(int)
        relative_metrics_df['obstacle_id'] = relative_metrics_df['obstacle_id'].astype(int)
        
        # Convert timestep to integer in both dataframes
        close_obstacles_df['timestep'] = close_obstacles_df['timestep'].astype(int)
        relative_metrics_df['timestep'] = relative_metrics_df['timestep'].astype(int)
        
        # Get unique obstacle IDs and timesteps from close_obstacles.csv
        close_obstacles = close_obstacles_df[['timestep', 'obstacle_id']].drop_duplicates()
        print(f"  {scenario_name}: Unique close obstacles: {len(close_obstacles)}")
        
        # Create a key for merging
        close_obstacles['key'] = close_obstacles['timestep'].astype(str) + '_' + close_obstacles['obstacle_id'].astype(str)
        relative_metrics_df['key'] = relative_metrics_df['timestep'].astype(str) + '_' + relative_metrics_df['obstacle_id'].astype(str)
        
        # Check if any keys match
        matching_keys = set(close_obstacles['key']).intersection(set(relative_metrics_df['key']))
        print(f"  {scenario_name}: Number of matching keys: {len(matching_keys)}")
        
        # Filter relative metrics to only include close obstacles
        close_metrics = relative_metrics_df[relative_metrics_df['key'].isin(close_obstacles['key'])]
        
        # Remove the temporary key column
        close_metrics = close_metrics.drop('key', axis=1)
        
        # Save filtered data
        print(f"  {scenario_name}: Saving filtered metrics...")
        close_metrics.to_csv(output_path, index=False)
        
        # Print statistics
        total_metrics = len(relative_metrics_df)
        filtered_metrics = len(close_metrics)
        print(f"  {scenario_name}: Original metrics entries: {total_metrics}")
        print(f"  {scenario_name}: Filtered metrics entries: {filtered_metrics}")
        print(f"  {scenario_name}: Reduction: {((total_metrics - filtered_metrics) / total_metrics * 100):.1f}%")
        
        return True
        
    except Exception as e:
        print(f"  {scenario_name}: Error processing metrics: {str(e)}")
        return False


def main():
    """
    Main function to process multiple scenarios in parallel
    """
    CONFIG = {
        "base_dir": "/home/yuan/Risk/logs",
        "process_all": True,  # Set to True to process all scenarios, False to process specific ones
        "scenarios": ["ARG_Carcarana-1_8_T-1"],  # Only used if process_all is False
        "num_cpus": 12  # Number of parallel workers
    }

    base_dir = CONFIG["base_dir"]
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

    # Process scenarios in parallel
    print(f"Starting parallel processing with {num_cpus} workers...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=num_cpus) as executor:
        results = list(executor.map(lambda scenario: extract_close_metrics_single_scenario(base_dir, scenario), scenarios))

    # Print summary
    successful = sum(1 for result in results if result)
    total = len(results)
    print(f"\nProcessing complete!")
    print(f"Successfully processed: {successful}/{total} scenarios")
    print(f"Failed/Skipped: {total - successful}/{total} scenarios")


if __name__ == "__main__":
    main()