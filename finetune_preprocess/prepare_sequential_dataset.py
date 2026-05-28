"""
Prepare sequential image datasets for VLM analysis
Combines multiple timestep images to show motion and trajectory changes
Creates datasets with 2, 3, 4, 5, and 6 image sequences

Location: Data_collection/finetune_preprocess/
"""

import os
import glob
import re
from pathlib import Path
from PIL import Image
import numpy as np
from typing import List, Tuple, Dict
import argparse

# ===============================================================
# 🔧 CONFIGURATION
# ===============================================================

# Input and output paths
LOGS_DIR = "/home/yuan/Risk/logs_new"
OUTPUT_BASE_PATH = "/home/yuan/Risk/logs_new"

# Sequence configurations
SEQUENCE_LENGTHS = [5]  # Number of images to combine
SEQUENCE_STEP = 1  # Step between sequences (1 = consecutive, 2 = every other, etc.)

# Output behavior configuration
CLEAN_OUTPUT = True  # Set to True to delete old sequential images, False to keep them

# ===============================================================

def get_image_timestep(image_path: str) -> int:
    """Extract timestep number from image filename"""
    filename = os.path.basename(image_path)
    match = re.search(r'_(\d+)\.png$', filename)
    return int(match.group(1)) if match else None

def sort_images_by_timestep(image_paths: List[str]) -> List[str]:
    """Sort image paths by timestep number"""
    def sort_key(path):
        timestep = get_image_timestep(path)
        return timestep if timestep is not None else float('inf')
    
    return sorted(image_paths, key=sort_key)

def create_sequential_image(images: List[str], sequence_length: int, output_path: str) -> bool:
    """
    Create a combined sequential image from multiple timestep images
    
    Args:
        images: List of image paths to combine
        sequence_length: Number of images in the sequence
        output_path: Path to save the combined image
    
    Returns:
        bool: True if successful, False otherwise
    """
    try:
        # Load images
        loaded_images = []
        
        for img_path in images[:sequence_length]:
            if os.path.exists(img_path):
                img = Image.open(img_path)
                loaded_images.append(img)
            else:
                print(f"⚠️  Image not found: {img_path}")
                return False
        
        if not loaded_images:
            return False
        
        # Get dimensions from first image
        first_img = loaded_images[0]
        img_width, img_height = first_img.size
        
        # Calculate combined image dimensions
        combined_width = img_width * len(loaded_images)
        combined_height = img_height
        
        # Create combined image
        combined_image = Image.new('RGB', (combined_width, combined_height), 'white')
        
        # Place images side by side
        for i, img in enumerate(loaded_images):
            x = i * img_width
            combined_image.paste(img, (x, 0))
        
        # Save combined image
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        combined_image.save(output_path, 'PNG')
        
        return True
        
    except Exception as e:
        print(f"❌ Error creating sequential image: {e}")
        return False

def process_scenario_sequential(scenario_path: str, sequence_length: int, clean_output: bool = False) -> Dict[str, any]:
    """
    Process a single scenario to create sequential images
    
    Args:
        scenario_path: Path to the scenario directory
        sequence_length: Number of images to combine in each sequence
        clean_output: If True, delete existing sequential images before creating new ones
    
    Returns:
        Dict with processing results
    """
    scenario_name = os.path.basename(scenario_path)
    plots_dir = os.path.join(scenario_path, "plots_resampled")  # Use plots folder
    
    if not os.path.exists(plots_dir):
        return {
            'scenario': scenario_name,
            'success': False,
            'error': 'No plots directory found',
            'sequences_created': 0
        }
    
    # Get all PNG files and sort by timestep
    image_files = glob.glob(os.path.join(plots_dir, "*.png"))
    image_files = sort_images_by_timestep(image_files)
    
    if len(image_files) < sequence_length:
        return {
            'scenario': scenario_name,
            'success': False,
            'error': f'Not enough images ({len(image_files)}) for sequence length {sequence_length}',
            'sequences_created': 0
        }
    
    # Create output directory
    output_dir = os.path.join(scenario_path, f"sequential{sequence_length}")
    os.makedirs(output_dir, exist_ok=True)
    
    # Clean existing sequential images if requested
    if clean_output:
        existing_files = glob.glob(os.path.join(output_dir, "*.png"))
        if existing_files:
            print(f"   🗑️  Cleaning {len(existing_files)} existing sequential images...")
            for old_file in existing_files:
                try:
                    os.remove(old_file)
                except Exception as e:
                    print(f"   ⚠️  Warning: Could not delete {os.path.basename(old_file)}: {e}")
            print(f"   ✅ Cleaned output directory")
    
    sequences_created = 0
    total_sequences = len(image_files) - sequence_length + 1
    
    print(f"📊 Processing {scenario_name}: {len(image_files)} images → {total_sequences} sequences")
    
    # Create sequences with sliding window
    for i in range(0, len(image_files) - sequence_length + 1, SEQUENCE_STEP):
        sequence_images = image_files[i:i + sequence_length]
        
        # Create output filename
        first_timestep = get_image_timestep(sequence_images[0])
        last_timestep = get_image_timestep(sequence_images[-1])
        
        if first_timestep is not None and last_timestep is not None:
            output_filename = f"seq{sequence_length}_{first_timestep}-{last_timestep}.png"
        else:
            output_filename = f"seq{sequence_length}_{i:03d}.png"
        
        output_path = os.path.join(output_dir, output_filename)
        
        # Create the sequential image
        if create_sequential_image(sequence_images, sequence_length, output_path):
            sequences_created += 1
            if sequences_created % 10 == 0:
                print(f"   ✅ Created {sequences_created}/{total_sequences} sequences")
    
    return {
        'scenario': scenario_name,
        'success': True,
        'sequences_created': sequences_created,
        'total_images': len(image_files),
        'output_directory': output_dir
    }

def process_all_scenarios(sequence_length: int, clean_output: bool = False) -> List[Dict[str, any]]:
    """
    Process all scenarios in logs_new to create sequential images
    
    Args:
        sequence_length: Number of images to combine in each sequence
        clean_output: If True, delete existing sequential images before creating new ones
    
    Returns:
        List of processing results for each scenario
    """
    print(f"🚀 Processing all scenarios with sequence length {sequence_length}")
    print(f"📁 Source: {LOGS_DIR}")
    print(f"📊 Sequence length: {sequence_length}")
    print(f"📈 Step size: {SEQUENCE_STEP}")
    print("=" * 60)
    
    # Get all scenario directories
    scenario_dirs = []
    for item in os.listdir(LOGS_DIR):
        item_path = os.path.join(LOGS_DIR, item)
        if os.path.isdir(item_path) and os.path.exists(os.path.join(item_path, "plots")):
            scenario_dirs.append(item_path)
    
    scenario_dirs.sort()
    print(f"📋 Found {len(scenario_dirs)} scenarios to process")
    
    results = []
    
    for i, scenario_path in enumerate(scenario_dirs, 1):
        scenario_name = os.path.basename(scenario_path)
        print(f"\n[{i}/{len(scenario_dirs)}] Processing: {scenario_name}")
        
        result = process_scenario_sequential(scenario_path, sequence_length, clean_output)
        results.append(result)
        
        if result['success']:
            print(f"   ✅ Success: {result['sequences_created']} sequences created")
        else:
            print(f"   ❌ Failed: {result['error']}")
    
    return results

def main():
    """Main function to process all sequence lengths"""
    parser = argparse.ArgumentParser(description='Prepare sequential image datasets')
    parser.add_argument('--sequence-length', type=int, choices=SEQUENCE_LENGTHS, 
                       help='Specific sequence length to process')
    
    args = parser.parse_args()
    
    # Use the configuration variable instead of command line argument
    clean_output = CLEAN_OUTPUT
    
    if args.sequence_length:
        # Process specific sequence length
        sequence_length = args.sequence_length
        clean_mode = "CLEAN" if clean_output else "CONTINUOUS"
        print(f"🔧 Mode: {clean_mode} (Sequential images will be {'replaced' if clean_output else 'added to existing folder'})")
        
        results = process_all_scenarios(sequence_length, clean_output)
        
        # Print summary
        successful = [r for r in results if r['success']]
        total_sequences = sum(r['sequences_created'] for r in successful)
        
        print(f"\n📊 SUMMARY FOR SEQUENCE LENGTH {sequence_length}:")
        print(f"   ✅ Successful scenarios: {len(successful)}/{len(results)}")
        print(f"   📸 Total sequences created: {total_sequences}")
    else:
        # Process all sequence lengths
        clean_mode = "CLEAN" if clean_output else "CONTINUOUS"
        print(f"🔧 Mode: {clean_mode} (Sequential images will be {'replaced' if clean_output else 'added to existing folder'})")
        
        all_results = {}
        for seq_len in SEQUENCE_LENGTHS:
            print(f"\n{'='*80}")
            print(f"🎯 PROCESSING SEQUENCE LENGTH: {seq_len}")
            print(f"{'='*80}")
            
            results = process_all_scenarios(seq_len, clean_output)
            all_results[seq_len] = results
            
            # Print summary
            successful = [r for r in results if r['success']]
            total_sequences = sum(r['sequences_created'] for r in successful)
            
            print(f"\n📊 SUMMARY FOR SEQUENCE LENGTH {seq_len}:")
            print(f"   ✅ Successful scenarios: {len(successful)}/{len(results)}")
            print(f"   📸 Total sequences created: {total_sequences}")
        
        # Final summary
        print(f"\n{'='*80}")
        print("🎊 FINAL SUMMARY")
        print(f"{'='*80}")
        
        for seq_len in SEQUENCE_LENGTHS:
            results = all_results[seq_len]
            successful = [r for r in results if r['success']]
            total_sequences = sum(r['sequences_created'] for r in successful)
            print(f"   📊 Sequential{seq_len}: {len(successful)} scenarios, {total_sequences} sequences")

if __name__ == "__main__":
    main()
