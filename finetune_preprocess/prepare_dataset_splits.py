#!/usr/bin/env python3
"""
Prepare dataset splits for Qwen2-VL fine-tuning
Combines all individual scenario JSON files and creates train/eval splits
"""

import json
import os
import random
import argparse
from pathlib import Path
from typing import List, Dict, Any

def load_all_scenarios(dataset_dir: str) -> List[Dict[str, Any]]:
    """Load all scenario JSON files and combine them"""
    dataset_path = Path(dataset_dir)
    all_entries = []
    
    # Find all JSON files (excluding the combined one)
    json_files = [f for f in dataset_path.glob("*_qwen_finetune_fixed.json")]
    
    print(f"Found {len(json_files)} scenario files")
    
    for json_file in json_files:
        try:
            with open(json_file, 'r') as f:
                data = json.load(f)
            
            # Extract entries from each scenario
            if 'entries' in data:
                for entry in data['entries']:
                    # Add scenario metadata
                    entry['scenario'] = data['metadata']['scenario']
                    all_entries.append(entry)
            
            print(f"Loaded {len(data.get('entries', []))} entries from {json_file.name}")
            
        except Exception as e:
            print(f"Error loading {json_file}: {e}")
    
    print(f"Total entries loaded: {len(all_entries)}")
    return all_entries

def create_train_eval_split(entries: List[Dict[str, Any]], train_ratio: float = 0.8) -> tuple:
    """Split entries into train and eval sets"""
    # Shuffle entries
    random.shuffle(entries)
    
    # Calculate split point
    split_point = int(len(entries) * train_ratio)
    
    train_entries = entries[:split_point]
    eval_entries = entries[split_point:]
    
    print(f"Train entries: {len(train_entries)}")
    print(f"Eval entries: {len(eval_entries)}")
    
    return train_entries, eval_entries

def save_dataset_split(entries: List[Dict[str, Any]], output_path: str, split_name: str):
    """Save dataset split to JSON file"""
    output_file = Path(output_path) / f"{split_name}.json"
    
    with open(output_file, 'w') as f:
        json.dump(entries, f, indent=2)
    
    print(f"Saved {len(entries)} entries to {output_file}")

def create_dataset_stats(train_entries: List[Dict[str, Any]], eval_entries: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Create dataset statistics"""
    # Count scenarios
    train_scenarios = set(entry['scenario'] for entry in train_entries)
    eval_scenarios = set(entry['scenario'] for entry in eval_entries)
    
    stats = {
        "total_samples": len(train_entries) + len(eval_entries),
        "train_samples": len(train_entries),
        "eval_samples": len(eval_entries),
        "total_scenarios": len(train_scenarios | eval_scenarios),
        "train_scenarios": len(train_scenarios),
        "eval_scenarios": len(eval_scenarios),
        "scenario_list": sorted(list(train_scenarios | eval_scenarios))
    }
    
    return stats

def main():
    """Main function to prepare dataset splits"""
    # Set random seed for reproducibility
    random.seed(42)
    
    # CLI arguments
    parser = argparse.ArgumentParser(description="Prepare train/eval splits for Qwen2-VL fine-tuning")
    parser.add_argument("--dataset_dir", type=str, default="/path/to/qwen_finetune_output", help="Directory containing per-scenario *_qwen_finetune_fixed.json files")
    parser.add_argument("--output_dir", type=str, default="/path/to/qwen_finetune_output/dataset_splits", help="Directory to write train/eval splits and stats")
    parser.add_argument("--train_ratio", type=float, default=0.8, help="Proportion of samples in the train split (0-1)")
    args = parser.parse_args()
    
    # Paths
    dataset_dir = args.dataset_dir
    output_dir = args.output_dir
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    print("🚀 Preparing Qwen2-VL dataset splits...")
    print("=" * 50)
    
    # Load all scenarios
    all_entries = load_all_scenarios(dataset_dir)
    
    if not all_entries:
        print("❌ No entries found! Check your dataset directory.")
        return
    
    # Create train/eval split
    train_entries, eval_entries = create_train_eval_split(all_entries, train_ratio=args.train_ratio)
    
    # Save splits
    save_dataset_split(train_entries, output_dir, "train")
    save_dataset_split(eval_entries, output_dir, "eval")
    
    # Create and save statistics
    stats = create_dataset_stats(train_entries, eval_entries)
    stats_file = Path(output_dir) / "dataset_stats.json"
    
    with open(stats_file, 'w') as f:
        json.dump(stats, f, indent=2)
    
    print("\n📊 Dataset Statistics:")
    print("=" * 50)
    print(f"Total samples: {stats['total_samples']}")
    print(f"Train samples: {stats['train_samples']}")
    print(f"Eval samples: {stats['eval_samples']}")
    print(f"Total scenarios: {stats['total_scenarios']}")
    print(f"Train scenarios: {stats['train_scenarios']}")
    print(f"Eval scenarios: {stats['eval_scenarios']}")
    
    print(f"\n✅ Dataset splits created in '{output_dir}' directory!")
    print(f"📁 Files created:")
    print(f"  - {output_dir}/train.json")
    print(f"  - {output_dir}/eval.json")
    print(f"  - {output_dir}/dataset_stats.json")

if __name__ == "__main__":
    main()
