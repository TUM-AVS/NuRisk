#!/usr/bin/env python3
"""
Prepare cleaned dataset with images for Qwen2-VL fine-tuning
- Clean dataset (filter valid risk scores 0-5)
- Copy all referenced images to a centralized images folder
- Create train/eval splits with updated image paths
- Generate image path mapping
"""

import json
import os
import shutil
import random
import argparse
from pathlib import Path
from typing import List, Dict, Any, Set
from collections import defaultdict

def validate_entry(entry):
    """Validate a single dataset entry"""
    # Check if entry has required fields
    if "image" not in entry or "conversations" not in entry:
        return False, "Missing image or conversations"
    
    # Check conversations format
    conversations = entry.get("conversations", [])
    if len(conversations) != 2:
        return False, f"Invalid conversation count: {len(conversations)}"
    
    # Check conversation keys
    for i, conv in enumerate(conversations):
        if "from" not in conv or "value" not in conv:
            return False, f"Missing from/value in conversation {i}"
    
    # Check if it's human-gpt pair
    if conversations[0].get("from") != "human" or conversations[1].get("from") != "gpt":
        return False, "Invalid conversation roles"
    
    # Validate GPT response contains valid risk score
    gpt_response = conversations[1].get("value", "")
    try:
        response_data = json.loads(gpt_response)
        
        # Check for risk assessment
        if "risk_assessment" not in response_data:
            return False, "Missing risk_assessment in GPT response"
        
        risk_assessment = response_data["risk_assessment"]
        overall_risk_score = risk_assessment.get("overall_risk_score")
        
        # Validate risk score
        if overall_risk_score is None:
            return False, "Missing overall_risk_score"
        
        if not isinstance(overall_risk_score, int):
            return False, f"Invalid risk score type: {type(overall_risk_score)}"
        
        if overall_risk_score < 0 or overall_risk_score > 5:
            return False, f"Invalid risk score value: {overall_risk_score}"
        
        return True, "Valid"
        
    except json.JSONDecodeError as e:
        return False, f"Invalid JSON in GPT response: {e}"
    except Exception as e:
        return False, f"Error validating entry: {e}"

def collect_all_image_paths(dataset_dir: str) -> Set[str]:
    """Collect all unique image paths from all dataset files"""
    print("📊 Collecting all image paths from dataset...")
    
    all_image_paths = set()
    json_files = list(Path(dataset_dir).glob("*_qwen_finetune.json"))
    
    for json_file in json_files:
        try:
            with open(json_file, 'r') as f:
                data = json.load(f)
            
            entries = data.get("entries", [])
            for entry in entries:
                # Only collect from valid entries
                is_valid, _ = validate_entry(entry)
                if is_valid and "image" in entry:
                    image_path = entry["image"]
                    all_image_paths.add(image_path)
                    
        except Exception as e:
            print(f"   ❌ Error reading {json_file}: {e}")
    
    print(f"   📋 Found {len(all_image_paths)} unique image paths")
    return all_image_paths

def copy_images_to_centralized_folder(image_paths: Set[str], base_dir: str, output_images_dir: str) -> Dict[str, str]:
    """Copy all images to centralized folder and create path mapping"""
    print(f"\n📁 Copying images to {output_images_dir}...")
    
    os.makedirs(output_images_dir, exist_ok=True)
    path_mapping = {}
    copied_count = 0
    missing_count = 0
    
    for image_path in image_paths:
        # Convert relative path to absolute path
        if image_path.startswith("images/"):
            # Already in images format, convert to logs_new for source
            source_path = os.path.join(base_dir, image_path.replace("images/", "logs_new/"))
        elif image_path.startswith("logs_new/"):
            source_path = os.path.join(base_dir, image_path)
        else:
            # Assume it's relative to logs_new
            source_path = os.path.join(base_dir, "logs_new", image_path)
        
        # Create flattened filename for destination
        # Convert: images/SCENARIO/sequential5/image.png -> SCENARIO_image.png
        if image_path.startswith("images/"):
            path_parts = image_path.split("/")
            if len(path_parts) >= 4:  # images/SCENARIO/sequential5/image.png
                scenario = path_parts[1]
                filename = path_parts[-1]
                flattened_name = f"{scenario}_{filename}"
            else:
                flattened_name = os.path.basename(image_path)
        else:
            # Handle other formats
            path_parts = image_path.replace("logs_new/", "").split("/")
            if len(path_parts) >= 3:  # SCENARIO/sequential5/image.png
                scenario = path_parts[0]
                filename = path_parts[-1]
                flattened_name = f"{scenario}_{filename}"
            else:
                flattened_name = os.path.basename(image_path)
        
        dest_path = os.path.join(output_images_dir, flattened_name)
        new_image_path = f"images/{flattened_name}"
        
        # Copy image if source exists
        if os.path.exists(source_path):
            try:
                shutil.copy2(source_path, dest_path)
                path_mapping[image_path] = new_image_path
                copied_count += 1
                
                if copied_count % 1000 == 0:
                    print(f"   📋 Copied {copied_count} images...")
                    
            except Exception as e:
                print(f"   ❌ Error copying {source_path}: {e}")
                missing_count += 1
        else:
            print(f"   ⚠️  Missing source: {source_path}")
            missing_count += 1
    
    print(f"   ✅ Successfully copied: {copied_count} images")
    print(f"   ❌ Missing/failed: {missing_count} images")
    
    return path_mapping

def clean_and_process_dataset_file(input_file: str, path_mapping: Dict[str, str]) -> List[Dict[str, Any]]:
    """Clean a dataset file and update image paths"""
    try:
        with open(input_file, 'r') as f:
            data = json.load(f)
    except Exception as e:
        print(f"   ❌ Error loading {input_file}: {e}")
        return []
    
    original_entries = data.get("entries", [])
    cleaned_entries = []
    
    for entry in original_entries:
        # Validate entry
        is_valid, reason = validate_entry(entry)
        
        if is_valid:
            # Update image path using mapping
            original_image_path = entry.get("image", "")
            if original_image_path in path_mapping:
                entry["image"] = path_mapping[original_image_path]
                # Add scenario metadata if not present
                if "scenario" not in entry and "metadata" in data:
                    entry["scenario"] = data["metadata"].get("scenario", "unknown")
                cleaned_entries.append(entry)
            else:
                print(f"   ⚠️  Image path not found in mapping: {original_image_path}")
    
    return cleaned_entries

def create_train_eval_split(entries: List[Dict[str, Any]], train_ratio: float = 0.9) -> tuple:
    """Split entries into train and eval sets"""
    # Shuffle entries for random split
    random.shuffle(entries)
    
    # Calculate split point
    split_point = int(len(entries) * train_ratio)
    
    train_entries = entries[:split_point]
    eval_entries = entries[split_point:]
    
    return train_entries, eval_entries

def save_dataset_split(entries: List[Dict[str, Any]], output_path: str, split_name: str):
    """Save dataset split to JSON file"""
    output_file = os.path.join(output_path, f"{split_name}.json")
    
    with open(output_file, 'w') as f:
        json.dump(entries, f, indent=2, ensure_ascii=False)
    
    print(f"   📁 Saved {len(entries)} entries to {split_name}.json")

def create_dataset_stats(train_entries: List[Dict[str, Any]], eval_entries: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Create dataset statistics"""
    # Count scenarios
    train_scenarios = set(entry.get('scenario', 'unknown') for entry in train_entries)
    eval_scenarios = set(entry.get('scenario', 'unknown') for entry in eval_entries)
    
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
    """Main function to prepare cleaned dataset with images"""
    # Set random seed for reproducibility
    random.seed(42)
    
    # CLI arguments
    parser = argparse.ArgumentParser(description="Prepare cleaned dataset with centralized images")
    parser.add_argument("--input_dir", type=str, 
                       default="/home/yuan/Risk/qwen_finetune_888_cleaned",
                       help="Input directory with cleaned dataset files")
    parser.add_argument("--base_dir", type=str,
                       default="/home/yuan/Risk",
                       help="Base directory containing logs_new folder")
    parser.add_argument("--output_dir", type=str,
                       default="/home/yuan/Risk/qwen_finetune_888_cleaned_splits",
                       help="Output directory for splits and images")
    parser.add_argument("--train_ratio", type=float, default=0.9,
                       help="Ratio of data for training (e.g., 0.9 for 90% train, 10% eval)")
    
    args = parser.parse_args()
    
    print("🚀 Preparing Cleaned Dataset with Centralized Images")
    print("=" * 60)
    print(f"📂 Input directory: {args.input_dir}")
    print(f"📂 Base directory: {args.base_dir}")
    print(f"📁 Output directory: {args.output_dir}")
    print(f"📊 Train ratio: {args.train_ratio}")
    
    # Create output directories
    os.makedirs(args.output_dir, exist_ok=True)
    output_images_dir = os.path.join(args.output_dir, "images")
    
    # Step 1: Collect all image paths from valid entries
    all_image_paths = collect_all_image_paths(args.input_dir)
    
    if not all_image_paths:
        print("❌ No valid image paths found!")
        return
    
    # Step 2: Copy images to centralized folder
    path_mapping = copy_images_to_centralized_folder(all_image_paths, args.base_dir, output_images_dir)
    
    # Save path mapping for reference
    mapping_file = os.path.join(args.output_dir, "image_path_mapping.json")
    with open(mapping_file, 'w') as f:
        json.dump(path_mapping, f, indent=2)
    print(f"📋 Saved image path mapping to {mapping_file}")
    
    # Step 3: Process all dataset files and collect cleaned entries
    print(f"\n🧹 Processing dataset files...")
    json_files = list(Path(args.input_dir).glob("*_qwen_finetune.json"))
    all_cleaned_entries = []
    
    for json_file in json_files:
        filename = json_file.name
        print(f"   📁 Processing {filename}...")
        
        cleaned_entries = clean_and_process_dataset_file(str(json_file), path_mapping)
        all_cleaned_entries.extend(cleaned_entries)
        
        print(f"      ✅ Added {len(cleaned_entries)} valid entries")
    
    if not all_cleaned_entries:
        print("❌ No valid entries found after cleaning!")
        return
    
    print(f"\n📊 Total cleaned entries: {len(all_cleaned_entries)}")
    
    # Step 4: Create train/eval splits
    print(f"\n📊 Creating train/eval splits...")
    train_entries, eval_entries = create_train_eval_split(all_cleaned_entries, args.train_ratio)
    
    print(f"   📈 Train entries: {len(train_entries)}")
    print(f"   📉 Eval entries: {len(eval_entries)}")
    
    # Step 5: Save splits
    print(f"\n💾 Saving dataset splits...")
    save_dataset_split(train_entries, args.output_dir, "train")
    save_dataset_split(eval_entries, args.output_dir, "eval")
    
    # Step 6: Create and save statistics
    stats = create_dataset_stats(train_entries, eval_entries)
    stats_file = os.path.join(args.output_dir, "dataset_stats.json")
    
    with open(stats_file, 'w') as f:
        json.dump(stats, f, indent=2)
    
    print(f"\n📊 Dataset Statistics:")
    print("=" * 50)
    print(f"Total samples: {stats['total_samples']:,}")
    print(f"Train samples: {stats['train_samples']:,}")
    print(f"Eval samples: {stats['eval_samples']:,}")
    print(f"Total scenarios: {stats['total_scenarios']}")
    print(f"Train scenarios: {stats['train_scenarios']}")
    print(f"Eval scenarios: {stats['eval_scenarios']}")
    
    print(f"\n✅ Dataset preparation completed!")
    print(f"📁 Files created in {args.output_dir}:")
    print(f"   • train.json ({len(train_entries):,} entries)")
    print(f"   • eval.json ({len(eval_entries):,} entries)")
    print(f"   • images/ ({len(path_mapping):,} images)")
    print(f"   • image_path_mapping.json")
    print(f"   • dataset_stats.json")
    
    print(f"\n🎯 Ready for training with:")
    print(f"   • Clean dataset with valid risk scores (0-5)")
    print(f"   • Centralized images in images/ folder")
    print(f"   • Updated image paths in train/eval JSONs")

if __name__ == "__main__":
    main()
