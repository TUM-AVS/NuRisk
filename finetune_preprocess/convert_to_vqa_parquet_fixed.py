#!/usr/bin/env python3
"""
Convert Qwen FIXED Dataset to VQA Parquet Format with Proper Image Handling
Creates proper HuggingFace dataset with viewable images in dataset viewer
"""

import os
import json
import pandas as pd
import argparse
from pathlib import Path
from typing import List, Dict, Any
from datasets import Dataset, DatasetDict, Features, Value, Image
import shutil

# ===============================================================
# 🔧 CONFIGURATION  
# ===============================================================
DATASET_DIR = "/path/to/qwen_finetune_output"
SPLITS_DIR = os.path.join(DATASET_DIR, "dataset_splits")
IMAGES_DIR = os.path.join(DATASET_DIR, "images")  # Centralized images
OUTPUT_DIR = os.path.join(DATASET_DIR, "hf_dataset")  # HuggingFace format
# ===============================================================

def load_conversational_data(json_file: str) -> List[Dict[str, Any]]:
    """Load conversational format JSON data"""
    print(f"📋 Loading {json_file}...")
    
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Handle both formats: direct list or nested under "entries"
    if isinstance(data, list):
        entries = data
    elif isinstance(data, dict) and "entries" in data:
        entries = data["entries"]
    else:
        entries = data
    
    print(f"   ✅ Loaded {len(entries)} entries")
    return entries

def get_centralized_image_path(original_path: str, images_dir: str) -> str:
    """Convert original path to centralized image path"""
    
    # Handle different path formats
    if original_path.startswith("images/"):
        # Already centralized
        centralized_filename = os.path.basename(original_path)
    elif "sequential5/" in original_path:
        # Extract scenario and filename from original path
        # e.g., "logs_new/<scenario_name>/sequential5/seq5_10-30.png"
        parts = original_path.split("/")
        if len(parts) >= 2:
            # Find the scenario part (tfrecord-XXXXX-of-01000)
            scenario = None
            for part in parts:
                if part.startswith("tfrecord-") and "-of-" in part:
                    scenario = part
                    break
            
            if scenario and "seq5_" in original_path:
                filename = os.path.basename(original_path)
                centralized_filename = f"{scenario}_{filename}"
            else:
                centralized_filename = os.path.basename(original_path)
        else:
            centralized_filename = os.path.basename(original_path)
    else:
        # Other formats - just use basename
        centralized_filename = os.path.basename(original_path)
    
    # Check if the centralized image exists
    centralized_path = os.path.join(images_dir, centralized_filename)
    if os.path.exists(centralized_path):
        return centralized_filename  # Return relative path
    else:
        # Fallback - try to find a matching image
        if os.path.exists(images_dir):
            for img_file in os.listdir(images_dir):
                if img_file.endswith('.png') and any(part in img_file for part in original_path.split('/')):
                    return img_file
        
        # If not found, return the basename anyway (will be handled later)
        return centralized_filename

def extract_answer_components(gpt_response: str) -> Dict[str, Any]:
    """Extract key components from GPT JSON response"""
    try:
        response_data = json.loads(gpt_response)
        
        # Extract key information for easier analysis
        risk_assessment = response_data.get("risk_assessment", {})
        final_position = response_data.get("final_rel_position", {})
        
        return {
            "agent_id": response_data.get("agent_id", ""),
            "overall_risk_score": risk_assessment.get("overall_risk_score", -1),
            "risk_level": risk_assessment.get("risk_level", "Unknown"),
            "relative_direction": final_position.get("relative_direction", "Unknown"),
            "reasoning_summary": response_data.get("reasoning_summary", ""),
            "full_response": gpt_response  # Keep full response for complete info
        }
    except:
        # If JSON parsing fails, return basic info
        return {
            "agent_id": "",
            "overall_risk_score": -1,
            "risk_level": "Unknown", 
            "relative_direction": "Unknown",
            "reasoning_summary": "",
            "full_response": gpt_response
        }

def convert_to_vqa_format(entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert conversational entries to VQA format with proper image paths"""
    
    vqa_data = []
    missing_images = set()
    
    for entry in entries:
        original_image_path = entry.get("image", "")
        conversations = entry.get("conversations", [])
        
        if len(conversations) >= 2:
            # Get centralized image path
            image_filename = get_centralized_image_path(original_image_path, IMAGES_DIR)
            full_image_path = os.path.join(IMAGES_DIR, image_filename)
            
            # Check if image exists
            if not os.path.exists(full_image_path):
                missing_images.add(image_filename)
                continue  # Skip entries with missing images
            
            question = conversations[0].get("value", "")
            answer = conversations[1].get("value", "")
            
            # Extract answer components
            answer_components = extract_answer_components(answer)
            
            # Skip invalid risk scores
            if answer_components["overall_risk_score"] < 0 or answer_components["overall_risk_score"] > 5:
                continue
            
            # Clean question (remove <image> token for text analysis)
            question_text = question.replace("<image>\n", "").replace("<image>", "").strip()
            
            vqa_entry = {
                "image": full_image_path,  # Full path for datasets library
                "question": question_text,
                "answer": answer_components["full_response"],  # Full JSON response
                "agent_id": answer_components["agent_id"],
                "risk_score": answer_components["overall_risk_score"],
                "risk_level": answer_components["risk_level"],
                "direction": answer_components["relative_direction"],
                "reasoning": answer_components["reasoning_summary"],
                "scenario": entry.get("scenario", "")
            }
            
            vqa_data.append(vqa_entry)
    
    if missing_images:
        print(f"   ⚠️  Found {len(missing_images)} missing images (entries skipped)")
        if len(missing_images) <= 10:
            print(f"   Examples: {list(missing_images)[:5]}")
    
    print(f"   ✅ Converted to {len(vqa_data)} VQA entries with valid images")
    return vqa_data

def create_hf_dataset(vqa_data: List[Dict[str, Any]], split_name: str) -> Dataset:
    """Create HuggingFace Dataset with proper Image feature"""
    
    # Define features with Image type
    features = Features({
        'image': Image(),  # This enables image viewing in HF dataset viewer
        'question': Value('string'),
        'answer': Value('string'), 
        'agent_id': Value('string'),
        'risk_score': Value('int32'),
        'risk_level': Value('string'),
        'direction': Value('string'),
        'reasoning': Value('string'),
        'scenario': Value('string')
    })
    
    # Create dataset
    dataset = Dataset.from_list(vqa_data, features=features)
    
    print(f"   📊 Created {split_name} dataset: {len(dataset)} examples")
    print(f"   🖼️  Images: {dataset.num_rows} (with proper Image feature)")
    
    return dataset

def create_dataset_card() -> str:
    """Create README.md for the dataset"""
    
    return """---
license: mit
task_categories:
- visual-question-answering
- image-to-text
language:
- en
tags:
- driving
- risk-assessment
- sequential-images
- vqa
- autonomous-driving
size_categories:
- 100K<n<1M
---

# 🚗 NuRisk Sequential Driving Risk Assessment VQA Dataset

A Visual Question Answering (VQA) dataset for sequential driving scene risk assessment. Each sample contains a 5-frame sequential driving image with detailed risk analysis questions and structured JSON responses.

## Dataset Features

- **Sequential Images**: 5-frame temporal sequences (left→right = early→late)  
- **Risk Assessment**: Detailed risk scores (0-5) with explanations
- **VQA Format**: Standard image/question/answer structure
- **Image Viewer Compatible**: Images display properly in HuggingFace dataset viewer
- **Complete Data**: All entries have valid risk scores (no -1 values)

## Dataset Structure

### Columns

- **`image`**: Sequential driving scene image (5 frames combined)
- **`question`**: Risk analysis question for specific agent  
- **`answer`**: Complete JSON response with risk assessment
- **`agent_id`**: Agent identifier being analyzed
- **`risk_score`**: Overall risk score (0=Collision, 5=Negligible)
- **`risk_level`**: Risk category (Low, Medium, High, etc.)
- **`direction`**: Agent direction (front, behind, left, right)
- **`reasoning`**: Natural language explanation
- **`scenario`**: CommonRoad scenario identifier

## Usage

```python
from datasets import load_dataset

# Load the dataset
dataset = load_dataset("your-username/repo-name")

# Access splits
train_data = dataset["train"]
validation_data = dataset["validation"]

# Example usage
for example in train_data:
    image = example["image"]  # PIL Image object
    question = example["question"]
    answer = example["answer"]
    risk_score = example["risk_score"]
```

## Risk Scale

- **0**: Collision Risk (most dangerous)
- **1**: Extreme Risk  
- **2**: High Risk
- **3**: Medium Risk
- **4**: Low Risk
- **5**: Negligible Risk (safest)

---
*Dataset Version: 2.0 - HuggingFace Compatible*
"""

def main():
    """Main conversion function"""
    parser = argparse.ArgumentParser(description="Convert to HuggingFace VQA dataset with proper images")
    parser.add_argument("--output-dir", default=OUTPUT_DIR, help="Output directory for HF dataset")
    
    args = parser.parse_args()
    
    print("🤗 Converting to HuggingFace VQA Dataset with Image Support")
    print("=" * 70)
    
    # Check input files and images
    train_file = os.path.join(SPLITS_DIR, "train.json")
    eval_file = os.path.join(SPLITS_DIR, "eval.json")
    
    if not os.path.exists(train_file):
        print(f"❌ Train file not found: {train_file}")
        return
    
    if not os.path.exists(eval_file):
        print(f"❌ Eval file not found: {eval_file}")
        return
        
    if not os.path.exists(IMAGES_DIR):
        print(f"❌ Images directory not found: {IMAGES_DIR}")
        return
    
    # Check images
    image_files = [f for f in os.listdir(IMAGES_DIR) if f.endswith('.png')]
    print(f"📸 Found {len(image_files):,} images in {IMAGES_DIR}")
    
    # Load and convert data
    print("\n📊 Processing Train Split...")
    train_entries = load_conversational_data(train_file)
    train_vqa = convert_to_vqa_format(train_entries)
    train_dataset = create_hf_dataset(train_vqa, "train")
    
    print("\n📊 Processing Validation Split...")
    eval_entries = load_conversational_data(eval_file)
    eval_vqa = convert_to_vqa_format(eval_entries)
    eval_dataset = create_hf_dataset(eval_vqa, "validation")
    
    # Create DatasetDict
    dataset_dict = DatasetDict({
        "train": train_dataset,
        "validation": eval_dataset
    })
    
    # Save HuggingFace dataset
    print(f"\n💾 Saving HuggingFace dataset to {args.output_dir}")
    os.makedirs(args.output_dir, exist_ok=True)
    
    dataset_dict.save_to_disk(args.output_dir)
    
    # Create README
    readme_content = create_dataset_card()
    readme_file = os.path.join(args.output_dir, "README.md")
    with open(readme_file, 'w', encoding='utf-8') as f:
        f.write(readme_content)
    
    print(f"   ✅ Dataset saved with Image features")
    print(f"   ✅ README created")
    
    # Summary
    print(f"\n🎉 HuggingFace VQA Dataset Ready!")
    print(f"📊 Summary:")
    print(f"   • Train: {len(train_dataset):,} examples")
    print(f"   • Validation: {len(eval_dataset):,} examples")
    print(f"   • Total: {len(train_dataset) + len(eval_dataset):,} examples")
    print(f"   • Output: {args.output_dir}")
    print(f"   • Image Feature: ✅ (viewable in HF dataset viewer)")
    
    print(f"\n🚀 Ready for HuggingFace Hub!")
    print(f"📡 Use: huggingface_hub.upload_folder() or push_to_hub()")

if __name__ == "__main__":
    main()
