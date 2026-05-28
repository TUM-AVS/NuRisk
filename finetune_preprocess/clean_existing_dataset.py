"""
Clean existing Qwen finetune dataset
- Filter entries with valid risk scores (0-5)
- Remove entries with missing or invalid data

Location: Data_collection/finetune_preprocess/
"""

import os
import json
import glob
from pathlib import Path

# ===============================================================
# 🔧 CONFIGURATION
# ===============================================================
INPUT_DIR = "/home/yuan/Risk/qwen_finetune_888"
OUTPUT_DIR = "/home/yuan/Risk/qwen_finetune_888_cleaned"
# ===============================================================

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

def clean_dataset_file(input_file, output_file):
    """Clean a single dataset file"""
    filename = os.path.basename(input_file)
    print(f"\n📁 Processing {filename}...")
    
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception as e:
        print(f"   ❌ Error loading file: {e}")
        return 0, 0
    
    original_entries = data.get("entries", [])
    cleaned_entries = []
    
    stats = {
        "total": len(original_entries),
        "valid": 0,
        "invalid_image": 0,
        "invalid_conversations": 0,
        "invalid_risk_score": 0,
        "invalid_json": 0,
        "other_errors": 0
    }
    
    print(f"   📊 Original entries: {stats['total']}")
    
    for i, entry in enumerate(original_entries):
        # Clean image path
        if "image" in entry:
            entry["image"] = entry["image"]
        
        # Validate entry
        is_valid, reason = validate_entry(entry)
        
        if is_valid:
            cleaned_entries.append(entry)
            stats["valid"] += 1
        else:
            # Categorize the error
            if "image" in reason.lower():
                stats["invalid_image"] += 1
            elif "conversation" in reason.lower() or "from/value" in reason.lower() or "roles" in reason.lower():
                stats["invalid_conversations"] += 1
            elif "risk score" in reason.lower() or "risk_assessment" in reason.lower():
                stats["invalid_risk_score"] += 1
            elif "json" in reason.lower():
                stats["invalid_json"] += 1
            else:
                stats["other_errors"] += 1
            
            if stats["valid"] + sum([stats["invalid_image"], stats["invalid_conversations"], 
                                   stats["invalid_risk_score"], stats["invalid_json"], 
                                   stats["other_errors"]]) <= 5:  # Show first 5 errors
                print(f"      ❌ Entry {i}: {reason}")
    
    # Update metadata
    if "metadata" in data:
        data["metadata"]["total_conversations"] = len(cleaned_entries)
        data["metadata"]["cleaned"] = True
        data["metadata"]["original_count"] = stats["total"]
        data["metadata"]["removed_count"] = stats["total"] - stats["valid"]
    
    # Save cleaned data
    data["entries"] = cleaned_entries
    
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        print(f"   ✅ Cleaned entries: {stats['valid']}")
        print(f"   🗑️  Removed entries: {stats['total'] - stats['valid']}")
        if stats["total"] > 0:
            print(f"   📈 Success rate: {stats['valid']/stats['total']*100:.1f}%")
        
        # Show error breakdown if there are errors
        error_count = stats["total"] - stats["valid"]
        if error_count > 0:
            print(f"   📋 Error breakdown:")
            if stats["invalid_image"] > 0:
                print(f"      • Invalid image: {stats['invalid_image']}")
            if stats["invalid_conversations"] > 0:
                print(f"      • Invalid conversations: {stats['invalid_conversations']}")
            if stats["invalid_risk_score"] > 0:
                print(f"      • Invalid risk score: {stats['invalid_risk_score']}")
            if stats["invalid_json"] > 0:
                print(f"      • Invalid JSON: {stats['invalid_json']}")
            if stats["other_errors"] > 0:
                print(f"      • Other errors: {stats['other_errors']}")
        
        return stats["valid"], stats["total"] - stats["valid"]
        
    except Exception as e:
        print(f"   ❌ Error saving cleaned file: {e}")
        return 0, 0

def clean_all_datasets(input_dir=INPUT_DIR, output_dir=OUTPUT_DIR):
    """Clean all dataset files in the input directory"""
    
    print("🧹 Cleaning Existing Qwen Finetune Dataset")
    print("=" * 60)
    print(f"📂 Input directory: {input_dir}")
    print(f"📁 Output directory: {output_dir}")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Find all JSON files
    json_files = glob.glob(os.path.join(input_dir, "*_qwen_finetune.json"))
    
    if not json_files:
        print("❌ No dataset files found!")
        return
    
    print(f"📊 Found {len(json_files)} dataset files to clean")
    
    total_valid = 0
    total_removed = 0
    files_processed = 0
    
    for input_file in json_files:
        filename = os.path.basename(input_file)
        output_file = os.path.join(output_dir, filename)
        
        valid_count, removed_count = clean_dataset_file(input_file, output_file)
        
        if valid_count > 0:
            total_valid += valid_count
            total_removed += removed_count
            files_processed += 1
    
    print(f"\n🎯 Cleaning Summary")
    print("=" * 40)
    print(f"Files processed: {files_processed}/{len(json_files)}")
    print(f"Total valid entries: {total_valid:,}")
    print(f"Total removed entries: {total_removed:,}")
    if total_valid + total_removed > 0:
        print(f"Overall success rate: {total_valid/(total_valid + total_removed)*100:.1f}%")
    
    print(f"\n✅ Cleaned dataset saved to: {output_dir}")
    print("🔧 Changes made:")
    print("   • Updated image paths: logs_new/ → logs_new/")
    print("   • Filtered valid risk scores: 0-5 only")
    print("   • Removed malformed entries")
    print("   • Validated conversation format")

def test_cleaning():
    """Test the cleaning process on a single file"""
    test_files = glob.glob(os.path.join(INPUT_DIR, "*_qwen_finetune.json"))[:2]
    
    if not test_files:
        print("❌ No test files found")
        return
    
    print("🧪 Testing cleaning process...")
    
    for test_file in test_files:
        filename = os.path.basename(test_file)
        print(f"\n🔍 Testing with {filename}")
        
        # Load and check a few entries
        try:
            with open(test_file, 'r') as f:
                data = json.load(f)
            
            entries = data.get("entries", [])[:3]  # Test first 3 entries
            
            for i, entry in enumerate(entries):
                print(f"   Entry {i+1}:")
                print(f"     Original image: {entry.get('image', 'N/A')}")
                
                cleaned_path = entry.get('image', '')
                print(f"     Cleaned image:  {cleaned_path}")
                
                is_valid, reason = validate_entry(entry)
                print(f"     Valid: {is_valid} ({reason})")
                
        except Exception as e:
            print(f"   ❌ Error testing {filename}: {e}")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        test_cleaning()
    else:
        clean_all_datasets()
