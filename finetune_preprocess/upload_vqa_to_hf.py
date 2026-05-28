#!/usr/bin/env python3
"""
Upload VQA Parquet Dataset to Hugging Face Hub
Simple script to upload the VQA-formatted Parquet dataset
"""

import os
import argparse
from pathlib import Path
from huggingface_hub import HfApi, create_repo, upload_folder, login
import shutil

# ===============================================================
# 🔧 CONFIGURATION
# ===============================================================
VQA_DIR = "/path/to/qwen_finetune_output/vqa_parquet"
IMAGES_DIR = "/path/to/qwen_finetune_output/images"
# ===============================================================

def prepare_vqa_upload(temp_dir: str):
    """Prepare VQA dataset for upload"""
    temp_path = Path(temp_dir)
    temp_path.mkdir(parents=True, exist_ok=True)
    
    print(f"📁 Preparing VQA dataset in: {temp_dir}")
    
    # Copy Parquet files and metadata
    if os.path.exists(VQA_DIR):
        print("📊 Copying VQA Parquet files...")
        for file in ["train.parquet", "validation.parquet", "dataset_info.json", "README.md"]:
            src = os.path.join(VQA_DIR, file)
            dst = os.path.join(temp_dir, file)
            if os.path.exists(src):
                shutil.copy2(src, dst)
                file_size = os.path.getsize(src) / (1024*1024)  # MB
                print(f"   ✅ {file} ({file_size:.1f} MB)")
    
    # Copy images directory
    if os.path.exists(IMAGES_DIR):
        print("🖼️  Copying images directory...")
        dst_images = os.path.join(temp_dir, "images")
        
        # For large datasets, you might want to create a symlink instead of copying
        # But for Hugging Face upload, we need actual files
        shutil.copytree(IMAGES_DIR, dst_images, dirs_exist_ok=True)
        
        # Count images
        image_count = len([f for f in os.listdir(dst_images) if f.endswith('.png')])
        images_size = sum(os.path.getsize(os.path.join(dst_images, f)) 
                         for f in os.listdir(dst_images) if f.endswith('.png'))
        images_size_gb = images_size / (1024*1024*1024)  # GB
        print(f"   ✅ {image_count:,} images ({images_size_gb:.1f} GB)")
    
    return True

def upload_vqa_dataset(repo_name: str, temp_dir: str, private: bool = False):
    """Upload VQA dataset to Hugging Face"""
    
    try:
        # Create repository
        print(f"🚀 Creating dataset repository: {repo_name}")
        create_repo(
            repo_id=repo_name,
            repo_type="dataset",
            private=private,
            exist_ok=True
        )
        print("   ✅ Repository created/verified")
        
        # Upload folder
        print(f"📤 Uploading VQA dataset to {repo_name}...")
        print("   ⚠️  This will take time for the images directory...")
        
        upload_folder(
            folder_path=temp_dir,
            repo_id=repo_name,
            repo_type="dataset",
            commit_message="Upload NuRisk Sequential Driving VQA Dataset (Parquet format)",
            ignore_patterns=["*.tmp", "*.log"]  # Ignore temp files
        )
        
        print("✅ Upload completed successfully!")
        print(f"🔗 Dataset URL: https://huggingface.co/datasets/{repo_name}")
        
        return True
        
    except Exception as e:
        print(f"❌ Upload failed: {e}")
        return False

def main():
    """Main upload function"""
    parser = argparse.ArgumentParser(description="Upload VQA Parquet dataset to Hugging Face")
    parser.add_argument("--repo-name", required=True, 
                       help="Repository name (e.g., username/nurisk-vqa)")
    parser.add_argument("--temp-dir", default="./temp_vqa_upload", 
                       help="Temporary directory for preparing upload")
    parser.add_argument("--private", action="store_true", 
                       help="Make repository private")
    parser.add_argument("--skip-login", action="store_true", 
                       help="Skip HF login (if already authenticated)")
    
    args = parser.parse_args()
    
    print("🤗 Hugging Face VQA Dataset Uploader")
    print("=" * 50)
    
    # Login if needed
    if not args.skip_login:
        print("🔐 Please login to Hugging Face...")
        try:
            login()
        except Exception as e:
            print(f"❌ Login failed: {e}")
            return
    
    # Check source directories
    if not os.path.exists(VQA_DIR):
        print(f"❌ VQA directory not found: {VQA_DIR}")
        print("💡 Run convert_to_vqa_parquet.py first to create VQA format")
        return
    
    if not os.path.exists(IMAGES_DIR):
        print(f"❌ Images directory not found: {IMAGES_DIR}")
        return
    
    try:
        # Prepare upload
        print(f"\n📦 Preparing dataset for upload...")
        prepare_vqa_upload(args.temp_dir)
        
        # Show summary
        temp_path = Path(args.temp_dir)
        train_parquet = temp_path / "train.parquet"
        val_parquet = temp_path / "validation.parquet"
        
        if train_parquet.exists() and val_parquet.exists():
            train_size = train_parquet.stat().st_size / (1024*1024)  # MB
            val_size = val_parquet.stat().st_size / (1024*1024)  # MB
            
            print(f"\n📊 Dataset Summary:")
            print(f"   • Train: {train_size:.1f} MB")
            print(f"   • Validation: {val_size:.1f} MB")
            print(f"   • Repository: {args.repo_name}")
            print(f"   • Private: {args.private}")
        
        # Confirm upload
        confirm = input(f"\n❓ Upload to https://huggingface.co/datasets/{args.repo_name}? (y/N): ")
        if confirm.lower() != 'y':
            print("❌ Upload cancelled")
            return
        
        # Upload to HuggingFace
        success = upload_vqa_dataset(args.repo_name, args.temp_dir, args.private)
        
        if success:
            print(f"\n🎉 SUCCESS! VQA dataset uploaded!")
            print(f"🔗 https://huggingface.co/datasets/{args.repo_name}")
            
            # Show usage example
            print(f"\n💡 Usage:")
            print(f"```python")
            print(f"from datasets import load_dataset")
            print(f"dataset = load_dataset('{args.repo_name}')")
            print(f"train_data = dataset['train']")
            print(f"```")
        
        # Cleanup
        print(f"\n🗑️  Cleaning up...")
        shutil.rmtree(args.temp_dir, ignore_errors=True)
        print("   ✅ Cleanup completed")
        
    except KeyboardInterrupt:
        print(f"\n❌ Upload cancelled by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")

if __name__ == "__main__":
    main()
