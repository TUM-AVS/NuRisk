#!/usr/bin/env python3
"""
Resize images to optimal dimensions for Qwen2.5-VL
Maximizes quality while staying within the 1280 token limit
"""

import os
import sys
import math
import shutil
from PIL import Image
import argparse

# Qwen's parameters
PATCH_SIZE = 28
MAX_TOKENS = 1280
MAX_PIXELS = MAX_TOKENS * PATCH_SIZE * PATCH_SIZE  # 1,003,520 pixels

def calculate_optimal_size(width, height):
    """Calculate optimal resize dimensions maintaining aspect ratio"""
    current_pixels = width * height
    
    if current_pixels <= MAX_PIXELS:
        # Already fits, just round to multiples of 28
        opt_width = (width // PATCH_SIZE) * PATCH_SIZE
        opt_height = (height // PATCH_SIZE) * PATCH_SIZE
        return opt_width, opt_height
    
    # Scale down to fit within MAX_PIXELS
    scale_factor = math.sqrt(MAX_PIXELS / current_pixels)
    
    # Calculate new dimensions
    new_width = int(width * scale_factor)
    new_height = int(height * scale_factor)
    
    # Round down to multiples of 28 (to ensure we don't exceed limit)
    opt_width = (new_width // PATCH_SIZE) * PATCH_SIZE
    opt_height = (new_height // PATCH_SIZE) * PATCH_SIZE
    
    return opt_width, opt_height

def resize_image(input_path, output_path=None, quality=95):
    """Resize a single image to optimal Qwen dimensions"""
    
    if not os.path.exists(input_path):
        print(f"Error: Input file {input_path} does not exist")
        return False
    
    try:
        # Open image
        with Image.open(input_path) as img:
            orig_width, orig_height = img.size
            orig_pixels = orig_width * orig_height
            
            print(f"Original: {orig_width}×{orig_height} = {orig_pixels:,} pixels")
            
            # Calculate optimal dimensions
            opt_width, opt_height = calculate_optimal_size(orig_width, orig_height)
            opt_pixels = opt_width * opt_height
            
            if opt_pixels == orig_pixels:
                print("Image already at optimal size!")
                return True
            
            # Calculate token count
            patches = (opt_width // PATCH_SIZE) * (opt_height // PATCH_SIZE)
            tokens = patches + 2  # +2 for special tokens
            
            print(f"Optimal: {opt_width}×{opt_height} = {opt_pixels:,} pixels")
            print(f"Tokens: {patches} patches + 2 = {tokens} tokens")
            print(f"Scale factor: {math.sqrt(opt_pixels/orig_pixels):.3f}")
            
            # Resize image
            resized_img = img.resize((opt_width, opt_height), Image.Resampling.LANCZOS)
            
            # Generate output path if not provided
            if output_path is None:
                # Smart folder naming based on path structure
                dir_path = os.path.dirname(input_path)
                filename = os.path.basename(input_path)
                
                # Check if it's in a plots folder (single images)
                if '/plots/' in input_path or dir_path.endswith('/plots'):
                    output_dir = os.path.join(dir_path.replace('/plots', '/plots_resize'))
                # Check if it's in a sequential4 folder
                elif '/sequential4/' in input_path or dir_path.endswith('/sequential4'):
                    output_dir = os.path.join(dir_path.replace('/sequential4', '/sequential4_resize'))
                # Check if it's in a sequential5 folder - keep resized in same folder, move originals
                elif '/sequential5/' in input_path or dir_path.endswith('/sequential5'):
                    # Keep resized images in the same sequential5 folder
                    output_dir = dir_path
                # Default fallback
                else:
                    base, ext = os.path.splitext(input_path)
                    output_path = f"{base}_qwen_optimal{ext}"
                    
                if output_path is None:  # Only if we used the smart folder logic
                    # Create output directory if it doesn't exist
                    os.makedirs(output_dir, exist_ok=True)
                    output_path = os.path.join(output_dir, filename)
            
            # Save resized image
            if resized_img.mode == 'RGBA':
                # Convert RGBA to RGB for JPEG compatibility
                rgb_img = Image.new('RGB', resized_img.size, (255, 255, 255))
                rgb_img.paste(resized_img, mask=resized_img.split()[-1])
                rgb_img.save(output_path, quality=quality, optimize=True)
            else:
                resized_img.save(output_path, quality=quality, optimize=True)
            
            # For sequential5 images, move original to sequential5_original folder
            if '/sequential5/' in input_path or os.path.dirname(input_path).endswith('/sequential5'):
                original_dir = os.path.join(os.path.dirname(input_path), 'sequential5_original')
                os.makedirs(original_dir, exist_ok=True)
                original_path = os.path.join(original_dir, os.path.basename(input_path))
                
                # Move original file to backup location
                shutil.move(input_path, original_path)
                print(f"📦 Moved original to: {original_path}")
            
            print(f"✓ Saved: {output_path}")
            return True
            
    except Exception as e:
        print(f"Error processing {input_path}: {e}")
        return False

def process_all_scenarios(logs_dir, quality=95):
    """Process all scenarios in logs_new directory"""
    image_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp'}
    processed_count = 0
    
    print(f"🔍 Scanning {logs_dir} for images...")
    
    # Walk through all subdirectories
    for root, dirs, files in os.walk(logs_dir):
        # Check if we're in a sequential5 directory only
        if root.endswith('/sequential5'):
            folder_type = os.path.basename(root)
            scenario_name = os.path.basename(os.path.dirname(root))
            
            print(f"\n📁 Processing {scenario_name}/{folder_type}/")
            
            # Process all images in this directory
            for filename in files:
                if any(filename.lower().endswith(ext) for ext in image_extensions):
                    input_path = os.path.join(root, filename)
                    print(f"  🖼️  {filename}")
                    
                    if resize_image(input_path, quality=quality):
                        processed_count += 1
    
    print(f"\n✅ Processed {processed_count} images total!")
    return processed_count

def main():
    parser = argparse.ArgumentParser(description="Resize images for optimal Qwen2.5-VL processing")
    parser.add_argument("input", help="Input image file or directory")
    parser.add_argument("-o", "--output", help="Output file/directory (optional)")
    parser.add_argument("-q", "--quality", type=int, default=95, help="JPEG quality (default: 95)")
    parser.add_argument("--batch", action="store_true", help="Process all images in directory")
    parser.add_argument("--all-scenarios", action="store_true", help="Process all scenarios in logs_new directory (searches for sequential5/ folders only)")
    
    args = parser.parse_args()
    
    if args.all_scenarios:
        # Process all scenarios in logs_new
        if not os.path.exists(args.input):
            print(f"Error: Directory {args.input} does not exist")
            return
        
        process_all_scenarios(args.input, args.quality)
        
    elif args.batch or os.path.isdir(args.input):
        # Single directory batch processing
        input_dir = args.input
        output_dir = args.output or f"{input_dir}_qwen_optimal"
        
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        image_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp'}
        
        for filename in os.listdir(input_dir):
            if any(filename.lower().endswith(ext) for ext in image_extensions):
                input_path = os.path.join(input_dir, filename)
                output_path = os.path.join(output_dir, filename)
                
                print(f"\nProcessing: {filename}")
                resize_image(input_path, output_path, args.quality)
    else:
        # Single file processing
        resize_image(args.input, args.output, args.quality)

if __name__ == "__main__":
    main()
