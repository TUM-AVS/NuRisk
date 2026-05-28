# Finetune Preprocessing Pipeline

This directory contains scripts for preprocessing risk assessment data and creating datasets for Vision-Language Model (VLM) fine-tuning, specifically targeting Qwen2-VL models for autonomous driving risk assessment.

## 📋 Overview

The preprocessing pipeline transforms raw CommonRoad scenario data into conversation-based datasets suitable for VLM training. It handles:

- **Risk Assessment Data**: Physics-based safety metrics from autonomous driving scenarios
- **BEV Images**: Bird's Eye View visualizations from driving scenarios 
- **Sequential Analysis**: Multi-timestep trajectory analysis for temporal reasoning
- **Dataset Quality**: Validation, cleaning, and formatting for training

## 🔄 Pipeline Workflow

```mermaid
graph TD
    A[CommonRoad Scenarios] --> B[create_groundtruth_dataset.py]
    B --> C[Sequential Images]
    C --> D[create_sequential_groundtruth_dataset.py]
    D --> E[create_qwen_finetune_dataset.py]
    E --> F[clean_existing_dataset.py]
    F --> G[prepare_cleaned_dataset_with_images.py]
    G --> H[resize_for_qwen.py]
    H --> I[Ready for Training]
```

## 📝 Scripts Description

### 1. `create_groundtruth_dataset.py`
**Purpose**: Create comprehensive ground truth dataset linking BEV images with risk assessments

**Input**: 
- CommonRoad scenario logs (`/home/yuan/Risk/logs_new`)
- Resampled BEV images
- Risk score JSON files

**Output**:
- `groundtruth.json` files per scenario with image-risk mappings

**Key Features**:
- Links resampled images with physics-based risk scores
- Validates risk scores (0.0-5.0 range)
- Extracts agent trajectories and collision metrics

### 2. `create_sequential_groundtruth_dataset.py`
**Purpose**: Create temporal datasets using sequential image sets (sequential5)

**Input**:
- Sequential images from `sequential5/` directories
- Distance data from multiple timesteps

**Output**:
- `sequential_groundtruth.json` with multi-timestep analysis

**Key Features**:
- Combines distance data from frames 1-4 with complete frame 5 data
- Handles agent trajectories across time
- Supports temporal reasoning tasks

### 3. `create_qwen_finetune_dataset.py`
**Purpose**: Convert ground truth data into Qwen conversation format

**Input**: 
- `sequential_groundtruth.json` files
- Associated BEV images

**Output**:
- `qwen_conversations.json` in training format
- Conversation pairs (human question → assistant answer)

**Key Features**:
- Generates diverse risk assessment questions
- Creates structured conversation format
- Handles multiple agents per scenario
- Includes temporal distance analysis

**Sample Conversation**:
```json
{
  "image": "path/to/bev_image.png",
  "conversations": [
    {
      "from": "human",
      "value": "Analyze the risk level for Agent 2 in this autonomous driving scenario..."
    },
    {
      "from": "gpt", 
      "value": "Risk Assessment for Agent 2:\n\nRisk Level: 3.2/5.0..."
    }
  ]
}
```

### 4. `clean_existing_dataset.py`
**Purpose**: Clean and validate existing Qwen datasets

**Input**: Raw Qwen conversation datasets
**Output**: Cleaned datasets with valid entries only

**Validation Criteria**:
- Risk scores in valid range (0-5)
- Complete conversation pairs
- Valid image references
- Proper JSON structure

### 5. `prepare_cleaned_dataset_with_images.py`
**Purpose**: Prepare production-ready dataset with centralized images

**Input**: 
- Cleaned conversation datasets
- Distributed image files

**Output**:
- Consolidated `images/` directory
- Updated dataset with corrected paths
- Train/eval splits
- Image path mapping

**Key Features**:
- Centralizes all referenced images
- Creates train/validation splits (default 90/10)
- Updates image paths in conversations
- Removes entries with missing images

### 6. `prepare_sequential_dataset.py`
**Purpose**: Create sequential image combinations for temporal analysis

**Input**: Individual timestep images
**Output**: Combined sequential images (2-6 timesteps)

**Key Features**:
- Creates sequences of 2, 3, 4, 5, or 6 consecutive images
- Configurable step sizes and sequence lengths
- Handles missing timesteps gracefully

### 7. `resize_for_qwen.py` 
**Purpose**: Optimize image dimensions for Qwen2.5-VL processing

**Input**: Images of various sizes
**Output**: Resized images optimized for Qwen

**Key Features**:
- Respects Qwen's 1280 token limit
- Maintains aspect ratios
- Rounds dimensions to multiples of 28 (patch size)
- Maximizes quality within constraints

**Qwen Constraints**:
- Patch size: 28×28 pixels
- Max tokens: 1280
- Max pixels: ~1M pixels

## 🚀 Usage Examples

### Basic Pipeline Execution

```bash
# Step 1: Create ground truth dataset
python create_groundtruth_dataset.py

# Step 2: Create sequential dataset  
python create_sequential_groundtruth_dataset.py

# Step 3: Generate Qwen conversations
python create_qwen_finetune_dataset.py

# Step 4: Clean the dataset
python clean_existing_dataset.py

# Step 5: Prepare final dataset with images
python prepare_cleaned_dataset_with_images.py \
    --input /path/to/cleaned/dataset \
    --output /path/to/final/dataset \
    --train-split 0.9

# Step 6: Resize images for Qwen
python resize_for_qwen.py \
    --input-dir /path/to/images \
    --output-dir /path/to/resized_images
```

### Custom Configuration

Each script contains configuration variables at the top:

```python
# Example configuration in create_qwen_finetune_dataset.py
LOGS_DIR = "/home/yuan/Risk/logs_new"
OUTPUT_DIR = "/home/yuan/Risk/qwen_finetune_888"
```

## 📁 Directory Structure

```
finetune_preprocess/
├── README.md                               # This file
├── create_groundtruth_dataset.py          # Generate ground truth mappings
├── create_sequential_groundtruth_dataset.py # Sequential temporal data  
├── create_qwen_finetune_dataset.py        # Conversation format generation
├── clean_existing_dataset.py              # Dataset validation & cleaning
├── prepare_cleaned_dataset_with_images.py # Production dataset prep
├── prepare_sequential_dataset.py          # Sequential image creation
└── resize_for_qwen.py                     # Qwen-optimized image sizing
```

## 📊 Dataset Statistics

Typical output from the pipeline:

- **Raw Scenarios**: ~1000 CommonRoad scenarios
- **Images per Scenario**: 25-50 BEV images
- **Sequential Images**: 5-image sequences
- **Conversations Generated**: ~10,000-50,000 pairs
- **After Cleaning**: ~80-90% retention rate
- **Final Dataset Size**: ~30,000-40,000 training pairs

## 🎯 Data Format

### Ground Truth Format
```json
{
  "image_path": "scenario/plots_resampled/image_14.png",
  "timestep": 14,
  "risk_score": 3.2,
  "agents": {
    "2": {
      "position": {"x": 10.5, "y": 20.1},
      "distance_to_collision": {
        "Longitudinal": 15.2,
        "Lateral": 8.1
      }
    }
  }
}
```

### Conversation Format  
```json
{
  "image": "images/scenario_123_t14.png",
  "conversations": [
    {
      "from": "human", 
      "value": "What is the risk level for the autonomous vehicle in this scenario?"
    },
    {
      "from": "gpt",
      "value": "Risk Assessment:\n\nRisk Level: 3.2/5.0 (Moderate-High Risk)\n\nAnalysis:\n- Agent position: (10.5, 20.1)\n- Distance to collision: 15.2m longitudinal, 8.1m lateral\n- Recommended action: Reduce speed and monitor closely"
    }
  ]
}
```

## ⚙️ Configuration

### Key Parameters
- **Risk Score Range**: 0.0-5.0 (physics-based safety metrics)
- **Image Formats**: PNG, JPG supported
- **Train/Val Split**: 90/10 (configurable)
- **Sequence Lengths**: 2-6 timesteps
- **Qwen Image Size**: Optimized for <1280 tokens

### Path Configuration
Update these paths in each script:
```python
LOGS_DIR = "/home/yuan/Risk/logs_new"        # Input scenarios
OUTPUT_DIR = "/home/yuan/Risk/qwen_finetune" # Output dataset
```

## 🔍 Quality Assurance

### Validation Checks
- ✅ Risk scores within valid range (0-5)
- ✅ Image files exist and are readable
- ✅ Conversation pairs are complete
- ✅ JSON structure is valid
- ✅ Agent data contains required fields
- ✅ Timestep alignment is correct

### Common Issues & Solutions

**Issue**: Missing images in final dataset
**Solution**: Run `prepare_cleaned_dataset_with_images.py` to copy all referenced images

**Issue**: Invalid risk scores
**Solution**: Use `clean_existing_dataset.py` to filter entries

**Issue**: Large image files
**Solution**: Apply `resize_for_qwen.py` for optimization

**Issue**: Inconsistent conversation format
**Solution**: Regenerate with `create_qwen_finetune_dataset.py`

## 🧪 Testing

### Validate Pipeline Output
```bash
# Check dataset statistics
python -c "
import json
with open('qwen_conversations.json') as f:
    data = json.load(f)
print(f'Total conversations: {len(data)}')
print(f'Sample entry keys: {list(data[0].keys()) if data else []}')
"

# Validate image paths
python -c "
import json, os
with open('qwen_conversations.json') as f:
    data = json.load(f)
missing = [entry['image'] for entry in data if not os.path.exists(entry['image'])]
print(f'Missing images: {len(missing)} / {len(data)}')
"
```

## 📈 Performance Metrics

### Processing Speed
- **Ground Truth Creation**: ~100 scenarios/minute
- **Conversation Generation**: ~1000 pairs/minute  
- **Image Processing**: ~500 images/minute
- **Dataset Cleaning**: ~10,000 entries/minute

### Memory Usage
- **Peak RAM**: 2-4GB for large datasets
- **Disk Space**: ~10-50GB depending on image count
- **Temporary Files**: Cleaned up automatically

---

For questions or issues, refer to the individual script docstrings or check the main project documentation.
