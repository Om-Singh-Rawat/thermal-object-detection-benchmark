#!/bin/bash
# ==============================================================================
# YOLOv8 Single-Stage Detection on BIRDSAI
# Usage: ./yolo.sh <mode> <input_dir>
#   mode: 'train' or 'evaluate'
#   input_dir: Directory containing images/ and annotations/ (e.g., TrainReal or TestReal)
# ==============================================================================

if [ "$#" -ne 2 ]; then
    echo "Usage: ./yolo.sh <mode> <input_dir>"
    echo "  mode:      train | evaluate"
    echo "  input_dir: Path to dataset (e.g. /path/to/TrainReal or /path/to/TestReal)"
    exit 1
fi

MODE=$1
INPUT_DIR=$2

echo "============================================================"
echo " YOLOv8 Detection Pipeline"
echo " Mode: $MODE"
echo " Input Dir: $INPUT_DIR"
echo "============================================================"

pip install ultralytics pandas matplotlib --quiet

python yolo.py --mode "$MODE" --input_dir "$INPUT_DIR"
