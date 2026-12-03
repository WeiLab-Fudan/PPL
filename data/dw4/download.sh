#!/bin/bash
# Download DW4 ground truth from DEM GitHub
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GT_DIR="${SCRIPT_DIR}/gt"

mkdir -p "${GT_DIR}"

echo "Downloading DW4 GT from DEM GitHub..."
curl -o "${GT_DIR}/test_split_DW4.npy" \
  "https://raw.githubusercontent.com/jarridrb/DEM/main/data/test_split_DW4.npy"

echo "Downloaded: ${GT_DIR}/test_split_DW4.npy"
echo "Shape: (10000, 8) float32 - 4 particles × 2D Cartesian"
