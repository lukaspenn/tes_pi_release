#!/bin/bash
# Simple launcher for TES monitor

set -e

cd "$(dirname "$0")"

# Activate virtualenv
source /opt/tes-venv/bin/activate

# Set environment
export DISPLAY=:0
export PYTHONIOENCODING=utf-8
export TES_CAMERA_ID=4         # RealSense RGB camera (tested working)
export TES_USE_CORAL=1         # Enable Coral TPU acceleration (pose)
export TES_USE_GCN=0           # EfficientGCN (requires PyTorch; disabled by default)
export TES_USE_MEDIAPIPE=0     # MediaPipe Pose (not available on aarch64; using heuristic)
export TES_EMOTION_CALIBRATE=0 # Set to 1 to enable personalized emotion calibration

# Run monitor
echo "Starting SIMPLE TES Monitor..."
echo "- Camera: ID $TES_CAMERA_ID"
echo "- Display: $DISPLAY"
echo ""

python simple_monitor.py

echo "Monitor stopped."
