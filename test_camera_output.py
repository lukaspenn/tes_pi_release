#!/usr/bin/env python3
"""
Quick camera test to verify RGB output quality (no blue grain)
"""
import cv2
import numpy as np
import time

print("Testing RealSense RGB camera output quality...")
print("=" * 60)

# Open camera with proper settings
cap = cv2.VideoCapture(4, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('Y','U','Y','V'))
cap.set(cv2.CAP_PROP_CONVERT_RGB, 1)

if not cap.isOpened():
    print("ERROR: Cannot open camera 4")
    exit(1)

print("Camera opened successfully")
print()

# Test 10 frames
for i in range(10):
    ret, frame = cap.read()
    if not ret:
        print(f"Frame {i}: FAILED to read")
        continue
    
    # Analyze frame quality
    mean_val = frame.mean()
    mean_per_channel = frame.mean(axis=(0,1))
    std_per_channel = frame.std(axis=(0,1))
    
    # Check for blue grain (high blue channel, low red/green)
    is_blue_grain = (mean_per_channel[0] > 100 and 
                     mean_per_channel[0] > mean_per_channel[2] * 2)
    
    status = "BAD: BLUE GRAIN" if is_blue_grain else "OK: Good RGB"
    
    print(f"Frame {i+1:2d}: {status}")
    print(f"  Mean: {mean_val:.1f}")
    print(f"  BGR channels: B={mean_per_channel[0]:.1f}, G={mean_per_channel[1]:.1f}, R={mean_per_channel[2]:.1f}")
    print(f"  Std deviation: B={std_per_channel[0]:.1f}, G={std_per_channel[1]:.1f}, R={std_per_channel[2]:.1f}")
    print()
    
    time.sleep(0.1)

cap.release()

print("=" * 60)
print("Camera test complete!")
print()
print("EXPECTED: BGR values should be balanced (not heavily blue-dominant)")
print("EXPECTED: Mean should be 20-60 for normal indoor lighting")
