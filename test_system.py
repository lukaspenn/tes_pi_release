#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test script to verify all components are working.
"""
import os
import sys
from pathlib import Path

# Set encoding
os.environ["PYTHONIOENCODING"] = "utf-8"

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

def test_imports():
    """Test all required imports."""
    print("Testing imports...")
    
    try:
        import cv2
        print(f"  [OK] OpenCV {cv2.__version__}")
    except ImportError as e:
        print(f"  [FAIL] OpenCV failed: {e}")
        return False
    
    try:
        import numpy as np
        print(f"  [OK] NumPy {np.__version__}")
    except ImportError as e:
        print(f"  [FAIL] NumPy failed: {e}")
        return False
    
    try:
        from deepface import DeepFace
        print(f"  [OK] DeepFace available")
    except ImportError as e:
        print(f"  [FAIL] DeepFace failed: {e}")
        return False
    
    return True


def test_camera():
    """Test camera access."""
    print("\nTesting camera...")
    
    try:
        import cv2
        camera_id = int(os.getenv("TES_CAMERA_ID", "2"))
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            print(f"  [FAIL] Cannot open camera {camera_id}")
            return False
        
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            print(f"  [FAIL] Cannot read frame from camera {camera_id}")
            return False
        
        print(f"  [OK] Camera {camera_id} working: {frame.shape}")
        return True
        
    except Exception as e:
        print(f"  [FAIL] Camera test failed: {e}")
        return False


def test_models():
    """Test model files exist."""
    print("\nTesting models...")
    
    models_dir = Path(__file__).parent / "models"
    
    required_models = [
        "emotion_classifier_int8.tflite",
        "movenet_lightning_int8.tflite",
    ]
    
    all_found = True
    for model in required_models:
        model_path = models_dir / model
        if model_path.exists():
            size_mb = model_path.stat().st_size / (1024 * 1024)
            print(f"  [OK] {model} ({size_mb:.1f} MB)")
        else:
            print(f"  [FAIL] {model} NOT FOUND")
            all_found = False
    
    return all_found


def test_emotion_detection():
    """Test emotion detection on a test frame."""
    print("\nTesting emotion detection...")
    
    try:
        import cv2
        import numpy as np
        from deepface import DeepFace
        
        # Create a dummy frame
        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Try detection (should return no face)
        result = DeepFace.analyze(
            dummy,
            actions=["emotion"],
            detector_backend="opencv",
            enforce_detection=False,
            silent=True
        )
        
        print(f"  [OK] Emotion detection working (no face in dummy frame is expected)")
        return True
        
    except Exception as e:
        print(f"  [FAIL] Emotion detection failed: {e}")
        return False


def test_display():
    """Test display environment."""
    print("\nTesting display...")
    
    display = os.getenv("DISPLAY")
    if not display:
        print(f"  [WARN] DISPLAY not set, using :0")
        os.environ["DISPLAY"] = ":0"
        display = ":0"
    
    print(f"  [OK] DISPLAY={display}")
    return True


def main():
    """Run all tests."""
    print("=" * 60)
    print("TES SYSTEM TEST")
    print("=" * 60)
    
    tests = [
        ("Imports", test_imports),
        ("Camera", test_camera),
        ("Models", test_models),
        ("Emotion Detection", test_emotion_detection),
        ("Display", test_display),
    ]
    
    results = []
    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result))
        except Exception as e:
            print(f"  [FAIL] {name} crashed: {e}")
            results.append((name, False))
    
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    all_passed = True
    for name, passed in results:
        status = "[PASS]" if passed else "[FAIL]"
        print(f"{status}: {name}")
        if not passed:
            all_passed = False
    
    print("=" * 60)
    
    if all_passed:
        print("[OK] ALL TESTS PASSED - System ready!")
        return 0
    else:
        print("[FAIL] SOME TESTS FAILED - Fix errors above")
        return 1


if __name__ == "__main__":
    sys.exit(main())
