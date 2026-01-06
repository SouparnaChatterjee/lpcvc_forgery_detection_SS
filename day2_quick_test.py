# save as: day2_quick_test.py

#!/usr/bin/env python3
"""
LPCVC Day 2: Quick Test
=======================

Runs a quick test of the entire Day 2 pipeline with reduced settings.
Use this to verify everything works before full training.

Run: python day2_quick_test.py
"""

import subprocess
import sys

def main():
    print("=" * 60)
    print("LPCVC Day 2 - Quick Test")
    print("=" * 60)
    print("\nRunning with reduced settings:")
    print("  - 5 epochs")
    print("  - 200 training images")
    print("  - Batch size 16")
    print("\nThis should complete in ~5-10 minutes on CPU.\n")
    
    # Run day2_training with quick-test flag
    cmd = [
        sys.executable, "day2_training.py",
        "--quick-test",
        "--num-workers", "0"  # Safer for testing
    ]
    
    try:
        subprocess.run(cmd, check=True)
        print("\n✓ Quick test completed successfully!")
        print("\nTo run full training, use:")
        print("  python day2_training.py --epochs 30 --dataset-size 2000")
    except subprocess.CalledProcessError as e:
        print(f"\n✗ Quick test failed with error code {e.returncode}")
        sys.exit(1)

if __name__ == "__main__":
    main()