# save as: src/utils/verify_setup.py

import sys

def verify_installation():
    """Verify all required packages are installed correctly."""
    
    packages = {
        'torch': None,
        'torchvision': None,
        'onnx': None,
        'onnxruntime': None,
        'numpy': None,
        'cv2': 'opencv-python',
        'PIL': 'pillow',
        'sklearn': 'scikit-learn',
        'matplotlib': None,
        'tqdm': None,
        'pandas': None,
        'yaml': 'pyyaml',
        'psutil': None
    }
    
    print("=" * 50)
    print("LPCVC Environment Verification")
    print("=" * 50)
    
    all_ok = True
    
    for module, package_name in packages.items():
        try:
            imported = __import__(module)
            version = getattr(imported, '__version__', 'unknown')
            print(f"✓ {module:15} : {version}")
        except ImportError:
            pkg = package_name or module
            print(f"✗ {module:15} : NOT FOUND (pip install {pkg})")
            all_ok = False
    
    # Check PyTorch CPU
    print("\n" + "-" * 50)
    import torch
    print(f"PyTorch device: CPU")
    print(f"Number of CPU threads: {torch.get_num_threads()}")
    print(f"OpenMP threads: {torch.get_num_interop_threads()}")
    
    # Check available CPU cores
    import psutil
    print(f"Physical CPU cores: {psutil.cpu_count(logical=False)}")
    print(f"Logical CPU cores: {psutil.cpu_count(logical=True)}")
    print(f"Available memory: {psutil.virtual_memory().available / (1024**3):.2f} GB")
    
    print("=" * 50)
    
    if all_ok:
        print("✓ All packages installed successfully!")
    else:
        print("✗ Some packages missing. Please install them.")
    
    return all_ok

if __name__ == "__main__":
    verify_installation()