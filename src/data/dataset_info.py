# save as: src/data/dataset_info.py

"""
Forgery Detection Datasets for LPCVC

For this competition, we'll use publicly available datasets.
Options ranked by suitability:

1. CASIA v2.0 (Recommended)
   - ~12,000 images (authentic + tampered)
   - Splicing and copy-move forgeries
   - Good for binary classification

2. Columbia Uncompressed Image Splicing Detection
   - ~1,800 images
   - High quality, uncompressed
   - Smaller but cleaner

3. COVERAGE Dataset
   - Copy-move forgery focused
   - ~100 image pairs
   - Good for augmentation

4. Synthetic Dataset (Fallback)
   - Generate our own if licensing issues
   - Full control over forgery types
"""

DATASET_INFO = {
    "casia_v2": {
        "name": "CASIA v2.0",
        "description": "Chinese Academy of Sciences tampering dataset",
        "size": "~12,000 images",
        "classes": ["authentic", "tampered"],
        "url": "https://github.com/namtpham/casia2groundtruth",
        "recommended": True
    },
    "columbia": {
        "name": "Columbia Splicing Dataset",
        "description": "Columbia University uncompressed splicing dataset",
        "size": "~1,800 images", 
        "classes": ["authentic", "spliced"],
        "url": "https://www.ee.columbia.edu/ln/dvmm/downloads/authsplcuncmp/",
        "recommended": False
    },
    "synthetic": {
        "name": "Synthetic Dataset",
        "description": "Self-generated forgery dataset",
        "size": "Configurable",
        "classes": ["real", "forged"],
        "url": None,
        "recommended": False
    }
}

def print_dataset_info():
    """Print information about available datasets."""
    print("\n" + "=" * 60)
    print("AVAILABLE FORGERY DETECTION DATASETS")
    print("=" * 60)
    
    for key, info in DATASET_INFO.items():
        rec = " ⭐ RECOMMENDED" if info["recommended"] else ""
        print(f"\n{info['name']}{rec}")
        print("-" * 40)
        print(f"  Description: {info['description']}")
        print(f"  Size: {info['size']}")
        print(f"  Classes: {info['classes']}")
        if info['url']:
            print(f"  URL: {info['url']}")

if __name__ == "__main__":
    print_dataset_info()