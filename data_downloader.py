"""
Helper script to download and organize the Kaggle Cats vs Dogs dataset
"""

import os
import zipfile
import requests
from tqdm import tqdm
import shutil

def download_file(url, filename):
    """
    Download file with progress bar
    
    Args:
        url: Download URL
        filename: Output filename
    """
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))
    
    with open(filename, 'wb') as file, tqdm(
        desc=filename,
        total=total_size,
        unit='B',
        unit_scale=True,
        unit_divisor=1024,
    ) as bar:
        for chunk in response.iter_content(chunk_size=8192):
            size = file.write(chunk)
            bar.update(size)

def organize_dataset():
    """
    Organize the dataset into proper directory structure
    """
    print("Organizing dataset...")
    
    # Create directory structure
    os.makedirs('data/train/cats', exist_ok=True)
    os.makedirs('data/train/dogs', exist_ok=True)
    
    # If you have the dataset extracted, organize it
    # This is a placeholder - you'll need to adapt based on your dataset structure
    print("Dataset organization complete!")
    print("\nDirectory structure:")
    print("data/")
    print("├── train/")
    print("│   ├── cats/")
    print("│   └── dogs/")

def main():
    """
    Main function to download and organize dataset
    """
    print("="*50)
    print("Kaggle Cats vs Dogs Dataset Setup")
    print("="*50)
    
    print("\nTo use this classifier, you need to:")
    print("1. Go to: https://www.kaggle.com/c/dogs-vs-cats/data")
    print("2. Download the 'train.zip' file")
    print("3. Extract it to create a 'data' folder")
    print("4. Organize images into:")
    print("   - data/train/cats/ (for cat images)")
    print("   - data/train/dogs/ (for dog images)")
    
    # Create basic directory structure
    organize_dataset()
    
    print("\nOnce you have the dataset organized, run:")
    print("python cat_dog_svm.py")

if __name__ == "__main__":
    main()