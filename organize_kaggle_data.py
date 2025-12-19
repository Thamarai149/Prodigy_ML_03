"""
Script to organize the downloaded Kaggle cats vs dogs dataset
Run this after downloading with: kaggle competitions download -c dogs-vs-cats
"""

import os
import zipfile
import shutil
from pathlib import Path

def organize_kaggle_dataset():
    """
    Organize the Kaggle cats vs dogs dataset into proper directory structure
    """
    print("="*60)
    print("Organizing Kaggle Cats vs Dogs Dataset")
    print("="*60)
    
    # Check if the downloaded files exist
    if not os.path.exists('dogs-vs-cats.zip'):
        print("Error: dogs-vs-cats.zip not found!")
        print("Please run: kaggle competitions download -c dogs-vs-cats")
        return
    
    print("Extracting dogs-vs-cats.zip...")
    with zipfile.ZipFile('dogs-vs-cats.zip', 'r') as zip_ref:
        zip_ref.extractall('.')
    
    # Extract train.zip if it exists
    if os.path.exists('train.zip'):
        print("Extracting train.zip...")
        with zipfile.ZipFile('train.zip', 'r') as zip_ref:
            zip_ref.extractall('temp_train')
    else:
        print("train.zip not found in the downloaded files")
        return
    
    # Create organized directory structure
    os.makedirs('data/train/cats', exist_ok=True)
    os.makedirs('data/train/dogs', exist_ok=True)
    
    # Move files to appropriate directories
    temp_train_dir = 'temp_train/train'
    if os.path.exists(temp_train_dir):
        files = os.listdir(temp_train_dir)
        
        cat_count = 0
        dog_count = 0
        
        print("Organizing images...")
        for filename in files:
            src_path = os.path.join(temp_train_dir, filename)
            
            if filename.startswith('cat.'):
                dst_path = os.path.join('data/train/cats', filename)
                shutil.move(src_path, dst_path)
                cat_count += 1
            elif filename.startswith('dog.'):
                dst_path = os.path.join('data/train/dogs', filename)
                shutil.move(src_path, dst_path)
                dog_count += 1
            
            # Progress indicator
            if (cat_count + dog_count) % 1000 == 0:
                print(f"Processed {cat_count + dog_count} images...")
        
        print(f"\nOrganization complete!")
        print(f"Cats: {cat_count} images")
        print(f"Dogs: {dog_count} images")
        print(f"Total: {cat_count + dog_count} images")
        
        # Clean up temporary directory
        shutil.rmtree('temp_train')
        
        print("\nDirectory structure:")
        print("data/")
        print("├── train/")
        print(f"│   ├── cats/ ({cat_count} images)")
        print(f"│   └── dogs/ ({dog_count} images)")
        
    else:
        print("Error: Could not find extracted train directory")

def main():
    """Main function"""
    organize_kaggle_dataset()
    
    print("\nYou can now run the classifier:")
    print("python cat_dog_svm_simple.py")

if __name__ == "__main__":
    main()