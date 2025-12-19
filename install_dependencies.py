"""
Alternative dependency installer for the Cat vs Dog SVM project
This script handles common installation issues on Windows
"""

import subprocess
import sys
import os

def install_package(package):
    """Install a package using pip with error handling"""
    try:
        print(f"Installing {package}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        print(f"✓ {package} installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Failed to install {package}: {e}")
        return False

def upgrade_pip_setuptools():
    """Upgrade pip and setuptools first"""
    print("Upgrading pip and setuptools...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"])
        print("✓ pip and setuptools upgraded")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Failed to upgrade pip/setuptools: {e}")
        return False

def main():
    """Main installation function"""
    print("="*60)
    print("Cat vs Dog SVM - Dependency Installer")
    print("="*60)
    
    # First upgrade pip and setuptools
    if not upgrade_pip_setuptools():
        print("\nTrying alternative upgrade method...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "--user", "--upgrade", "pip"])
        except:
            print("Please manually upgrade pip: python -m pip install --upgrade pip")
    
    # Core packages in order of dependency
    packages = [
        "numpy",
        "pillow", 
        "matplotlib",
        "pandas",
        "tqdm",
        "scikit-learn",
        "seaborn"
    ]
    
    # Try to install opencv-python with fallback
    opencv_packages = ["opencv-python", "opencv-python-headless"]
    
    failed_packages = []
    
    # Install core packages
    for package in packages:
        if not install_package(package):
            failed_packages.append(package)
    
    # Try opencv installation
    opencv_installed = False
    for opencv_pkg in opencv_packages:
        if install_package(opencv_pkg):
            opencv_installed = True
            break
    
    if not opencv_installed:
        failed_packages.append("opencv-python")
    
    # Try scikit-image last (can be problematic)
    if not install_package("scikit-image"):
        print("\nNote: scikit-image failed to install.")
        print("You can try installing it manually with:")
        print("pip install --only-binary=all scikit-image")
        print("Or use conda: conda install scikit-image")
        failed_packages.append("scikit-image")
    
    # Summary
    print("\n" + "="*60)
    print("Installation Summary")
    print("="*60)
    
    if failed_packages:
        print(f"Failed packages: {', '.join(failed_packages)}")
        print("\nAlternative installation methods:")
        print("1. Try: pip install --user <package_name>")
        print("2. Try: pip install --only-binary=all <package_name>")
        print("3. Use conda: conda install <package_name>")
        print("4. Download wheels from: https://www.lfd.uci.edu/~gohlke/pythonlibs/")
    else:
        print("✓ All packages installed successfully!")
    
    print("\nTo test the installation, run:")
    print("python -c \"import numpy, cv2, sklearn; print('All imports successful!')\"")

if __name__ == "__main__":
    main()