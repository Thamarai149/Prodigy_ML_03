"""
Simplified Cat vs Dog SVM Classifier
This version uses minimal dependencies and handles import errors gracefully
"""

import os
import numpy as np
import pickle
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler

# Try to import optional dependencies
try:
    import cv2
    HAS_OPENCV = True
except ImportError:
    HAS_OPENCV = False
    print("Warning: OpenCV not available. Using PIL for image processing.")

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

try:
    from skimage.feature import hog
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False
    print("Warning: scikit-image not available. Using simple pixel features.")

try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    HAS_PLOTTING = True
except ImportError:
    HAS_PLOTTING = False
    print("Warning: Plotting libraries not available.")

class SimpleCatDogSVM:
    def __init__(self, img_size=(64, 64), max_samples=1000):
        """
        Initialize the simplified Cat vs Dog SVM classifier
        
        Args:
            img_size: Tuple of (width, height) for resizing images
            max_samples: Maximum number of samples per class to use
        """
        self.img_size = img_size
        self.max_samples = max_samples
        self.svm_model = None
        self.scaler = StandardScaler()
        
    def load_image(self, img_path):
        """
        Load image using available libraries
        
        Args:
            img_path: Path to image file
            
        Returns:
            Grayscale image array or None if failed
        """
        try:
            if HAS_OPENCV:
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    return cv2.resize(img, self.img_size)
            elif HAS_PIL:
                img = Image.open(img_path).convert('L')  # Convert to grayscale
                img = img.resize(self.img_size)
                return np.array(img)
            else:
                print("No image processing library available!")
                return None
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            return None
    
    def extract_features(self, image):
        """
        Extract features from image (HOG if available, otherwise simple features)
        
        Args:
            image: Input image (grayscale)
            
        Returns:
            Feature vector
        """
        if HAS_SKIMAGE:
            # Use HOG features if available
            try:
                from skimage.feature import hog
                features = hog(
                    image,
                    orientations=9,
                    pixels_per_cell=(8, 8),
                    cells_per_block=(2, 2),
                    visualize=False
                )
                return features
            except:
                pass
        
        # Fallback to simple features
        # Resize to smaller size for feature extraction
        small_img = cv2.resize(image, (32, 32)) if HAS_OPENCV else np.array(Image.fromarray(image).resize((32, 32)))
        
        # Simple statistical features
        features = []
        features.extend(small_img.flatten())  # Raw pixels (downsampled)
        features.append(np.mean(image))       # Mean intensity
        features.append(np.std(image))        # Standard deviation
        features.append(np.min(image))        # Min intensity
        features.append(np.max(image))        # Max intensity
        
        return np.array(features)
    
    def load_data(self, data_dir):
        """
        Load images from directory and extract features
        
        Args:
            data_dir: Path to data directory containing 'train/cats' and 'train/dogs'
            
        Returns:
            X: Feature matrix
            y: Labels (0 for cats, 1 for dogs)
        """
        X = []
        y = []
        
        # Load cat images
        cat_dir = os.path.join(data_dir, 'train', 'cats')
        if os.path.exists(cat_dir):
            cat_files = [f for f in os.listdir(cat_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            cat_files = cat_files[:self.max_samples]
            print(f"Loading {len(cat_files)} cat images...")
            
            for i, filename in enumerate(cat_files):
                if i % 100 == 0:
                    print(f"Processed {i}/{len(cat_files)} cats")
                
                img_path = os.path.join(cat_dir, filename)
                img = self.load_image(img_path)
                if img is not None:
                    features = self.extract_features(img)
                    X.append(features)
                    y.append(0)  # 0 for cat
        
        # Load dog images
        dog_dir = os.path.join(data_dir, 'train', 'dogs')
        if os.path.exists(dog_dir):
            dog_files = [f for f in os.listdir(dog_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            dog_files = dog_files[:self.max_samples]
            print(f"Loading {len(dog_files)} dog images...")
            
            for i, filename in enumerate(dog_files):
                if i % 100 == 0:
                    print(f"Processed {i}/{len(dog_files)} dogs")
                
                img_path = os.path.join(dog_dir, filename)
                img = self.load_image(img_path)
                if img is not None:
                    features = self.extract_features(img)
                    X.append(features)
                    y.append(1)  # 1 for dog
        
        return np.array(X), np.array(y)
    
    def train(self, X_train, y_train):
        """
        Train the SVM classifier
        
        Args:
            X_train: Training features
            y_train: Training labels
        """
        print("\nScaling features...")
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        print("Training SVM classifier...")
        self.svm_model = SVC(
            kernel='rbf',
            C=1.0,
            gamma='scale',
            random_state=42
        )
        self.svm_model.fit(X_train_scaled, y_train)
        print("Training complete!")
    
    def predict(self, X_test):
        """
        Make predictions on test data
        
        Args:
            X_test: Test features
            
        Returns:
            Predictions
        """
        X_test_scaled = self.scaler.transform(X_test)
        return self.svm_model.predict(X_test_scaled)
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate model performance
        
        Args:
            X_test: Test features
            y_test: True labels
            
        Returns:
            accuracy: Model accuracy
        """
        y_pred = self.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"\n{'='*50}")
        print(f"Model Accuracy: {accuracy:.4f}")
        print(f"{'='*50}\n")
        
        print("Classification Report:")
        print(classification_report(y_test, y_pred, target_names=['Cat', 'Dog']))
        
        return accuracy, y_pred
    
    def save_model(self, filename='simple_cat_dog_svm.pkl'):
        """
        Save trained model to disk
        
        Args:
            filename: Output filename
        """
        model_data = {
            'svm_model': self.svm_model,
            'scaler': self.scaler,
            'img_size': self.img_size
        }
        with open(filename, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"Model saved as '{filename}'")
    
    def load_model(self, filename='simple_cat_dog_svm.pkl'):
        """
        Load trained model from disk
        
        Args:
            filename: Model filename
        """
        with open(filename, 'rb') as f:
            model_data = pickle.load(f)
        self.svm_model = model_data['svm_model']
        self.scaler = model_data['scaler']
        self.img_size = model_data['img_size']
        print(f"Model loaded from '{filename}'")


def main():
    """
    Main function to run the cat vs dog classification
    """
    print("="*60)
    print("Simple Cat vs Dog Image Classification using SVM")
    print("="*60)
    
    # Check available libraries
    print("\nAvailable libraries:")
    print(f"OpenCV: {'✓' if HAS_OPENCV else '✗'}")
    print(f"PIL: {'✓' if HAS_PIL else '✗'}")
    print(f"scikit-image: {'✓' if HAS_SKIMAGE else '✗'}")
    print(f"Plotting: {'✓' if HAS_PLOTTING else '✗'}")
    
    if not (HAS_OPENCV or HAS_PIL):
        print("\nError: No image processing library available!")
        print("Please install either OpenCV or PIL:")
        print("pip install opencv-python")
        print("or")
        print("pip install pillow")
        return
    
    # Initialize classifier
    classifier = SimpleCatDogSVM(img_size=(64, 64), max_samples=500)
    
    # Check if data directory exists
    data_dir = 'data'
    if not os.path.exists(data_dir):
        print(f"\nError: Data directory '{data_dir}' not found!")
        print("Please download the Kaggle Cats vs Dogs dataset and organize as:")
        print("  data/train/cats/")
        print("  data/train/dogs/")
        return
    
    # Load and preprocess data
    print("\nLoading and preprocessing data...")
    X, y = classifier.load_data(data_dir)
    
    if len(X) == 0:
        print("No data loaded! Please check your data directory structure.")
        return
    
    print(f"\nTotal samples loaded: {len(X)}")
    print(f"Feature vector size: {X.shape[1]}")
    print(f"Cats: {np.sum(y == 0)}, Dogs: {np.sum(y == 1)}")
    
    # Split data
    print("\nSplitting data into train and test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    
    # Train model
    classifier.train(X_train, y_train)
    
    # Evaluate model
    accuracy, y_pred = classifier.evaluate(X_test, y_test)
    
    # Save model
    classifier.save_model()
    
    print("\n" + "="*60)
    print("Classification complete!")
    print("="*60)


if __name__ == "__main__":
    main()