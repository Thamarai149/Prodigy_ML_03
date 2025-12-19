"""
Cat vs Dog Image Classification using Support Vector Machine (SVM)
This script implements an SVM classifier with HOG feature extraction
"""

import os
import numpy as np
import cv2
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from skimage.feature import hog
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import pickle

class CatDogSVM:
    def __init__(self, img_size=(128, 128), max_samples=2000):
        """
        Initialize the Cat vs Dog SVM classifier
        
        Args:
            img_size: Tuple of (width, height) for resizing images
            max_samples: Maximum number of samples per class to use
        """
        self.img_size = img_size
        self.max_samples = max_samples
        self.svm_model = None
        self.scaler = StandardScaler()
        
    def extract_hog_features(self, image):
        """
        Extract HOG (Histogram of Oriented Gradients) features from image
        
        Args:
            image: Input image (grayscale)
            
        Returns:
            HOG feature vector
        """
        features = hog(
            image,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            visualize=False,
            channel_axis=None
        )
        return features
    
    def load_and_preprocess_data(self, data_dir):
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
            cat_files = os.listdir(cat_dir)[:self.max_samples]
            print(f"Loading {len(cat_files)} cat images...")
            
            for filename in tqdm(cat_files, desc="Processing cats"):
                try:
                    img_path = os.path.join(cat_dir, filename)
                    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                    if img is not None:
                        img_resized = cv2.resize(img, self.img_size)
                        features = self.extract_hog_features(img_resized)
                        X.append(features)
                        y.append(0)  # 0 for cat
                except Exception as e:
                    print(f"Error processing {filename}: {e}")
        
        # Load dog images
        dog_dir = os.path.join(data_dir, 'train', 'dogs')
        if os.path.exists(dog_dir):
            dog_files = os.listdir(dog_dir)[:self.max_samples]
            print(f"Loading {len(dog_files)} dog images...")
            
            for filename in tqdm(dog_files, desc="Processing dogs"):
                try:
                    img_path = os.path.join(dog_dir, filename)
                    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                    if img is not None:
                        img_resized = cv2.resize(img, self.img_size)
                        features = self.extract_hog_features(img_resized)
                        X.append(features)
                        y.append(1)  # 1 for dog
                except Exception as e:
                    print(f"Error processing {filename}: {e}")
        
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
            C=10,
            gamma='scale',
            random_state=42,
            verbose=True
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
    
    def plot_confusion_matrix(self, y_test, y_pred):
        """
        Plot confusion matrix
        
        Args:
            y_test: True labels
            y_pred: Predicted labels
        """
        cm = confusion_matrix(y_test, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['Cat', 'Dog'],
                    yticklabels=['Cat', 'Dog'])
        plt.title('Confusion Matrix - Cat vs Dog Classification')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        print("Confusion matrix saved as 'confusion_matrix.png'")
        plt.show()
    
    def save_model(self, filename='cat_dog_svm_model.pkl'):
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
    
    def load_model(self, filename='cat_dog_svm_model.pkl'):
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
    print("Cat vs Dog Image Classification using SVM")
    print("="*60)
    
    # Initialize classifier
    classifier = CatDogSVM(img_size=(128, 128), max_samples=2000)
    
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
    X, y = classifier.load_and_preprocess_data(data_dir)
    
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
    
    # Plot confusion matrix
    classifier.plot_confusion_matrix(y_test, y_pred)
    
    # Save model
    classifier.save_model()
    
    print("\n" + "="*60)
    print("Classification complete!")
    print("="*60)


if __name__ == "__main__":
    main()
