"""
Test the trained SVM model on individual images
"""

import os
from cat_dog_svm_simple import SimpleCatDogSVM
from create_sample_data import create_synthetic_cat, create_synthetic_dog

def test_single_prediction():
    """Test prediction on a single synthetic image"""
    
    # Load the trained model
    classifier = SimpleCatDogSVM()
    
    model_file = 'simple_cat_dog_svm.pkl'
    if not os.path.exists(model_file):
        print(f"Model file '{model_file}' not found!")
        print("Please train the model first by running: python cat_dog_svm_simple.py")
        return
    
    classifier.load_model(model_file)
    
    print("="*50)
    print("Testing SVM Predictions")
    print("="*50)
    
    # Test with a synthetic cat
    print("\n1. Testing with synthetic cat image...")
    cat_img = create_synthetic_cat(classifier.img_size)
    cat_array = classifier.load_image_from_pil(cat_img)
    if cat_array is not None:
        features = classifier.extract_features(cat_array).reshape(1, -1)
        prediction = classifier.predict(features)[0]
        result = "Cat" if prediction == 0 else "Dog"
        print(f"   Prediction: {result} ({'✓' if prediction == 0 else '✗'})")
    
    # Test with a synthetic dog
    print("\n2. Testing with synthetic dog image...")
    dog_img = create_synthetic_dog(classifier.img_size)
    dog_array = classifier.load_image_from_pil(dog_img)
    if dog_array is not None:
        features = classifier.extract_features(dog_array).reshape(1, -1)
        prediction = classifier.predict(features)[0]
        result = "Cat" if prediction == 0 else "Dog"
        print(f"   Prediction: {result} ({'✓' if prediction == 1 else '✗'})")
    
    # Test with some actual data files if they exist
    print("\n3. Testing with sample data files...")
    test_files = [
        ('data/train/cats/cat_000.png', 0, 'Cat'),
        ('data/train/dogs/dog_000.png', 1, 'Dog')
    ]
    
    for file_path, expected, expected_name in test_files:
        if os.path.exists(file_path):
            img_array = classifier.load_image(file_path)
            if img_array is not None:
                features = classifier.extract_features(img_array).reshape(1, -1)
                prediction = classifier.predict(features)[0]
                result = "Cat" if prediction == 0 else "Dog"
                correct = "✓" if prediction == expected else "✗"
                print(f"   {file_path}: {result} ({correct})")
    
    print("\n" + "="*50)

def main():
    """Main function"""
    # Add the missing method to the classifier
    def load_image_from_pil(self, pil_img):
        """Load image from PIL Image object"""
        import numpy as np
        return np.array(pil_img)
    
    # Monkey patch the method
    SimpleCatDogSVM.load_image_from_pil = load_image_from_pil
    
    test_single_prediction()

if __name__ == "__main__":
    main()