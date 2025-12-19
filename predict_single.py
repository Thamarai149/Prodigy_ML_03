"""
Script to predict a single image using the trained SVM model
"""

import cv2
import numpy as np
from cat_dog_svm import CatDogSVM
import argparse
import os

def predict_single_image(model_path, image_path):
    """
    Predict whether a single image is a cat or dog
    
    Args:
        model_path: Path to saved model
        image_path: Path to image to predict
    """
    # Load the trained model
    classifier = CatDogSVM()
    
    if not os.path.exists(model_path):
        print(f"Model file '{model_path}' not found!")
        print("Please train the model first by running: python cat_dog_svm.py")
        return
    
    classifier.load_model(model_path)
    
    # Load and preprocess the image
    if not os.path.exists(image_path):
        print(f"Image file '{image_path}' not found!")
        return
    
    print(f"Loading image: {image_path}")
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    
    if img is None:
        print("Error: Could not load image!")
        return
    
    # Preprocess image
    img_resized = cv2.resize(img, classifier.img_size)
    features = classifier.extract_hog_features(img_resized)
    features = features.reshape(1, -1)  # Reshape for single prediction
    
    # Make prediction
    prediction = classifier.predict(features)[0]
    
    # Get prediction probability (if available)
    try:
        probabilities = classifier.svm_model.predict_proba(classifier.scaler.transform(features))[0]
        cat_prob = probabilities[0]
        dog_prob = probabilities[1]
        
        print(f"\nPrediction Results:")
        print(f"{'='*30}")
        print(f"Predicted class: {'Cat' if prediction == 0 else 'Dog'}")
        print(f"Cat probability: {cat_prob:.4f}")
        print(f"Dog probability: {dog_prob:.4f}")
        print(f"Confidence: {max(cat_prob, dog_prob):.4f}")
        
    except AttributeError:
        # SVM doesn't have predict_proba by default
        print(f"\nPrediction Results:")
        print(f"{'='*30}")
        print(f"Predicted class: {'Cat' if prediction == 0 else 'Dog'}")
    
    print(f"{'='*30}")

def main():
    """
    Main function for single image prediction
    """
    parser = argparse.ArgumentParser(description='Predict cat or dog for a single image')
    parser.add_argument('image_path', help='Path to the image file')
    parser.add_argument('--model', default='cat_dog_svm_model.pkl', 
                       help='Path to the trained model file')
    
    args = parser.parse_args()
    
    predict_single_image(args.model, args.image_path)

if __name__ == "__main__":
    main()