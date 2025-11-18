#!/usr/bin/env python3
"""
Inference script for trained FairFace model
Can be used to classify images or integrate with web app
"""

import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import numpy as np
import json
import os
from typing import List, Dict, Tuple
import cv2
try:
    import mediapipe as mp
    _HAS_MEDIAPIPE = True
except Exception:
    _HAS_MEDIAPIPE = False

class RaceClassifier(nn.Module):
    """CNN model for race classification (same as training)"""
    
    def __init__(self, num_classes=7):
        super(RaceClassifier, self).__init__()
        from torchvision.models import resnet18
        self.backbone = resnet18(weights=None)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)
        
    def forward(self, x):
        return self.backbone(x)

class FairFaceInference:
    """Inference class for FairFace model"""
    
    def __init__(self, model_path: str = 'trained_model.pth'):
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.race_labels = ['East Asian', 'Indian', 'Black', 'White', 'Middle Eastern', 'Latino_Hispanic', 'Southeast Asian']
        
        # Load model
        self.model = self.load_model(model_path)
        self.model.eval()
        
        # Define transforms
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        # Prefer MediaPipe if available, otherwise Haar cascade
        self.use_mediapipe = _HAS_MEDIAPIPE
        if not self.use_mediapipe:
            self.face_cascade = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, 'haarcascade_frontalface_default.xml'))
        # Detection tuning - optimized for yearbook/grid images
        self.scale_factor = 1.05  # More sensitive scaling
        self.min_neighbors = 3  # Less strict to catch more faces
        self.min_size = (30, 30)  # Smaller minimum to catch small faces in grids
        self.nms_iou_threshold = 0.4
        self.max_faces = 50  # Allow more faces for yearbook/grid images
    
    def load_model(self, model_path: str):
        """Load trained model"""
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        checkpoint = torch.load(model_path, map_location=self.device)
        config = checkpoint.get('config', {})
        
        model = RaceClassifier(num_classes=config.get('num_classes', 7))
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(self.device)
        
        return model
    
    def preprocess_image(self, image_path: str) -> torch.Tensor:
        """Preprocess image for inference"""
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.transform(image).unsqueeze(0)
        return image_tensor.to(self.device)
    
    def predict_single(self, image_path: str) -> Dict:
        """Predict race for a single image"""
        try:
            image_tensor = self.preprocess_image(image_path)
            
            with torch.no_grad():
                outputs = self.model(image_tensor)
                probabilities = torch.softmax(outputs, dim=1)
                predicted_class = torch.argmax(probabilities, dim=1).item()
                confidence = probabilities[0][predicted_class].item()
            
            result = {
                'predicted_race': self.race_labels[predicted_class],
                'confidence': confidence,
                'all_probabilities': {
                    label: prob.item() for label, prob in zip(self.race_labels, probabilities[0])
                }
            }
            
            return result
            
        except Exception as e:
            return {'error': str(e)}
    
    def predict_batch(self, image_paths: List[str]) -> List[Dict]:
        """Predict race for multiple images"""
        results = []
        for image_path in image_paths:
            result = self.predict_single(image_path)
            result['image_path'] = image_path
            results.append(result)
        return results
    
    def analyze_group(self, image_path: str) -> Dict:
        """Detect faces, run per-face race prediction, and aggregate results."""
        try:
            image_bgr = cv2.imread(image_path)
            if image_bgr is None:
                return {'error': 'Failed to read image'}
            gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

            if self.use_mediapipe:
                faces_list = []
                h, w = image_bgr.shape[:2]
                with mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.6) as fd:
                    res = fd.process(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
                    if res.detections:
                        for det in res.detections:
                            bb = det.location_data.relative_bounding_box
                            x = max(0, int(bb.xmin * w))
                            y = max(0, int(bb.ymin * h))
                            bw = int(bb.width * w)
                            bh = int(bb.height * h)
                            if bw >= self.min_size[0] and bh >= self.min_size[1]:
                                faces_list.append((x, y, bw, bh))
                faces = faces_list
            else:
                # Try multiple detection passes with different settings for better coverage
                faces_list = []
                # Pass 1: Standard settings
                faces1 = self.face_cascade.detectMultiScale(
                    gray, scaleFactor=self.scale_factor, minNeighbors=self.min_neighbors, minSize=self.min_size
                )
                faces_list.extend(faces1.tolist() if hasattr(faces1, 'tolist') else list(faces1))
                # Pass 2: More sensitive for small faces
                faces2 = self.face_cascade.detectMultiScale(
                    gray, scaleFactor=1.1, minNeighbors=2, minSize=(20, 20)
                )
                faces_list.extend(faces2.tolist() if hasattr(faces2, 'tolist') else list(faces2))
                # Remove duplicates and merge overlapping detections
                faces = faces_list

            # Non-maximum suppression to merge overlapping detections
            def iou(a, b):
                ax, ay, aw, ah = a
                bx, by, bw, bh = b
                x1 = max(ax, bx)
                y1 = max(ay, by)
                x2 = min(ax + aw, bx + bw)
                y2 = min(ay + ah, by + bh)
                inter = max(0, x2 - x1) * max(0, y2 - y1)
                union = aw * ah + bw * bh - inter
                return inter / union if union > 0 else 0.0

            filtered_faces = []
            for f in sorted(faces.tolist() if hasattr(faces, 'tolist') else list(faces), key=lambda r: r[2]*r[3], reverse=True):
                keep = True
                for kept in filtered_faces:
                    if iou(f, kept) > self.nms_iou_threshold:
                        keep = False
                        break
                if keep:
                    filtered_faces.append(tuple(int(v) for v in f))
            # Keep at most max_faces by area (largest first)
            faces = sorted(filtered_faces, key=lambda r: r[2]*r[3], reverse=True)[:self.max_faces]

            people = []
            race_counts: Dict[str, int] = {label: 0 for label in self.race_labels}

            for (x, y, w, h) in faces:
                # Expand box slightly for context
                pad = int(0.1 * max(w, h))
                x0 = max(0, x - pad)
                y0 = max(0, y - pad)
                x1 = min(image_bgr.shape[1], x + w + pad)
                y1 = min(image_bgr.shape[0], y + h + pad)

                crop_bgr = image_bgr[y0:y1, x0:x1]
                crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(crop_rgb)

                # Run model
                img_tensor = self.transform(pil_img).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    outputs = self.model(img_tensor)
                    probs = torch.softmax(outputs, dim=1)[0].cpu().numpy()
                    cls_idx = int(np.argmax(probs))

                pred_race = self.race_labels[cls_idx]
                race_counts[pred_race] += 1

                people.append({
                    'bbox': {'x': int(x), 'y': int(y), 'w': int(w), 'h': int(h)},
                    'predicted_race': pred_race,
                    'confidence': float(probs[cls_idx]),
                    'probabilities': {label: float(p) for label, p in zip(self.race_labels, probs)}
                })

            total_people = len(people)

            return {
                'total_people': total_people,
                'people': people,
                'race_distribution': race_counts
            }
        except Exception as e:
            return {'error': str(e)}

def create_web_api():
    """Create a simple web API for the model"""
    from flask import Flask, request, jsonify, make_response
    from flask_cors import CORS, cross_origin
    from werkzeug.utils import secure_filename
    import os
    
    app = Flask(__name__)
    CORS(app)

    @app.after_request
    def add_cors_headers(response):
        response.headers['Access-Control-Allow-Origin'] = '*'
        response.headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS'
        response.headers['Access-Control-Allow-Headers'] = 'Content-Type, Authorization'
        return response
    app.config['UPLOAD_FOLDER'] = 'uploads'
    app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
    
    # Create upload folder
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    
    # Initialize model
    try:
        inference = FairFaceInference()
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Error loading model: {e}")
        inference = None
    
    @app.route('/predict', methods=['POST'])
    @cross_origin()
    def predict():
        if inference is None:
            return jsonify({'error': 'Model not loaded'}), 500
        
        if 'image' not in request.files:
            return jsonify({'error': 'No image file provided'}), 400
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': 'No image file selected'}), 400
        
        if file:
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            try:
                result = inference.predict_single(filepath)
                # Clean up uploaded file
                os.remove(filepath)
                return jsonify(result)
            except Exception as e:
                # Clean up uploaded file
                if os.path.exists(filepath):
                    os.remove(filepath)
                return jsonify({'error': str(e)}), 500
    
    @app.route('/predict_group', methods=['POST', 'OPTIONS'])
    @cross_origin()
    def predict_group():
        if request.method == 'OPTIONS':
            return ('', 204)
        if inference is None:
            return jsonify({'error': 'Model not loaded'}), 500
        if 'image' not in request.files:
            return jsonify({'error': 'No image file provided'}), 400
        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': 'No image file selected'}), 400
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        try:
            result = inference.analyze_group(filepath)
            os.remove(filepath)
            resp = make_response(jsonify(result), 200)
            resp.headers['Access-Control-Allow-Origin'] = '*'
            resp.headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS'
            resp.headers['Access-Control-Allow-Headers'] = 'Content-Type, Authorization'
            return resp
        except Exception as e:
            if os.path.exists(filepath):
                os.remove(filepath)
            return jsonify({'error': str(e)}), 500

    @app.route('/health', methods=['GET'])
    @cross_origin()
    def health():
        resp = make_response(jsonify({'status': 'healthy', 'model_loaded': inference is not None}), 200)
        resp.headers['Access-Control-Allow-Origin'] = '*'
        resp.headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS'
        resp.headers['Access-Control-Allow-Headers'] = 'Content-Type, Authorization'
        return resp
    
    return app

def main():
    """Main function for testing inference"""
    print("FairFace Inference Script")
    print("=" * 40)
    
    # Check if model exists
    model_path = 'trained_model.pth'
    if not os.path.exists(model_path):
        print(f"Model file not found: {model_path}")
        print("Please run train_model.py first to train the model.")
        return
    
    # Initialize inference
    try:
        inference = FairFaceInference(model_path)
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Error loading model: {e}")
        return
    
    # Example usage
    print("\nExample usage:")
    print("1. For single image prediction:")
    print("   result = inference.predict_single('path/to/image.jpg')")
    print("   print(result)")
    
    print("\n2. For batch prediction:")
    print("   results = inference.predict_batch(['img1.jpg', 'img2.jpg'])")
    print("   print(results)")
    
    print("\n3. For web API:")
    print("   app = create_web_api()")
    print("   app.run(debug=True, port=5000)")
    
    # Test with a sample image if provided
    test_image = input("\nEnter path to test image (or press Enter to skip): ").strip()
    if test_image and os.path.exists(test_image):
        print(f"\nTesting with image: {test_image}")
        result = inference.predict_single(test_image)
        print(f"Result: {json.dumps(result, indent=2)}")

if __name__ == "__main__":
    main()

