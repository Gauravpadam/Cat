"""Vision module for Cat assistant using multimodal LLM.

This module captures frames from webcam, blurs faces for privacy,
and uses a multimodal model (minicpm-v via Ollama) to describe the scene.
"""

import cv2
import time
import base64
from datetime import datetime
from typing import Optional
from pathlib import Path


class VisionDescriber:
    """Multimodal vision describer using Ollama with face blurring."""
    
    def __init__(
        self,
        camera_index: int = 0,
        model: str = "ministral-3:3b",
        ollama_base_url: str = "http://localhost:11434",
        captures_dir: str = "cat/captures",
        blur_faces: bool = True,
    ) -> None:
        self._camera_index = camera_index
        self._model = model
        self._ollama_base_url = ollama_base_url
        self._captures_dir = Path(captures_dir)
        self._blurred_dir = self._captures_dir / "blurred"
        self._captures_dir.mkdir(parents=True, exist_ok=True)
        self._blurred_dir.mkdir(parents=True, exist_ok=True)
        self._blur_faces = blur_faces
        self._face_detector = None
    
    def _get_face_detector(self):
        """Lazy-load MTCNN face detector."""
        if self._face_detector is None:
            from mtcnn import MTCNN
            self._face_detector = MTCNN()
        return self._face_detector
    
    def _blur_faces_in_image(self, image):
        """Detect and blur faces in image (in-place)."""
        detector = self._get_face_detector()
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        faces = detector.detect_faces(rgb)
        
        print(f"[Vision] Found {len(faces)} face(s) to blur", flush=True)
        
        for face in faces:
            x, y, w, h = face['box']
            x, y = max(0, x), max(0, y)
            x2, y2 = min(image.shape[1], x + w), min(image.shape[0], y + h)
            
            if x2 > x and y2 > y:
                roi = image[y:y2, x:x2]
                blurred = cv2.GaussianBlur(roi, (99, 99), 30)
                image[y:y2, x:x2] = blurred
    
    def _capture_frame(self) -> Optional[str]:
        """Capture a frame from webcam, blur faces, and save it."""
        print(f"[Vision] Opening camera {self._camera_index}...", flush=True)
        cap = cv2.VideoCapture(self._camera_index)
        
        if not cap.isOpened():
            print("[Vision] Error: Could not open camera", flush=True)
            return None
        
        try:
            print("[Vision] Warming up camera...", flush=True)
            for _ in range(10):
                cap.read()
            time.sleep(0.3)
            
            print("[Vision] Capturing frame...", flush=True)
            ret, frame = cap.read()
            
            if not ret or frame is None:
                print("[Vision] Error: Could not read frame", flush=True)
                return None
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"capture_{timestamp}.jpg"
            
            # Blur faces if enabled
            if self._blur_faces:
                print("[Vision] Blurring faces for privacy...", flush=True)
                try:
                    self._blur_faces_in_image(frame)
                    filepath = self._blurred_dir / filename
                except Exception as e:
                    print(f"[Vision] Face blur failed: {e}", flush=True)
                    filepath = self._captures_dir / filename
            else:
                filepath = self._captures_dir / filename
            
            cv2.imwrite(str(filepath), frame)
            print(f"[Vision] Saved frame to {filepath}", flush=True)
            
            return str(filepath)
            
        finally:
            cap.release()
    
    def _encode_image_base64(self, image_path: str) -> str:
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    
    def _describe_with_ollama(self, image_path: str) -> str:
        import requests
        
        print(f"[Vision] Sending to {self._model} for analysis...", flush=True)
        
        image_b64 = self._encode_image_base64(image_path)
        
        url = f"{self._ollama_base_url}/api/generate"
        payload = {
            "model": self._model,
            "prompt": "Describe what you see in this image in 1-2 sentences. Be concise and natural.",
            "images": [image_b64],
            "stream": False,
        }
        
        try:
            response = requests.post(url, json=payload, timeout=60)
            response.raise_for_status()
            
            result = response.json()
            description = result.get("response", "").strip()
            
            return description if description else "I captured an image but couldn't describe it."
            
        except requests.exceptions.Timeout:
            return "Sorry, the vision model took too long to respond."
        except requests.exceptions.RequestException as e:
            print(f"[Vision] Ollama request error: {e}", flush=True)
            return "Sorry, I couldn't connect to the vision model."
    
    def get_scene_description(self) -> str:
        print("[Vision] Capturing and analyzing scene...", flush=True)
        
        image_path = self._capture_frame()
        
        if image_path is None:
            return "I can't see anything right now. The camera might not be available."
        
        description = self._describe_with_ollama(image_path)
        print(f"[Vision] Description: {description}", flush=True)
        return description


# Alias for backward compatibility
ObjectDetector = VisionDescriber
