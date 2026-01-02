import os
import cv2
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
from ultralytics import YOLO
import easyocr

app = Flask(__name__)
CORS(app)  # Allows your mobile phone to talk to your PC

# --- AI INITIALIZATION ---
# Using YOLOv8 for plate localization and EasyOCR for character reading
model = YOLO('yolov8n.pt')  # Ensure you have the weights file or it will download automatically
reader = easyocr.Reader(['en']) # English OCR

@app.route('/scan', methods=['POST'])
def scan_plate():
    if 'image' not in request.files:
        return jsonify({"error": "No image uploaded"}), 400
    
    # 1. Convert uploaded file to OpenCV format
    file = request.files['image'].read()
    npimg = np.frombuffer(file, np.uint8)
    img = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

    # 2. YOLOv8 Detection
    results = model(img)
    plate_text = "Not Found"

    for r in results:
        # We look for the bounding boxes detected by YOLO
        for box in r.boxes.xyxy:
            x1, y1, x2, y2 = map(int, box)
            
            # 3. Crop image to the detected plate area
            # We add a small padding to help the OCR read better
            crop = img[y1:y2, x1:x2]
            
            # 4. Read Text using EasyOCR
            ocr_res = reader.readtext(crop)
            
            if ocr_res:
                # Get the text with the highest confidence
                raw_text = ocr_res[0][1]
                # Clean the text: remove spaces and special characters
                plate_text = "".join(e for e in raw_text if e.isalnum()).upper()
                break # Stop after finding the first valid plate

    # 5. Return result to the phone (Does NOT save to sheet here)
    return jsonify({
        "plate": plate_text,
        "status": "Success" if plate_text != "Not Found" else "Failed"
    })

if __name__ == '__main__':
    # '0.0.0.0' is important! It lets your phone access the PC via the PC's IP address.
    app.run(host='0.0.0.0', port=5000)