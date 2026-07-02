import os
import cv2
from rapidocr_onnxruntime import RapidOCR

engine = RapidOCR()
image_path = r"C:\Users\USER\Downloads\plate_dashboard\plate_number.png"

if not os.path.exists(image_path):
    print(f"❌ Error: Path does not exist: {image_path}")
else:
    try:
        img = cv2.imread(image_path)
        result, elapse = engine(img)
        
        print(f"--- Processing complete in {elapse:.2f}s ---")
        
        if result is not None and len(result) > 0:
            for line in result:
                # RapidOCR structure: [ [box_coords], text, confidence ]
                # Let's unpack it cleanly
                box = line[0]
                text = line[1]
                raw_score = line[2]
                
                # If raw_score is a list or tuple (e.g., [0.98]), grab the first element
                if isinstance(raw_score, (list, tuple)):
                    score = float(raw_score[0])
                else:
                    score = float(raw_score)
                
                print(f"Text Found: '{text}' | Confidence: {score:.2f}")
        else:
            print("No text detected on the license plate.")
            
    except Exception as e:
        print(f"An error occurred during inference: {e}")