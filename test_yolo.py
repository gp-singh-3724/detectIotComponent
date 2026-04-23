import cv2
from ultralytics import YOLO
import torch

# 1. Check for Mac GPU acceleration (MPS)
device = 'mps' if torch.backends.mps.is_available() else 'cpu'
print(f"Using device: {device}")

# 2. Load the model
# model = YOLO("yolo26n.pt").to(device)
model = YOLO("runs/detect/train/weights/best.pt")

# 3. Open Camera (Using AVFOUNDATION for Mac stability)
# If '0' doesn't work, try '1' or '2'
cap = cv2.VideoCapture(1, cv2.CAP_AVFOUNDATION)

if not cap.isOpened():
    print("Error: Could not open camera. Check System Settings > Privacy > Camera.")
    exit()

print("Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLO inference
    # imgsz=320 speeds up processing on laptops
    results = model(frame, stream=True, device=device, imgsz=320)

    for r in results:
        annotated_frame = r.plot() # Draws the boxes automatically

    # Display the frame
    cv2.imshow("YOLO LED Detection", annotated_frame)

    # Break loop on 'q' key press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()