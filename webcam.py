from ultralytics import YOLO

# Load your trained model weights
model = YOLO("runs/detect/runs/custom_train-2/weights/best.pt")

# Start live webcam feed (source="0" uses built-in camera)
model.predict(source="0", show=True)