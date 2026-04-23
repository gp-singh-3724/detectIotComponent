from ultralytics import YOLO

# Load the model
model = YOLO("yolo26n.pt") 

# Start Training
results = model.train(
    data="data.yaml",
    epochs=100,         # Increased epochs for more data
    imgsz=1024,         # CRITICAL: Higher res for tiny LEDs
    batch=8,            # Keep 8 to avoid memory issues on Mac
    device="mps",       # Mac GPU
    
    # --- Fine-Tuning for 100 Images ---
    dropout=0.15,       # Slightly higher dropout to prevent overfitting
    freeze=5,           # Allow more layers to learn
    patience=30,        # Give it more time to improve
    
    # --- Enhanced Augmentation ---
    mosaic=1.0,         # Stitches images to help with small objects
    hsv_v=0.4,          # High brightness variation for LED 'Glow'
    degrees=15.0,       # Better rotation handling
    fliplr=0.5,         # Horizontal flip (useful if device is rotated)
    scale=0.6           # Helps with distance changes
)
# from ultralytics import YOLO

# # Load the smallest model - it generalizes better on tiny data
# model = YOLO("yolo26n.pt") 

# model.train(
#     data="data.yaml",
#     epochs=100,         # You don't need 300+ for 10 images
#     imgsz=640,          # High res for small LEDs
#     batch=2,            # Small batch for small data
    
#     # --- ANTI-OVERFITTING SETTINGS ---
#     patience=10,        # Stop early if validation doesn't improve
#     dropout=0.1,        # Randomly shut off neurons to prevent memorization
#     freeze=10,          # Freeze first 10 layers (keep the "brain" stable)
    
#     # --- BOOST AUGMENTATION ---
#     # Since you only have 10 images, we make the AI "imagine" variations
#     augment=True,
#     degrees=15.0,       # Randomly rotate images (good for handheld devices)
#     hsv_h=0.015,        # Randomly shift colors (good for varying LED glow)
#     hsv_v=0.4,          # Randomly shift brightness (crucial for "ON" state)
#     scale=0.5,          # Randomly zoom in/out
#     flipud=0.5          # Flip upside down (useful if held differently)
# )