import sys
from importlib.metadata import version

# Same importy są testem: jeśli któryś pakiet jest zepsuty, tu poleci błąd
import cv2          # OpenCV
import torch        # PyTorch
import ultralytics  # YOLO

print("Python     ", sys.version.split()[0])
print("OpenCV     ", cv2.__version__)
print("PyTorch    ", torch.__version__)
print("Ultralytics", version("ultralytics"))
print("MPS (GPU w Macu):", torch.backends.mps.is_available())