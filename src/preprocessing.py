import cv2
import numpy as np
from PIL import Image
from torchvision import transforms

# ImageNet mean and std for normalization
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

def clahe_enhancement(img):
    # Ensure input is uint8 and in RGB
    if img.dtype != np.uint8:
        img = (img * 255).clip(0, 255).astype(np.uint8)
    if img.shape[2] == 4:
        img = img[:, :, :3]  # Remove alpha if present

    img_lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(img_lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))  # Moderate clipLimit
    l = clahe.apply(l)
    # Increase brightness by adding offset (safe for uint8)
    l = cv2.add(l, 60)  # Add 60 to brightness
    img_lab = cv2.merge((l, a, b))
    img_clahe = cv2.cvtColor(img_lab, cv2.COLOR_LAB2RGB)

    # Optional: gentle gamma correction for natural brightness
    gamma = 1.1
    img_clahe = np.clip((img_clahe / 255.0) ** gamma * 255.0, 0, 255).astype(np.uint8)

    return img_clahe

def resize_and_pad(img, size=(1024, 1024)):
    h, w = img.shape[:2]
    scale = min(size[0]/h, size[1]/w)
    nh, nw = int(h*scale), int(w*scale)
    img_resized = cv2.resize(img, (nw, nh))
    pad_h = size[0] - nh
    pad_w = size[1] - nw
    top = pad_h // 2
    bottom = pad_h - top
    left = pad_w // 2
    right = pad_w - left
    img_padded = cv2.copyMakeBorder(img_resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)
    return img_padded

def normalize(img):
    img = img.astype(np.float32) / 255.0
    img = transforms.ToTensor()(img)
    img = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)(img)
    return img

def augment(img):
    aug_transforms = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(90),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    ])
    img = Image.fromarray(img)
    img = aug_transforms(img)
    img = np.array(img)
    return img

def preprocess_pipeline(img, size=(1024, 1024), augment_data=False):
    img = clahe_enhancement(img)
    img = resize_and_pad(img, size)
    if augment_data:
        img = augment(img)
    img = normalize(img)
    return img
