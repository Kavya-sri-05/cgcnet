import cv2
import numpy as np
from skimage import morphology

def probability_thresholding(prob_map, threshold=0.5):
    return (prob_map > threshold).astype(np.uint8)

def remove_small_objects(mask, min_size=100):
    return morphology.remove_small_objects(mask.astype(bool), min_size=min_size).astype(np.uint8)

def morphological_closing(mask, kernel_size=5):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

def boundary_smoothing(mask):
    return cv2.GaussianBlur(mask.astype(np.float32), (3, 3), 0)

def refine_mask(prob_map):
    mask = probability_thresholding(prob_map)
    mask = remove_small_objects(mask)
    mask = morphological_closing(mask)
    mask = boundary_smoothing(mask)
    return mask
