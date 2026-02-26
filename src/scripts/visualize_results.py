import cv2
import numpy as np
import matplotlib.pyplot as plt

def save_image(img, path):
    cv2.imwrite(path, img)

def visualize_pipeline(images, paths):
    for img, path in zip(images, paths):
        save_image(img, path)
        plt.figure()
        plt.imshow(img, cmap='gray' if len(img.shape)==2 else None)
        plt.title(path)
        plt.axis('off')
        plt.savefig(path.replace('.png', '_vis.png'))
        plt.close()
