import cv2
import numpy as np
from skimage.morphology import skeletonize
import networkx as nx

def skeletonize_mask(mask):
    skeleton = skeletonize(mask > 0)
    return skeleton.astype(np.uint8)

def construct_graph(skeleton):
    G = nx.Graph()
    coords = np.argwhere(skeleton)
    for y, x in coords:
        G.add_node((y, x))
        for dy in [-1, 0, 1]:
            for dx in [-1, 0, 1]:
                if dy == 0 and dx == 0:
                    continue
                ny, nx_ = y + dy, x + dx
                if skeleton[ny, nx_] if 0 <= ny < skeleton.shape[0] and 0 <= nx_ < skeleton.shape[1] else False:
                    G.add_edge((y, x), (ny, nx_))
    return G

def compute_degrees(G):
    degree_dict = {}
    for node in G.nodes():
        deg = G.degree(node)
        if deg == 1:
            degree_dict[node] = 'Dead-End'
        elif deg == 2:
            degree_dict[node] = 'Straight Road'
        elif deg == 3:
            degree_dict[node] = 'T-Junction'
        elif deg >= 4:
            degree_dict[node] = 'Intersection'
    return degree_dict
