import numpy as np
import math

def iou_from_masks(a, b):
    """
    Calculate Intersection over Union (IoU) between two binary masks.
    
    Args:
        a: First binary mask (numpy array)
        b: Second binary mask (numpy array)
    
    Returns:
        IoU value between 0.0 and 1.0
    """
    if a is None or b is None or a.size == 0 or b.size == 0:
        return 0.0
    
    # Ensure masks are boolean
    a = a > 0
    b = b > 0
    
    # Ensure same shape
    if a.shape != b.shape:
        return 0.0
    
    inter = np.logical_and(a, b).sum()
    if inter == 0:
        return 0.0
    
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 0.0
    
    return float(inter) / float(union)

def centroid_distance(p, q):
    """
    Calculate Euclidean distance between two 2D points.
    
    Args:
        p: First point as (x, y) tuple or list
        q: Second point as (x, y) tuple or list
    
    Returns:
        Euclidean distance as float
    """
    if p is None or q is None or len(p) < 2 or len(q) < 2:
        return float('inf')
    
    return math.hypot(p[0] - q[0], p[1] - q[1])
