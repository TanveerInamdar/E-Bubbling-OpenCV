import cv2
import numpy as np

# Use circular/elliptical kernel for better bubble shape preservation
_K3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

def segment_frame(frame_bgr, invert=False, min_area=20, min_circularity=0.3):
    """
    Segment bubbles from a video frame using background subtraction and morphological operations.
    
    Args:
        frame_bgr: Input frame in BGR format
        invert: If True, invert the binary mask (for dark bubbles on light background)
        min_area: Minimum area in pixels for a segment to be considered a bubble
        min_circularity: Minimum circularity (0-1) to filter non-bubble shapes. 
                        1.0 = perfect circle, lower values allow more elongated shapes.
                        Typical bubbles: 0.3-0.7
    
    Returns a dict:
      masks: list of HxW uint8 binary masks
      contours: list of contours for drawing
      centroids: list of (x, y)
      areas: list of int areas
      label_img: HxW int32 labels for debugging
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return {
            "masks": [],
            "contours": [],
            "centroids": [],
            "areas": [],
            "label_img": np.zeros((100, 100), dtype=np.int32),
        }
    
    # Convert to grayscale
    if len(frame_bgr.shape) == 3:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame_bgr.copy()
    
    # Apply Gaussian blur to reduce noise
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    # Background estimation using median blur (robust to outliers)
    bg = cv2.medianBlur(gray, 31)
    
    # Normalize by subtracting background
    norm = cv2.subtract(gray, bg)
    
    # Apply Otsu's thresholding for automatic threshold selection
    _, bw = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if invert:
        bw = cv2.bitwise_not(bw)

    # Morphological operations to clean up noise
    # Opening removes small noise
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, _K3, iterations=1)
    # Closing fills small holes
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, _K3, iterations=1)

    # Connected components to find individual bubbles
    num, labels = cv2.connectedComponents(bw)

    masks, contours, centroids, areas = [], [], [], []
    for lid in range(1, num):  # Skip label 0 (background)
        m = (labels == lid).astype(np.uint8) * 255
        area = int(m.sum() // 255)
        
        # Filter by minimum area
        if area < min_area:
            continue
        
        # Find contours for this component
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        
        # Use the largest contour (in case of multiple contours)
        cnt = max(cnts, key=cv2.contourArea)
        
        # Shape validation: Calculate circularity to filter non-bubble artifacts
        # Circularity = 4π * area / perimeter^2
        # Perfect circle = 1.0, lower values = more elongated/irregular
        perimeter = cv2.arcLength(cnt, True)
        if perimeter > 0:
            circularity = (4.0 * np.pi * area) / (perimeter * perimeter)
            if circularity < min_circularity:
                continue  # Reject non-circular shapes (likely artifacts)
        
        # Calculate centroid
        M = cv2.moments(cnt)
        if M["m00"] == 0:
            continue
        
        cx = M["m10"] / M["m00"]
        cy = M["m01"] / M["m00"]
        
        # Ensure centroid is within frame bounds
        h, w = frame_bgr.shape[:2]
        cx = max(0, min(w - 1, cx))
        cy = max(0, min(h - 1, cy))
        
        masks.append(m)
        contours.append(cnt)
        centroids.append((cx, cy))
        areas.append(area)

    return {
        "masks": masks,
        "contours": contours,
        "centroids": centroids,
        "areas": areas,
        "label_img": labels,
    }

