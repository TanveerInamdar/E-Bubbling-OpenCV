from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Set, Optional
import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment
from .utils import iou_from_masks, centroid_distance

class DSU:
    """
    Disjoint Set Union (Union-Find) data structure for tracking bubble clusters.
    Used to group tracks that have merged or split.
    """
    def __init__(self):
        self.parent: Dict[int, int] = {}

    def add(self, x: int):
        """Add a new element to the DSU."""
        if x not in self.parent:
            self.parent[x] = x

    def find(self, x: int) -> int:
        """
        Find the root of element x with path compression.
        If x is not in the DSU, add it first.
        """
        if x not in self.parent:
            self.parent[x] = x
            return x
        
        # Path compression for efficiency
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a: int, b: int):
        """Union two elements, merging their clusters."""
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra

@dataclass
class Track:
    track_id: int
    cluster_id: int
    centroid: Tuple[float, float]
    area: float
    last_seen: int
    alive: bool = True
    kalman: Optional[cv2.KalmanFilter] = field(default=None, init=False)

class Tracker:
    def __init__(self, max_age=5, dist_gate=50.0, iou_gate=0.15, area_ratio=(0.5, 2.0), use_kalman=True):
        self.max_age = max_age
        self.dist_gate = dist_gate
        self.iou_gate = iou_gate
        self.area_ratio = area_ratio
        self.use_kalman = use_kalman

        self.tracks: Dict[int, Track] = {}
        self.next_tid: int = 0

        self.dsu = DSU()
        self.cluster_reps: Set[int] = set()

        self.prev_masks: List[np.ndarray] = []
        self.prev_tids: List[int] = []

    def _create_kalman_filter(self, initial_centroid: Tuple[float, float]) -> cv2.KalmanFilter:
        """Create and initialize a Kalman filter for tracking bubble position and velocity."""
        kf = cv2.KalmanFilter(4, 2)  # 4 state vars (x, y, vx, vy), 2 measurements (x, y)
        
        # State transition matrix (constant velocity model)
        kf.transitionMatrix = np.array([
            [1, 0, 1, 0],  # x' = x + vx
            [0, 1, 0, 1],  # y' = y + vy
            [0, 0, 1, 0],  # vx' = vx
            [0, 0, 0, 1]   # vy' = vy
        ], dtype=np.float32)
        
        # Measurement matrix (we only observe position)
        kf.measurementMatrix = np.array([
            [1, 0, 0, 0],  # measure x
            [0, 1, 0, 0]   # measure y
        ], dtype=np.float32)
        
        # Process noise covariance (how much we trust the model)
        kf.processNoiseCov = 0.03 * np.eye(4, dtype=np.float32)
        
        # Measurement noise covariance (how much we trust measurements)
        kf.measurementNoiseCov = 0.3 * np.eye(2, dtype=np.float32)
        
        # Error covariance (initial uncertainty)
        kf.errorCovPost = 0.1 * np.eye(4, dtype=np.float32)
        
        # Initialize state
        kf.statePre = np.array([initial_centroid[0], initial_centroid[1], 0.0, 0.0], dtype=np.float32)
        kf.statePost = np.array([initial_centroid[0], initial_centroid[1], 0.0, 0.0], dtype=np.float32)
        
        return kf
    
    def _new_track(self, centroid, area, frame_idx) -> int:
        tid = self.next_tid
        self.next_tid += 1
        self.dsu.add(tid)
        rep = self.dsu.find(tid)
        t = Track(track_id=tid, cluster_id=rep, centroid=tuple(centroid), area=float(area), last_seen=frame_idx, alive=True)
        
        # Initialize Kalman filter if enabled
        if self.use_kalman:
            t.kalman = self._create_kalman_filter(tuple(centroid))
        
        self.tracks[tid] = t
        self.cluster_reps.add(rep)
        return tid

    def _assign(self, seg, frame_idx):
        currN = len(seg["masks"])
        prevN = len(self.prev_masks)
        if prevN == 0 or currN == 0:
            return [], list(range(currN)), list(range(prevN)), {"prev_to_curr": {}, "curr_to_prev": {}}, {}

        cost = np.full((prevN, currN), 1.0, dtype=float)
        gates = np.zeros((prevN, currN), dtype=bool)
        iou_cache = {}  # Cache IoU calculations

        # prev index to tid
        prev_idx_to_tid = {i: self.prev_tids[i] for i in range(prevN)}

        # Predict positions using Kalman filters for better matching
        predicted_centroids = {}
        for i in range(prevN):
            tid = prev_idx_to_tid[i]
            if tid is None or tid == -1 or tid not in self.tracks:
                continue
            t = self.tracks[tid]
            if self.use_kalman and t.kalman is not None:
                # Predict next position using Kalman filter
                prediction = t.kalman.predict()
                predicted_centroids[i] = (float(prediction[0]), float(prediction[1]))
            else:
                # Fallback to current centroid if Kalman not available
                predicted_centroids[i] = t.centroid

        for i in range(prevN):
            tid = prev_idx_to_tid[i]
            if tid is None or tid == -1 or tid not in self.tracks:
                continue
            t = self.tracks[tid]
            predicted_pos = predicted_centroids.get(i, t.centroid)
            
            for j in range(currN):
                area_ratio = seg["areas"][j] / max(t.area, 1e-6)
                if not (self.area_ratio[0] <= area_ratio <= self.area_ratio[1]):
                    continue
                # Use predicted position for distance calculation
                if centroid_distance(predicted_pos, seg["centroids"][j]) > self.dist_gate:
                    continue
                # Cache IoU calculation
                cache_key = (i, j)
                if cache_key not in iou_cache:
                    iou_cache[cache_key] = iou_from_masks(self.prev_masks[i], seg["masks"][j])
                iou = iou_cache[cache_key]
                if iou < self.iou_gate:
                    continue
                cost[i, j] = 1.0 - iou
                gates[i, j] = True

        row_ind, col_ind = linear_sum_assignment(cost)
        matches, um_curr, um_prev = [], set(range(currN)), set(range(prevN))
        for r, c in zip(row_ind, col_ind):
            if gates[r, c]:
                matches.append((r, c))
                um_curr.discard(c)
                um_prev.discard(r)

        # Build overlap for merge and split tests - reuse IoU from matching
        prev_to_curr, curr_to_prev = {}, {}
        
        for i in range(prevN):
            for j in range(currN):
                # Use cached IoU if available, otherwise calculate
                cache_key = (i, j)
                if cache_key not in iou_cache:
                    iou_cache[cache_key] = iou_from_masks(self.prev_masks[i], seg["masks"][j])
                iou = iou_cache[cache_key]
                
                if iou >= self.iou_gate:
                    prev_to_curr.setdefault(i, []).append(j)
                    curr_to_prev.setdefault(j, []).append(i)

        graphs = {"prev_to_curr": prev_to_curr, "curr_to_prev": curr_to_prev}
        return matches, list(um_curr), list(um_prev), graphs, iou_cache

    def _handle_merge(self, prev_idxs, curr_j, seg, iou_cache=None):
        # Reuse cached IoU if available
        if iou_cache is not None:
            ious = [iou_cache.get((i, curr_j), iou_from_masks(self.prev_masks[i], seg["masks"][curr_j])) for i in prev_idxs]
        else:
            ious = [iou_from_masks(self.prev_masks[i], seg["masks"][curr_j]) for i in prev_idxs]
        anchor_i = prev_idxs[int(np.argmax(ious))]
        anchor_tid = self.prev_tids[anchor_i]
        anchor_rep = self.dsu.find(anchor_tid)

        # Union all into anchor
        old_reps = set()
        for i in prev_idxs:
            tid = self.prev_tids[i]
            old_reps.add(self.dsu.find(tid))
            self.dsu.union(anchor_tid, tid)

        new_rep = self.dsu.find(anchor_tid)

        # Update cluster reps set
        for r in old_reps:
            if r in self.cluster_reps:
                self.cluster_reps.discard(r)
        self.cluster_reps.add(new_rep)

        # Update anchor geometry
        t = self.tracks[anchor_tid]
        new_centroid = tuple(seg["centroids"][curr_j])
        t.centroid = new_centroid
        t.area = float(seg["areas"][curr_j])
        t.cluster_id = new_rep
        t.alive = True
        
        # Update Kalman filter with measurement
        if self.use_kalman and t.kalman is not None:
            measurement = np.array([[new_centroid[0]], [new_centroid[1]]], dtype=np.float32)
            t.kalman.correct(measurement)

        # Retire non anchors
        for i in prev_idxs:
            if i == anchor_i:
                continue
            tid = self.prev_tids[i]
            if tid in self.tracks:
                self.tracks[tid].alive = False

        return f"merge {len(prev_idxs)}->1 to cluster {new_rep}"

    def _handle_split(self, prev_i, curr_js, seg, frame_idx):
        parent_tid = self.prev_tids[prev_i]
        parent_rep = self.dsu.find(parent_tid)
        # Retire parent and create children that inherit the same cluster
        if parent_tid in self.tracks:
            self.tracks[parent_tid].alive = False
        for j in curr_js:
            child_tid = self._new_track(seg["centroids"][j], seg["areas"][j], frame_idx)
            self.dsu.add(child_tid)
            self.dsu.union(child_tid, parent_tid)
            self.tracks[child_tid].cluster_id = self.dsu.find(parent_tid)
            self.cluster_reps.add(self.tracks[child_tid].cluster_id)
        return f"split 1->{len(curr_js)} from track {parent_tid}"

    def update(self, seg, frame_idx):
        events = []
        matches, um_curr, _um_prev, graphs, iou_cache = self._assign(seg, frame_idx)

        matched_curr = set()
        # Apply matches
        for i, j in matches:
            tid = self.prev_tids[i]
            if tid is None or tid == -1 or tid not in self.tracks:
                continue
            t = self.tracks[tid]
            new_centroid = tuple(seg["centroids"][j])
            t.centroid = new_centroid
            t.area = float(seg["areas"][j])
            t.last_seen = frame_idx
            t.alive = True
            
            # Update Kalman filter with measurement
            if self.use_kalman and t.kalman is not None:
                measurement = np.array([[new_centroid[0]], [new_centroid[1]]], dtype=np.float32)
                t.kalman.correct(measurement)
            
            matched_curr.add(j)

        # New tracks for unmatched current segments
        for j in um_curr:
            self._new_track(seg["centroids"][j], seg["areas"][j], frame_idx)

        # Merges first - pass iou_cache if available
        for curr_j, prev_is in graphs["curr_to_prev"].items():
            alive_prev_is = [i for i in prev_is if self.prev_tids[i] is not None and self.prev_tids[i] in self.tracks and self.tracks[self.prev_tids[i]].alive]
            if len(alive_prev_is) >= 2:
                events.append(self._handle_merge(alive_prev_is, curr_j, seg, iou_cache))

        # Splits next
        for prev_i, curr_js in graphs["prev_to_curr"].items():
            new_children = [j for j in curr_js if j not in matched_curr]
            if len(new_children) >= 2 and self.prev_tids[prev_i] in self.tracks and self.tracks[self.prev_tids[prev_i]].alive:
                events.append(self._handle_split(prev_i, new_children, seg, frame_idx))

        # Age out
        for t in self.tracks.values():
            if t.alive and t.last_seen < frame_idx - self.max_age:
                t.alive = False

        # Prepare prev buffers - improved mapping
        self.prev_masks = seg["masks"]
        curr_tids = [-1] * len(seg["centroids"])
        
        # First, map matched segments
        for i, j in matches:
            tid = self.prev_tids[i]
            if tid is not None and tid != -1 and tid in self.tracks:
                curr_tids[j] = tid
        
        # Then map merged segments to the anchor track - reuse iou_cache
        for curr_j, prev_is in graphs["curr_to_prev"].items():
            if curr_j < len(curr_tids) and curr_tids[curr_j] == -1:
                alive_prev_is = [i for i in prev_is if self.prev_tids[i] is not None and self.prev_tids[i] in self.tracks and self.tracks[self.prev_tids[i]].alive]
                if len(alive_prev_is) >= 2:
                    # Use cached IoU if available
                    ious = [iou_cache.get((i, curr_j), iou_from_masks(self.prev_masks[i], seg["masks"][curr_j])) for i in alive_prev_is]
                    anchor_i = alive_prev_is[int(np.argmax(ious))]
                    curr_tids[curr_j] = self.prev_tids[anchor_i]
        
        # Finally, map unmatched segments to nearest track
        for j in range(len(seg["centroids"])):
            if curr_tids[j] == -1:
                best_tid, best_d = None, 1e9
                for t in self.tracks.values():
                    if t.alive and t.last_seen == frame_idx:
                        d = centroid_distance(seg["centroids"][j], t.centroid)
                        if d < best_d:
                            best_d = d
                            best_tid = t.track_id
                curr_tids[j] = best_tid if best_tid is not None else -1
        
        self.prev_tids = curr_tids

        # Rebuild cluster reps from alive tracks
        reps = set()
        for t in self.tracks.values():
            if t.alive:
                reps.add(self.dsu.find(t.track_id))
        if reps:
            self.cluster_reps = reps

        return len(self.cluster_reps), events
    
    def get_total_unique_bubbles(self):
        """
        Returns the total number of unique bubbles (clusters) that have ever been detected.
        This counts all unique cluster IDs that have been created.
        """
        # Get all unique cluster IDs from all tracks (including dead ones)
        all_cluster_ids = set()
        for t in self.tracks.values():
            cluster_id = self.dsu.find(t.track_id)
            all_cluster_ids.add(cluster_id)
        return len(all_cluster_ids)
    
    def get_current_unique_bubbles(self):
        """
        Returns the number of unique bubbles currently alive (visible in recent frames).
        """
        return len(self.cluster_reps)
