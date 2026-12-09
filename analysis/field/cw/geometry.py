"""Right-handed metres. Local rotations roll X, pitch Y, yaw Z, in that order."""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation


def rotation(box):
    return Rotation.from_euler('xyz', box.get('rotation_deg', [0, 0, 0]), degrees=True).as_matrix()


def intersection(origin, direction, center, size, matrix=None, forward=True):
    """Distances along unit rays to entry and exit; a miss has both values zero."""
    o = origin - np.asarray(center)
    d = direction
    if matrix is not None:
        o, d = o @ matrix, d @ matrix
    half = np.asarray(size)/2
    parallel = np.abs(d) < 1e-14
    divisor = np.where(parallel, 1, d)
    a, b = (-half - o)/divisor, (half - o)/divisor
    enter = np.max(np.where(parallel, -np.inf, np.minimum(a, b)), axis=1)
    leave = np.min(np.where(parallel, np.inf, np.maximum(a, b)), axis=1)
    if forward:
        enter = np.maximum(0, enter)
    hit = (leave > enter) & ~np.any(parallel & (np.abs(o) > half), axis=1)
    return np.where(hit, enter, 0), np.where(hit, leave, 0)


@dataclass
class Segment:
    material: str
    ray: np.ndarray
    length_m: np.ndarray


def segments(origin, direction, boxes, max_distance=None):
    """Resolve intervals nearest detector first. Later boxes override earlier ones, including voids."""
    if not boxes:
        return []
    spans = [intersection(origin, direction, b['center_m'], b['size_m'], rotation(b)) for b in boxes]
    lo, hi = (np.column_stack(v) for v in zip(*spans))
    if max_distance is not None:
        lo = np.minimum(lo, max_distance[:, None])
        hi = np.minimum(hi, max_distance[:, None])
    cuts = np.sort(np.column_stack([lo, hi]), axis=1)
    out = []
    for near, far in zip(cuts.T[:-1], cuts.T[1:]):
        candidates = np.flatnonzero(far > near + 1e-12)
        if not candidates.size:
            continue
        mid = ((far[candidates] + near[candidates])/2)[:, None]
        active = (mid > lo[candidates]) & (mid < hi[candidates])
        last = np.max(np.where(active, np.arange(len(boxes)), -1), axis=1)
        for idx in np.unique(last):
            if idx < 0 or boxes[idx]['material'] == 'void':
                continue
            rays = candidates[last == idx]
            out.append(Segment(boxes[idx]['material'], rays, far[rays]-near[rays]))
    return out


class OccupiedStation(ValueError):
    pass


def require_clear_station(top, det, boxes, pose=None):
    """Check active-volume corners and centers against the resolved structural volumes."""
    w,h=np.array(det['face_cm'])/100
    t=det['thickness_cm']/100
    offsets=np.array([[x,y,z] for x in [-w/2,0,w/2] for y in [-h/2,0,h/2] for z in [-t/2,0,t/2]])
    lower_center=np.r_[det.get('offset_cm',[0,0]),-det['separation_cm']]/100
    points=np.vstack([offsets,offsets+lower_center])
    if pose is not None:
        points=points @ pose.T
    points=points+top
    occupied=np.zeros(len(points),dtype=bool)
    for b in boxes:
        local=(points-b['center_m']) @ rotation(b)
        inside=np.all(np.abs(local) < np.array(b['size_m'])/2-1e-9,axis=1)
        occupied[inside]=b['material'] not in ('void','air')
    if occupied.any():
        raise OccupiedStation("Active detector intersects a structural solid; move it into free space.")
