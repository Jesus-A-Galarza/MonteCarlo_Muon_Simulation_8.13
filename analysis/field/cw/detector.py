"""Parallel scintillator midplanes. Geometry weights have units cm² sr."""
import numpy as np
from scipy.spatial.transform import Rotation
from .geometry import intersection


def telescope_rotation(det):
    """Rotate the stack normal from vertical towards azimuth measured from +x."""
    return Rotation.from_euler('yz', [det.get('tilt_deg', 0), det.get('azimuth_deg', 0)],
                               degrees=True).as_matrix()


def rays(det, xyz, n, rng, pair=True, pose=None):
    w, h = det['face_cm']
    thick = det['thickness_cm']
    d = det['separation_cm']
    xy = (rng.random((n, 2)) - .5)*[w, h]
    upper_local = np.column_stack((xy, np.zeros(n)))/100
    lower_center = np.r_[det.get('offset_cm', [0, 0]), -d]/100
    if pair:
        xy_lower = (rng.random((n, 2)) - .5)*[w, h]
        lower_local = lower_center + np.column_stack((xy_lower, np.zeros(n)))/100
        direction = upper_local - lower_local
        direction /= np.linalg.norm(direction, axis=1)[:, None]
        weight = (w*h)**2 / d**2 * direction[:, 2]**4
    else:
        cosine = np.sqrt(rng.random(n))
        phi = rng.uniform(0, 2*np.pi, n)
        sine = np.sqrt(1-cosine**2)
        direction = np.column_stack((sine*np.cos(phi), sine*np.sin(phi), cosine))
        weight = np.full(n, np.pi*w*h)
    size = np.array([w, h, thick])/100
    def chord(center):
        a, b = intersection(upper_local, direction, center, size, forward=False)
        return (b - a)*100
    chords = [chord(np.zeros(3))]
    if pair:
        chords.append(chord(lower_center))
    pose = telescope_rotation(det) if pose is None else pose
    world_direction = direction @ pose.T
    origin = upper_local @ pose.T + xyz
    # A wide tilted pair also admits down-going rays entering the other paddle first.
    reverse = world_direction[:, 2] < 0
    if np.any(reverse):
        world_direction[reverse] *= -1
        if pair:
            origin[reverse] = lower_local[reverse] @ pose.T + xyz
            chords[0][reverse], chords[1][reverse] = chords[1][reverse], chords[0][reverse]
    return origin, world_direction, weight, chords


def accidental_hz(r1, r2, halfwindow_us=3.0):
    """Manual convention: coincidences for either arrival order, |dt| < halfwindow."""
    return 2*r1*r2*halfwindow_us*1e-6
