"""Vertical, parallel horizontal scintillator midplanes. All geometry weights have units cm² sr."""
import numpy as np
from .geometry import intersection


def rays(det, xyz, n, rng, pair=True):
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
    return upper_local + xyz, direction, weight, chords


def accidental_hz(r1, r2, halfwindow_us=3.0):
    """Manual convention: coincidences for either arrival order, |dt| < halfwindow."""
    return 2*r1*r2*halfwindow_us*1e-6
