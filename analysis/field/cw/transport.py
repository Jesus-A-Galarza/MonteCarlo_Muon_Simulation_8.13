"""Exact range addition/inversion within the deterministic continuous-slowing-down model."""
import numpy as np


def traverse(energy_mev, sections, materials, backward=False):
    energy = np.array(energy_mev, dtype=float, copy=True)
    depth = np.zeros_like(energy)
    for s in sections if backward else reversed(sections):
        rho, table = materials[s.material]
        x = s.length_m*100*rho
        depth[s.ray] += x
        old = energy[s.ray]
        energy[s.ray] = table.before(old, x) if backward else table.after(old, x)
    return energy, depth
