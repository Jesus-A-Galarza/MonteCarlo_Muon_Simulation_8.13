from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.ndimage import gaussian_filter
import numpy as np

from cw.detector import rays, telescope_rotation
from cw.engine import trace
from cw.geometry import intersection
from sightlines import BASE, SURVEY_FOOT_M, TOWER_ID, bounds_distance
from sightlines import mesh_hit, position_ft, read_meshes, visibility

TARGET = '#21837c'
NEIGHBOR = '#b0bac5'
SKY = '#f2f7f9'
INK = '#203344'

def nearest_structure(station, direction, meshes):
    origin = np.broadcast_to(station, direction.shape)
    closest = np.full(len(direction), np.inf)
    category = np.zeros(len(direction), int)
    for ident, (_, vertices, triangles) in meshes.items():
        lower, upper = vertices.min(axis=0), vertices.max(axis=0)
        near, far = intersection(origin, direction, (upper+lower)/2, upper-lower)
        index = np.flatnonzero((far > near) & (near < closest))
        if len(index):
            hit = mesh_hit(origin[index], direction[index], triangles)
            update = hit < closest[index]
            closest[index[update]] = hit[update]
            category[index[update]] = 1 if ident == TOWER_ID else 2
    return category

def direction_for_angles(azimuth_grid, elevation_grid):
    azimuth = np.deg2rad(azimuth_grid.ravel())
    elev = np.deg2rad(elevation_grid.ravel())
    return np.column_stack((np.sin(azimuth)*np.cos(elev),
                            np.cos(azimuth)*np.cos(elev), np.sin(elev)))

def main():
    lat, lon = 42.360045, -71.08932
    station_ft = position_ft(lat, lon)
    station_ft[2] = 17.5
    station = station_ft * SURVEY_FOOT_M
    tower_xy = position_ft(42.3603332173869, -71.0893312638333)[:2] * SURVEY_FOOT_M
    delta = tower_xy - station[:2]
    target_bearing = np.degrees(np.arctan2(*delta)) % 360
    meshes = {i: entry for i, entry in read_meshes().items()
              if bounds_distance(station, entry[1]) <= 250}

    config = json.loads((BASE.parent / 'cw_roof_fit/configs/open_sky.json').read_text())
    detector = config['detector']
    detector.update(orientation='tilted', separation_cm=5, tilt_deg=45, azimuth_deg=0)
    weights, *_ = trace(config, 'reference', 65536, 9173)
    ray_origin, directions, *_ = rays(detector, np.zeros(3), len(weights),
                                      np.random.default_rng(9173), pose=telescope_rotation(detector))
    az = np.degrees(np.arctan2(directions[:, 1], directions[:, 0]))
    el = np.degrees(np.arcsin(directions[:, 2]))
    az_edges = np.arange(-180, 181, 1)
    el_edges = np.arange(0, 91, 1)
    h, _, _ = np.histogram2d(-az, el, bins=(az_edges, el_edges), weights=weights)
    density = gaussian_filter(h.T, sigma=1.4)
    order = np.sort(density.ravel())[::-1]
    contour_level = order[np.searchsorted(np.cumsum(order), 0.68*order.sum())]

    n_az, n_elevation = 300, 180
    adges = np.linspace(-65, 65, n_az+1)
    edges = np.linspace(10, 89.9, n_elevation+1)
    da, ea = np.meshgrid((adges[1:]+adges[:-1])/2, (edges[1:]+edges[:-1])/2)
    raster_cmap = ListedColormap([SKY, TARGET, NEIGHBOR])
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.labelcolor': INK,
        'xtick.color': INK, 'ytick.color': INK, 'text.color': INK,
    })
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.65), sharey=True)
    fig.subplots_adjust(left=0.099, right=0.974, bottom=0.29, top=0.72, wspace=0.10)
    fig.text(0.099, 0.954, "Scouting the Green Building’s muon shadow",
             weight='bold', fontsize=21, va='top')
    fig.text(0.099, 0.876, 'One candidate station 32 m south of the tower · 45° telescope tilt · 5 cm sensor spacing',
             fontsize=10.5, va='top', color='#425b70')

    for idx, ax in enumerate(axes):
        bearing = (target_bearing + 180*idx) % 360
        sky = nearest_structure(station, direction_for_angles(da + bearing, ea), meshes)
        ax.pcolormesh(adges, edges, sky.reshape(ea.shape), cmap=raster_cmap,
                      vmin=-0.5, vmax=2.5, shading='flat', rasterized=True)
        ax.contour((az_edges[:-1]+az_edges[1:])/2, (el_edges[:-1]+el_edges[1:])/2,
                   density, [contour_level], colors=[INK], linewidths=1.4,
                   linestyles='dashed')
        ax.scatter([0], [45], color=INK, marker='+', s=85, linewidths=1.8, zorder=5)
        theta = np.deg2rad(90-bearing)
        c, s = np.cos(theta), np.sin(theta)
        rot = np.array([[c,-s,0], [s,c,0], [0,0,1]])
        fractions = visibility(station + ray_origin @ rot.T, directions @ rot.T, weights, meshes)
        title, label, fraction = (('Tower view', 'cross the tower', fractions[0]) if idx == 0
                                  else ('Reference view', 'cross a modeled building', fractions[2]))
        ax.set_title(f'{title}  ·  {bearing:.0f}° azimuth', pad=19,
                     loc='left', weight='bold', fontsize=12)
        ax.text(0, 1.018, f'{fraction:.1%} of weighted paths {label}',
                transform=ax.transAxes, va='bottom', fontsize=10, color='#425b70')
        ax.set_xlabel('Azimuth from pointing direction (°)', labelpad=7)
        ax.set_xlim(-65, 65)
        ax.set_ylim(10, 90)
        ax.set_xticks([-60, -30, 0, 30, 60])
        ax.set_yticks([15, 30, 45, 60, 75, 90])
        ax.grid(True, linewidth=0.55, color=INK, alpha=0.14)
        for spine in ax.spines.values():
            spine.set_color('#a4b5c2')
        print(title, round(bearing, 2), fractions, flush=True)
    axes[0].set_ylabel('Elevation above horizon (°)', labelpad=8)
    handles = [
        Patch(facecolor=TARGET, label='Green Building'),
        Patch(facecolor=NEIGHBOR, label='Other buildings'),
        Line2D([], [], color=INK, linestyle='--', label='68% of expected open-sky counts'),
        Line2D([], [], color=INK, marker='+', linestyle='none', label='Pointing axis'),
    ]
    fig.legend(handles=handles, frameon=False, ncol=4, fontsize=9.4, loc='lower left',
               bbox_to_anchor=(0.091, 0.141), columnspacing=1.5, handletextpad=0.6)
    fig.text(0.099, 0.107,
             'Geometry simulation at 42.360045° N, 71.089320° W using the City of Cambridge 3D buildings (tile G-4).',
             fontsize=9.2, color='#425b70')
    fig.text(0.099, 0.066,
             'Path fractions indicate geometric coverage. The rate deficit also depends on the mass along each path.',
             fontsize=9.2, color='#425b70')
    output = BASE.parents[1] / 'output/cw_next_step/Green_Building_Muon_Sightlines.png'
    fig.savefig(output, dpi=190, facecolor='white')
    plt.close(fig)

if __name__ == '__main__':
    main()
