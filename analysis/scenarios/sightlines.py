from pathlib import Path
import csv
import json
import subprocess
import zipfile

import numpy as np

from cw.detector import rays, telescope_rotation
from cw.engine import trace
from cw.geometry import intersection

BASE = Path(__file__).resolve().parent
SURVEY_FOOT_M = 1200 / 3937
REFERENCE = np.array([731100.0, 2902900.0, 0.0])
TOWER_ID = 'CAM_FY5H1-TFL24-133MM'
GEO_POINTS = [
    (42.360045, -71.08932),
    (42.359980, -71.08926),
    (42.360083, -71.089025),
    (42.360141, -71.089058),
    (42.360513, -71.089575),
    (42.360713, -71.089480),
    (42.360256, -71.089689),
    (42.36001, -71.08950),
    (42.360072, -71.08945),
]

def position_ft(lat, lon):
    xyz = subprocess.check_output(
        ['gdaltransform', '-s_srs', 'EPSG:4326', '-t_srs', 'EPSG:2249'],
        input=f'{lon} {lat}\n', text=True,
    )
    return np.array([float(token) for token in xyz.split()]) - REFERENCE

def read_meshes():
    meshes = {}
    with zipfile.ZipFile(BASE / 'cambridge_g4_obj.zip') as archive:
        catalog = list(csv.DictReader(
            archive.read('catalog/catalog.csv').decode('utf-8-sig').splitlines()
        ))
        near = {row['Model_ID']: row['Name'].strip() for row in catalog
                if row['Center_Lat'] and row['Center_Long']
                and abs(float(row['Center_Lat']) - 42.3603) < 0.004
                and abs(float(row['Center_Long']) + 71.0893) < 0.006}
        for name in archive.namelist():
            if not name.endswith('.obj'):
                continue
            ident = Path(name).stem.removesuffix('_OBJ')
            if ident not in near:
                continue
            vertices, faces = [], []
            for line in archive.read(name).decode('utf-8-sig').splitlines():
                if line.startswith('v '):
                    vertices.append([float(x) for x in line.split()[1:4]])
                elif line.startswith('f '):
                    ids = [int(part.split('/')[0]) for part in line.split()[1:]]
                    ids = [i - 1 if i > 0 else len(vertices) + i for i in ids]
                    faces.extend([ids[0], ids[j], ids[j+1]] for j in range(1, len(ids)-1))
            if vertices and faces:
                coords = np.asarray(vertices) * SURVEY_FOOT_M
                meshes[ident] = (near[ident], coords, coords[np.asarray(faces)])
    return meshes

def mesh_hit(origin, direction, triangles):
    """Closest positive ray-triangle intersection distance for each candidate ray."""
    nearest = np.full(direction.shape[0], np.inf)
    for triangle in triangles:
        v0, v1, v2 = triangle
        edge1, edge2 = v1-v0, v2-v0
        p = np.cross(direction, edge2)
        det = np.sum(p*edge1, axis=1)
        ok = np.abs(det) > 1e-9
        inv = np.divide(1, det, where=ok, out=np.zeros_like(det))
        point = origin-v0
        u = np.sum(p*point, axis=1)*inv
        q = np.cross(point, edge1)
        v = np.sum(direction*q, axis=1)*inv
        t = np.sum(q*edge2, axis=1)*inv
        mask = ok & (u >= 0) & (v >= 0) & (u+v <= 1) & (t >= 0)
        nearest[mask] = np.minimum(nearest[mask], t[mask])
    return nearest

def visibility(origin, direction, weights, meshes):
    hit_tower = np.zeros(len(direction), dtype=bool)
    hit_other = np.zeros(len(direction), dtype=bool)
    for ident, (_, vertices, triangles) in meshes.items():
        minimum, maximum = vertices.min(axis=0), vertices.max(axis=0)
        dist, leave = intersection(origin, direction, (maximum+minimum)/2,
                                   maximum-minimum)
        candidate = np.flatnonzero(leave > dist)
        if len(candidate):
            actual = np.isfinite(mesh_hit(origin[candidate], direction[candidate], triangles))
            if ident == TOWER_ID:
                hit_tower[candidate[actual]] = True
            else:
                hit_other[candidate[actual]] = True
    return [float(np.average(flag, weights=weights)) for flag in
            (hit_tower, hit_other, hit_tower | hit_other)]

def bounds_distance(point, vertices):
    return np.linalg.norm(
        np.maximum(np.maximum(vertices.min(axis=0)-point, point-vertices.max(axis=0)), 0)
    )

def main():
    mesh_dict = read_meshes()
    tower_xy = position_ft(42.3603332173869, -71.0893312638333)[:2] * SURVEY_FOOT_M
    model_dir = BASE.parent / 'cw_roof_fit'
    config = json.loads((model_dir / 'configs' / 'open_sky.json').read_text())
    det = config['detector']
    det.update(orientation='tilted', separation_cm=5, tilt_deg=45, azimuth_deg=0)
    n, seed = 32768, 9173
    weights, *_ = trace(config, 'reference', n, seed)
    origin_0, direction_0, _, _ = rays(det, np.zeros(3), n, np.random.default_rng(seed),
                                        pose=telescope_rotation(det))
    for lat, lon in GEO_POINTS:
        station_ft = position_ft(lat, lon)
        station_ft[2] = 17.5
        station = station_ft * SURVEY_FOOT_M
        tower_relative = tower_xy - station[:2]
        theta = np.arctan2(tower_relative[1], tower_relative[0])
        local_meshes = {i: entry for i, entry in mesh_dict.items()
                        if bounds_distance(station, entry[1]) <= 250}
        clear_distances = sorted((bounds_distance(station, verts), name) for name, verts, _ in
                                 local_meshes.values())
        def at_angle(angle):
            c, s = np.cos(angle), np.sin(angle)
            rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            return visibility(station + origin_0 @ rotation.T, direction_0 @ rotation.T,
                              weights, local_meshes)
        print(lat, lon, 'distance', round(np.linalg.norm(tower_relative), 1),
              'target grid azimuth', round((90-np.degrees(theta)) % 360, 1),
              'nearest', [(round(d,1), s) for d,s in clear_distances[:3]],
              'target/other/any', np.round(at_angle(theta), 3),
              'opp', np.round(at_angle(theta+np.pi), 3), flush=True)

if __name__ == '__main__':
    main()
