import numpy as np
from .config import validate, draw_configuration
from .materials import properties
from .detector import rays, telescope_rotation
from .geometry import segments, require_clear_station, rotation
from .transport import traverse
from .source import intensity_above, differential, T_MIN, T_MAX


def trace(cfg, position, n, seed, pair=True, events=False):
    if not isinstance(n, (int, np.integer)) or n < 2:
        raise ValueError("Use at least two rays")
    mats = properties(cfg)
    validate(cfg, mats)
    loc = cfg['positions'][position]
    det = {**cfg['detector'], **loc.get('detector', {})}
    pose = telescope_rotation(det)
    require_clear_station(loc['xyz_m'], det, cfg['solids'], pose)
    rng = np.random.default_rng(seed)
    origin, direction, geom, chords = rays(det, loc['xyz_m'], n, rng, pair, pose)
    c = direction[:, 2]
    sections = segments(origin, direction, cfg['solids'])
    rho, plastic = mats['scintillator']
    # A mean MIP chord response acts as a deterministic hardware threshold surrogate.
    deposits = np.array(chords)*rho*float(np.interp(np.log(300), plastic.lt, plastic.stop))
    gate = (deposits >= det['threshold_mev']).all(axis=0)
    efficiency = np.prod(det['efficiency'][:2 if pair else 1])
    base = geom*gate*efficiency
    open_cut = plastic.energy(np.sum(chords, axis=0)*rho)
    gap_sections = []
    inside_cut = open_cut
    gap_depth = np.zeros(n)
    incidence = direction @ pose[:, 2] if pair else None
    if pair and cfg['solids']:
        # A separate absorber can be placed in the inter-plane gap.
        distance = det['separation_cm']/(100*np.abs(incidence))
        downstream = origin - distance[:, None]*direction
        high_z = float(origin[:, 2].max())
        low_z = float(downstream[:, 2].min())
        gap_boxes = []
        for box in cfg['solids']:
            half_z = np.dot(np.abs(rotation(box)[2]), np.asarray(box['size_m'])/2)
            if box['center_m'][2]-half_z < high_z and box['center_m'][2]+half_z > low_z:
                gap_boxes.append(box)
        if gap_boxes:
            gap_sections = segments(downstream, direction, gap_boxes, distance)
            after_lower = plastic.energy(chords[1]*rho)
            after_upper, gap_depth = traverse(after_lower, gap_sections, mats, backward=True)
            inside_cut = plastic.before(after_upper, chords[0]*rho)
    cut, depth = traverse(inside_cut, sections, mats, backward=True)
    depth += gap_depth
    soft = cfg.get('source', {}).get('soft_scale', 1)
    sky = base*intensity_above(open_cut/1000, c, soft)
    shield = base*intensity_above(cut/1000, c, soft)
    if events:
        # A log-uniform energy proposal makes per-event rates independently checkable.
        t = np.exp(rng.uniform(np.log(T_MIN), np.log(T_MAX), n))
        weight = geom*differential(t, c, soft)*t*np.log(T_MAX/T_MIN)
        kinetic, _ = traverse(1000*t, sections, mats)
        ein = kinetic.copy()
        edep = []
        for i, chord in enumerate(chords):
            if i == 1 and gap_sections:
                kinetic, _ = traverse(kinetic, gap_sections, mats)
            eout = plastic.after(kinetic, chord*rho)
            edep.append(kinetic-eout)
            kinetic = eout
        hit = (kinetic > 0) & gate & (rng.random(n) < efficiency)
        out = dict(x_m=origin[:,0], y_m=origin[:,1], z_m=origin[:,2],
                   cos_zenith=c, back_azimuth_rad=np.arctan2(direction[:,1],direction[:,0]),
                   ground_T_GeV=t, detector_entry_T_MeV=ein,
                   mass_g_cm2=depth, upper_loss_MeV=edep[0],
                   detected=hit.astype(int), proposal_weight_hz=weight,
                   detected_weight_hz=weight*hit)
        if pair:
            reverse = incidence < 0
            out['upper_loss_MeV'] = np.where(reverse, edep[1], edep[0])
            out['lower_loss_MeV'] = np.where(reverse, edep[0], edep[1])
        return out
    return sky, shield, depth, c, geom


def standard_error(x):
    return float(np.std(x, ddof=1)/np.sqrt(len(x)))


def weighted_quantile(values, weights, q):
    order = np.argsort(values)
    return float(np.interp(q*np.sum(weights), np.cumsum(weights[order]), values[order]))


def simulate(cfg, position, n=32768, seed=813, include_single=False):
    sky, target, depth, c, geom = trace(cfg, position, n, seed)
    r0 = float(np.mean(sky))
    if r0 <= 0:
        raise ValueError("Open reference has zero response; check threshold and efficiency.")
    r = float(np.mean(target))
    tr = r/r0
    hours = cfg['positions'][position]['hours']
    theta = np.degrees(np.arccos(c))
    out = dict(position=position, rays=n, seed=seed, open_muon_hz=r0,
               open_mc_se_hz=standard_error(sky), pair_muon_hz=r, pair_mc_se_hz=standard_error(target),
               transmission=tr, transmission_mc_se=standard_error(target-tr*sky)/r0,
               open_weighted_mass_g_cm2=float(np.average(depth, weights=sky)),
               transmitted_weighted_mass_g_cm2=float(np.average(depth, weights=target)) if r else None,
               geometric_factor_cm2_sr=float(np.mean(geom)), geometric_factor_mc_se=standard_error(geom),
               open_angle_median_deg=weighted_quantile(theta, sky, .5),
               open_angle_90_deg=weighted_quantile(theta, sky, .9), live_hours=hours,
               expected_muon_counts=r*hours*3600, poisson_count_sd=np.sqrt(r*hours*3600))
    if include_single:
        s0, s, *_ = trace(cfg, position, n, seed+1, pair=False)
        out.update(single_muon_hz=float(s.mean()), single_open_muon_hz=float(s0.mean()),
                   single_mc_se_hz=standard_error(s), single_expected_muon_counts=float(s.mean())*hours*3600)
    return out


def sensitivity(cfg, position, draws=64, n=4096, seed=813):
    if draws < 2:
        raise ValueError("Use two or more uncertainty draws")
    rng = np.random.default_rng(seed+137)
    rows = []
    for i in range(draws):
        sample = draw_configuration(cfg, rng)
        result = simulate(sample, position, n, seed)
        rows.append([i, result['pair_muon_hz'], result['transmission']])
    values = np.array(rows)
    return dict(draws=draws, rays_per_draw=n, seed=seed,
                probabilities=[.05,.5,.95], transmission_quantiles=np.quantile(values[:,2],[.05,.5,.95]).tolist(),
                rate_quantiles_hz=np.quantile(values[:,1],[.05,.5,.95]).tolist(), samples=values.tolist())


def difference(old, new, position, n=32768, seed=813):
    os, ot, *_ = trace(old, position, n, seed)
    ns, nt, *_ = trace(new, position, n, seed)
    a, b = ot.mean()/os.mean(), nt.mean()/ns.mean()
    residual = (nt-b*ns)/ns.mean() - (ot-a*os)/os.mean()
    return dict(old_transmission=float(a), new_transmission=float(b), change=float(b-a),
                paired_mc_se=standard_error(residual), change_hz=float((nt-ot).mean()),
                change_mc_se_hz=standard_error(nt-ot))
