import unittest
import tempfile
from copy import deepcopy
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from cw.config import load, draw_configuration
from cw.geometry import intersection,segments,rotation,OccupiedStation
from cw.visual import grid
from cw.materials import bundled,properties
from cw.detector import accidental_hz
from cw.transport import traverse
from cw.source import differential,intensity_above,T_MIN,T_MAX
from cw.engine import simulate,trace,difference
from cw.analysis import summarize,feasibility,ratio_interval

ROOT=Path(__file__).resolve().parents[1]
def config():
    return load(ROOT/'configs/open_sky.json')
def box(z,t,mat='concrete',x=0):
    return dict(id=f'{mat}_{z}',material=mat,center_m=[x,0,z],size_m=[200,200,t],rotation_deg=[0,0,0])
def slab(t):
    a=config();a['solids']=[box(3,t)];return a
def run(c,n=8192,seed=813):
    return simulate(c,'reference',n,seed)
def coincident_geometry(w,h,d,index):
    # Independent directional quadrature; no endpoint sampling or source energy integration.
    u=(np.arange(650)+.5)/650
    phi=(np.arange(400)+.5)*np.pi/800
    tangent=np.sqrt(1-u*u)[:,None]/u[:,None]
    overlap=np.maximum(w-d*tangent*np.cos(phi),0)*np.maximum(h-d*tangent*np.sin(phi),0)
    return 2*np.pi*np.mean(overlap*u[:,None]**(1+index))


class GeometryTests(unittest.TestCase):
    def test_known_and_parallel(self):
        o=np.array([[0,0,0],[3,0,0],[0,0,0]])
        d=np.array([[0,0,1],[0,0,1],[.6,0,.8]])
        a,b=intersection(o,d,[0,0,4],[4,4,2])
        np.testing.assert_allclose([b[0]-a[0],b[1]-a[1]],[2,0])
        self.assertEqual(b[2],0)
        a,b=intersection(o[2:],d[2:],[0,0,4],[100,100,2]);self.assertAlmostEqual((b-a)[0],2.5)
    def test_rotation(self):
        b=box(3,1);b['rotation_deg']=[0,45,0]
        s=segments(np.zeros((1,3)),np.array([[0,0,1]]),[b])
        self.assertAlmostEqual(s[0].length_m[0],np.sqrt(2))
    def test_overlap_air_void_layers(self):
        o=np.zeros((1,3));d=np.array([[0,0,1]])
        b=[box(4,4),box(4,2,'steel'),box(4,1,'void'),box(9,.4,'air')]
        sums={}
        for v in segments(o,d,b):
            sums[v.material]=sums.get(v.material,0)+v.length_m.sum()
        for m,expected in [('concrete',2),('steel',1),('air',.4)]:self.assertAlmostEqual(sums[m],expected)
    def test_detector_moves(self):
        a=slab(.15);a['solids'][0]['size_m'][:2]=[2,2]
        b=deepcopy(a);b['positions']['reference']['xyz_m'][0]=30
        self.assertGreater(run(b)['transmission'],run(a)['transmission'])
    def test_occupied_and_grid_mask(self):
        a=slab(.30);a['positions']['reference']['xyz_m'][2]=3
        with self.assertRaises(OccupiedStation):run(a)
        self.assertIsNone(grid(a,'reference',[0],[0],256)[0]['transmission'])


class PhysicsTests(unittest.TestCase):
    def test_pdg_numeric_anchors(self):
        # Independently transcribed PDG 2022 muE_shielding_concrete / muonloss_026.
        for mat,stop,rng in [('shielding_concrete',6.664,.8343),('iron_Fe',5.494,1.025)]:
            tab=bundled(mat);self.assertAlmostEqual(tab.range(10),rng);self.assertAlmostEqual(tab.stop[0],stop)
    def test_range_interpolation_and_stopping(self):
        tab=bundled('iron_Fe');e=np.array([2.,19.,123.,2500.])
        np.testing.assert_allclose(tab.energy(tab.range(e)),e,rtol=1e-10)
        np.testing.assert_allclose(tab.after(e,tab.range(e)+1),0)
        self.assertTrue(np.all(tab.after(e,.01)<e))
    def test_ordered_forward_inverse(self):
        m=properties(config());b=[box(3,.15),box(5,.05,'steel')]
        s=segments(np.zeros((1,3)),np.array([[0,0,1]]),b)
        before,depth=traverse(np.array([40.]),s,m,True);after,_=traverse(before,s,m)
        self.assertAlmostEqual(after[0],40);self.assertAlmostEqual(depth[0],34.5+5*7.874)
    def test_flux_integral(self):
        for c,t in [(1.,.05),(.73,1.),(.25,10.)]:
            integral=quad(lambda z:differential(np.exp(z),c)*np.exp(z),np.log(t),np.log(T_MAX))[0]
            self.assertAlmostEqual(float(intensity_above(t,c))/integral,1,places=3)
    def test_open_and_thin(self):
        r=run(config());self.assertEqual(r['transmission'],1);self.assertEqual(r['transmission_mc_se'],0)
        self.assertGreater(run(slab(1e-6))['transmission'],.99998)
    def test_monotonic(self):
        r=[run(slab(x))['transmission'] for x in [.01,.15,.6,1.2]]
        self.assertTrue(np.all(np.diff(r)<0))
    def test_mass_thickness_degeneracy(self):
        a=slab(.15);b=slab(.30);b['materials']={'concrete':{'density_g_cm3':1.15}}
        self.assertAlmostEqual(run(a)['transmission'],run(b)['transmission'],places=10)
    def test_equal_configs(self):
        a=slab(.15);r=difference(a,a,'reference',2048);self.assertEqual(r['paired_mc_se'],0)
    def test_source_soft_recovery(self):
        self.assertEqual(differential(1.,1.,.5),differential(1.,1.,1.5))


class DetectorTests(unittest.TestCase):
    def test_acceptance_independent(self):
        for d in [2,5,10]:
            a=config();a['detector']['separation_cm']=d
            _,_,_,c,g=trace(a,'reference',32768,423)
            for index in [0,2]:
                mc=g*c**index
                self.assertLess(abs(mc.mean()-coincident_geometry(5,5,d,index)),4.5*mc.std()/np.sqrt(len(mc)))
    def test_rate_reduction_efficiency(self):
        a=config();b=deepcopy(a);b['detector']['efficiency']=[.9,.8]
        self.assertAlmostEqual(run(b)['pair_muon_hz']/run(a)['pair_muon_hz'],.72)
    def test_events_vs_conditional(self):
        a=slab(.25);n=65536;r=run(a,n);ev=trace(a,'reference',n,813,events=True)
        v=ev['detected_weight_hz'];self.assertLess(abs(v.mean()-r['pair_muon_hz']),4*v.std()/np.sqrt(n))
        self.assertTrue(np.all(ev['upper_loss_MeV']<=ev['detector_entry_T_MeV']+1e-7))
    def test_reproducibility_and_convergence(self):
        a=slab(.15);self.assertEqual(run(a,1024,7),run(a,1024,7))
        small=run(a,2048)['pair_mc_se_hz'];large=run(a,32768)['pair_mc_se_hz']
        self.assertTrue(3.5<small/large<4.5)
    def test_interplane_absorber(self):
        c=config();c['detector']['separation_cm']=10
        a=run(c);c['solids']=[box(.95,.04,'steel')];b=run(c)
        self.assertLess(b['transmission'],.99);self.assertEqual(a['transmission'],1)
        self.assertGreater(b['open_weighted_mass_g_cm2'],4*7.874)
    def test_accidentals(self):
        self.assertAlmostEqual(accidental_hz(3,3)*86400,4.6656)
    def test_uncertainty_linkage(self):
        a=load(ROOT/'configs/baker.json');b=draw_configuration(a,np.random.default_rng(1))
        self.assertEqual(b['solids'][0]['size_m'][2],b['solids'][2]['size_m'][2])
        self.assertNotEqual(a['solids'][0]['size_m'][2],b['solids'][0]['size_m'][2])


class CountingTests(unittest.TestCase):
    def test_native_file(self):
        v=summarize(ROOT/'examples/FileC031.txt')
        self.assertEqual(v['counted_events'],93156);self.assertEqual(v['coincidences'],3812)
        self.assertAlmostEqual(v['dead_s'],1463.583598);self.assertAlmostEqual(v['live_s'],24495.865402)
    def test_partial_and_gap(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'a.txt'
            p.write_text('# Event TimeStamp[ms] Coincident DeadTime[us]\n20\t1000\t1\t100000\n21\t2000\t1\t100000\n')
            r=summarize(p);self.assertEqual(r['coincidences'],1);self.assertAlmostEqual(r['live_s'],.9)
            p.write_text(p.read_text().replace('21\t','23\t'))
            with self.assertRaises(ValueError):summarize(p)
    def test_small_counts(self):
        a,b=ratio_interval(0,2.,3,1.);self.assertEqual(a,0);self.assertGreater(b,0)
        self.assertIsNone(ratio_interval(3,1.,0,2.)[1])
    def test_feasibility(self):
        a=feasibility(.15,24);self.assertLess(a['atten_3sigma'],a['atten_5sigma'])
        self.assertAlmostEqual(a['expected'],12960)
