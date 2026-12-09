import unittest,json,tempfile
from pathlib import Path
from cw.analysis import compare,summarize
from cw.config import load

class ComparisonTests(unittest.TestCase):
    def test_matched_reference_and_pressure(self):
        root=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as t:
            d=Path(t);c=load(root/'configs/open_sky.json');(d/'c.json').write_text(json.dumps(c))
            hdr='# Event TimeStamp[ms] Coincident DeadTime[us]\n'
            for fn in ['r','s']:
                (d/fn).write_text(hdr+'1\t1000\t1\t200000\n2\t2000\t1\t100000\n')
            runs=[dict(station=k,file=k,config='c.json',position='reference') for k in ['r','s']]
            m=dict(reference='r',runs=runs);v=compare(m,d,512)
            self.assertEqual(v['stations'][1]['predicted_ratio'],1)
            self.assertEqual(v['stations'][1]['ratio_mc_se'],0)
            self.assertEqual(v['stations'][1]['exact_conditional_p'],1)
            m['pressure_correction']=dict(reference_hpa=1000,beta_per_hpa=-.001)
            for i,r in enumerate(runs):r['mean_common_elevation_hpa']=1000+i*10
            v=compare(m,d,512);self.assertAlmostEqual(v['stations'][1]['effective_s'],1.7*.99)
            self.assertAlmostEqual(v['stations'][1]['measured_ratio'],1/.99)
    def test_zero_and_pulse_cut(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'test.txt'
            p.write_text('# Event TimeStamp[ms] Coincident DeadTime[us] SiPM[mV]\n1\t1000\t1\t100000\t10\n2\t2000\t0\t100000\t50\n')
            v=summarize(p,20);self.assertEqual(v['all_flags'],1);self.assertEqual(v['coincidences'],0)
            self.assertAlmostEqual(v['live_s'],1.8);self.assertGreater(v['coinc_live_ci95'][1],0)
