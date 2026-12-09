"""Rebuild benchmark outputs and planning figures. Run 'python study.py' from the project root."""
from pathlib import Path
from copy import deepcopy
import json,csv,tempfile
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import binomtest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from cw.config import load,draw_configuration
from cw.engine import simulate,trace,sensitivity,difference
from cw.source import differential,intensity_above,MUON_GEV,T_MIN,T_MAX
from cw.materials import properties,bundled
from cw.analysis import summarize,feasibility,compare,ratio_interval,events
from cw.visual import grid,scene,compare_plot
from cw.__main__ import table
from examples.split_control import build

P=Path(__file__).resolve().parent;R=P/'results';R.mkdir(exist_ok=True)
OPEN=load(P/'configs/open_sky.json');SEED=813
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#294653','axes.titleweight':'bold','axes.titlesize':11,'savefig.facecolor':'white'})
TEAL='#176678';ORANGE='#b55935';GRAY='#668289'
def store(name,obj):(R/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def rows(name,data):table(R/name,data)
def flat(material,thickness_cm):
    c=deepcopy(OPEN)
    if thickness_cm>0:
        c['solids']=[dict(id='slab',kind='floor',center_m=[0,0,10],size_m=[300,300,thickness_cm/100],material=material,status='assumed')]
    return c
def flat_sim(material,t,n=32768,soft=1):
    c=flat(material,t);c['source']['soft_scale']=soft
    return simulate(c,'reference',n,SEED)
def savefig(fig,name):fig.savefig(R/name,dpi=175,bbox_inches='tight');plt.close(fig)

def reference_checks():
    out={}
    # PDG benchmark threshold is in MOMENTUM. Convert 1 GeV/c to kinetic E.
    cut=np.hypot(1.,MUON_GEV)-MUON_GEV
    out['vertical_above_1GeVc_m2_s_sr']=float(intensity_above(cut,1)*1e4)
    out['horizontal_all_cm2_min']=float(2*np.pi*60*quad(lambda c:c*intensity_above(T_MIN,c),0,1,epsabs=1e-7)[0])
    out['vertical_all_m2_s_sr']=float(intensity_above(T_MIN,1)*1e4)
    xs=[0,15,30,45,60]
    rows('angular.csv',[dict(theta_deg=a,integral_rel=float(intensity_above(T_MIN,np.cos(np.deg2rad(a)))/intensity_above(T_MIN,1)),cos2=np.cos(np.deg2rad(a))**2) for a in xs])
    bess=[]
    for g in csv.DictReader((P/'examples/bess_tsukuba.csv').open()):
        p=float(g['p_GeV']);e=np.hypot(p,MUON_GEV);meas=float(g['positive'])+float(g['negative'])
        # dJ/dp = (p/E) dJ/dT ; m² conversion; Tsukuba mean cos(theta)=0.990.
        pred=1e4*differential(e-MUON_GEV,.990)*p/e
        bess.append(dict(p_GeVc=p,measured=meas,predicted=pred,rel_difference=pred/meas-1))
    rows('bess_comparison.csv',bess)
    # Independent overlap integral in (cos theta,phi); ignore detector cuts here.
    c=(np.arange(640)+.5)/640;phi=(np.arange(420)+.5)*np.pi/840
    tan=np.sqrt(1-c*c)[:,None]/c[:,None]; rates=[]
    for d in [1,2,3,5,10,15]:
        cf=deepcopy(OPEN);cf['detector']['separation_cm']=d
        ans=simulate(cf,'reference',65536,SEED,True)
        overlap=np.maximum(5-d*tan*np.cos(phi),0)*np.maximum(5-d*tan*np.sin(phi),0)
        geom=2*np.pi*np.mean(overlap*c[:,None])
        r_analytic=2*np.pi*np.mean(overlap*c[:,None]*intensity_above(T_MIN,c)[:,None])
        rates.append(dict(separation_cm=d,analytic_G_cm2_sr=geom,mc_G=ans['geometric_factor_cm2_sr'],mc_G_se=ans['geometric_factor_mc_se'],
                          analytic_bare_rate_hz=r_analytic,pair_hz=ans['pair_muon_hz'],pair_se_hz=ans['pair_mc_se_hz'],single_hz=ans['single_muon_hz'],
                          median_zenith_deg=ans['open_angle_median_deg'],p90_zenith_deg=ans['open_angle_90_deg']))
    rows('acceptance.csv',rates)
    # SHADOW: ideal continuous square telescope, both outer planes 80 cm, d=195 cm.
    # Angular range reported by Jourde. Unknown station hardware below the tank is omitted.
    c=np.linspace(np.cos(np.deg2rad(22.3)),1,301)[:,None];phi=(np.arange(100)+.5)*np.pi/200
    tan=np.sqrt(1-c*c)/c;geom=c*np.maximum(80-195*tan*np.cos(phi),0)*np.maximum(80-195*tan*np.sin(phi),0)
    water=bundled('water_liquid')
    def signal(h):
        cut=water.energy(h/c)*1e-3
        return np.mean(geom*intensity_above(cut,c))
    levels=np.arange(320,501,10)
    sig=np.array([signal(h)/signal(496) for h in levels])
    slope,intercept=np.polyfit(levels,sig-1,1)
    rows('water_benchmark.csv',[dict(depth_cm=h,simulated_relative_to_496cm=s,published_fit_relative=1+.444-.0009*h) for h,s in zip(levels,sig)])
    out['water_slope_per_cm']=slope;out['water_published_slope_per_cm']=-.0009;out['water_published_reported_uncertainty']=.00002
    out['water_ratio_320_over_496']=signal(320)/signal(496)
    out['water_slope_relative_discrepancy']=slope/(-.0009)-1
    raw=np.genfromtxt(P/'examples/manual_fig7_3.csv',delimiter=',',names=True)
    indoor=float(raw['indoor_middle_band_hz'].sum());roof=float(raw['roof_middle_band_hz'].sum())
    out.update(roof_visible_hz=roof,indoor_visible_hz=indoor,visible_ratio=indoor/roof,manual_text_ratio=1/1.27)
    out['five_15cm_concrete_hypothesis']=flat_sim('concrete',75)['transmission']
    store('validation.json',out)
    rows('pdg_anchors.csv',[dict(material=m,T_MeV=t,stopping_MeV_cm2_g=float(np.exp(np.interp(np.log(t),b.lt,np.log(b.stop)))),range_g_cm2=float(b.range(t))) for m,(rho,b) in properties(OPEN).items() for t in [10,100,1000,4000]])
    return out


def scenarios():
    raw=summarize(P/'examples/FileC031.txt');store('pilot.json',raw)
    f=[feasibility(raw['coinc_wall_hz'],h) for h in [6,12,24,36,48]]
    rows('feasibility.csv',f)
    by_setup=[]
    for v in csv.DictReader((R/'acceptance.csv').open()):
        if v['separation_cm'] in ('2','3','5','10'):
            throughput=float(v['pair_hz'])*raw['live_fraction']
            for hours in [6,12,24,48]:
                by_setup.append(dict(separation_cm=float(v['separation_cm']),model_wall_muon_hz=throughput,
                                     **feasibility(throughput,hours)))
    rows('configuration_feasibility.csv',by_setup)
    buildings=[];unc=[]
    for name in ['open_sky','generic','hayden','baker','building4','layers_demo']:
        c=load(P/'configs'/f'{name}.json')
        for pos in c['positions']:
            v=simulate(c,pos,32768,SEED,True);buildings.append(dict(config=name,**v))
        if name in ['hayden','baker','building4']:
            rng=np.random.default_rng(444)
            for i in range(96):
                cc=draw_configuration(c,rng)
                upper=simulate(cc,'upper',3072,SEED);low=simulate(cc,'lower',3072,SEED)
                unc.append(dict(config=name,draw=i,upper=upper['transmission'],lower=low['transmission'],lower_over_upper=low['transmission']/upper['transmission']))
    rows('stations.csv',buildings);rows('geometry_draws.csv',unc)
    curve=[]
    for t in [0,2,5,10,15,20,30,45,60,75,90,120,150]:
        for soft in [.5,1.,1.5]:
            v=flat_sim('concrete',t,32768,soft)
            curve.append(dict(concrete_cm=t,soft_scale=soft,transmission=v['transmission'],mc_se=v['transmission_mc_se'],rate_hz=v['pair_muon_hz']))
    rows('concrete_curve.csv',curve)
    mats=[]
    for m in ['concrete','steel','brick','limestone','aluminum']:
        rho=properties(OPEN)[m][0]
        for trial,t in [('equal 15 cm',15.),('equal 34.5 g/cm2',34.5/rho)]:
            v=flat_sim(m,t)
            mats.append(dict(comparison=trial,material=m,density_g_cm3=rho,thickness_cm=t,vertical_mass_g_cm2=t*rho,transmission=v['transmission'],mc_se=v['transmission_mc_se']))
    rows('materials.csv',mats)
    tar=flat_sim('concrete',15,16384)['transmission']
    def transmission(t,mat='concrete'):return flat_sim(mat,t,16384)['transmission']
    eqsteel=brentq(lambda t:transmission(t,'steel')-tar,.01,15)
    def mix(steel_t):
        cf=flat('concrete',7.5)
        cf['solids'].append(dict(id='steel',center_m=[0,0,8],size_m=[300,300,steel_t/100],material='steel'))
        return simulate(cf,'reference',16384,SEED)['transmission']
    eqmix=brentq(lambda t:mix(t)-tar,.01,10)
    # Asimov counts, illustrative 36 clock hours per run, 1 reference and 1 target.
    N=round(raw['coinc_wall_hz']*36*3600);K=round(N*tar); interval=ratio_interval(K,36,N,36)
    lower=0 if interval[1]>=1 else brentq(lambda t:transmission(t)-interval[1],.0001,100)
    upper=brentq(lambda t:transmission(t)-interval[0],.0001,130)
    store('identifiability.json',dict(target_T=tar,steel_equivalent_cm=eqsteel,concrete_plus_steel_cm=[7.5,eqmix],
        count_ref=N,count_target=K,exact_ratio_95=interval,concrete_cm_95_if_model_exact=[lower,upper]))
    # True before/after example, paired Monte Carlo; edited config is distributable.
    cfg=load(P/'configs/baker.json');new=deepcopy(cfg)
    for b in new['solids']:
        if b['kind']=='floor':b['size_m'][2]=.20
    new['description']+=' Sensitivity revision: all residential floors changed from 15 to 20 cm (assumed).'
    (R/'baker_20cm_revision.json').write_text(json.dumps(new,indent=2)+'\n')
    store('paired_revision.json',difference(cfg,new,'lower',32768,SEED))
    # A two-location split is a stability diagnostic only; same response factor cancels.
    with tempfile.TemporaryDirectory() as t:
        m=build(P/'examples/FileC031.txt',Path(t),P/'configs/open_sky.json')
        control=compare(load(m),m.parent,32768);store('pilot_stability.json',control)
        compare_plot(control,R/'pilot_stability.png')
    dat=events(P/'examples/FileC031.txt');tick=dat['timestampms']/1000
    hourly=[]
    for ix in range(int(tick[-1]//3600)+1):
        sel=(tick>=ix*3600)&(tick<(ix+1)*3600)
        clock=min(3600,tick[-1]-ix*3600);live=clock-dat['deadtimeus'][sel].sum()*1e-6;k=dat['coincident'][sel].sum()
        hourly.append(dict(start_hour=ix,live_s=live,n=int(k),rate=k/live,se=np.sqrt(k)/live,pressure_hpa=np.mean(dat['pressurepa'][sel])/100,temperature_C=np.mean(dat['tempc'][sel])))
    rows('pilot_hourly.csv',hourly)
    arr=trace(load(P/'configs/baker.json'),'lower',1024,SEED,events=True)
    np.savetxt(R/'sample_rays.csv',np.column_stack(list(arr.values())),delimiter=',',header=','.join(arr),comments='')
    # Selectivity vs precision: hypothetical Hayden opening positions on the same floor.
    scan=[]
    for d in [2,3,5,10]:
        c=load(P/'configs/hayden.json');c['detector']['separation_cm']=d
        slabv=simulate(c,'under_slab',32768,SEED);hole=simulate(c,'under_opening',32768,SEED)
        scan.append(dict(separation_cm=d,slab_hz=slabv['pair_muon_hz'],opening_hz=hole['pair_muon_hz'],
                    difference_fraction=1-slabv['pair_muon_hz']/hole['pair_muon_hz'],
                    two_24h_ratio_count_se=np.sqrt((1/slabv['pair_muon_hz']+1/hole['pair_muon_hz'])/86400)))
    rows('opening_design.csv',scan)
    systematic=[]
    for name in ['hayden','building4','baker']:
        c=load(P/'configs'/f'{name}.json')
        for s in [.5,1,1.5]:
            c['source']['soft_scale']=s
            low=simulate(c,'lower',16384,SEED);up=simulate(c,'upper',16384,SEED)
            systematic.append(dict(config=name,soft_scale=s,lower_over_upper=low['transmission']/up['transmission']))
    rows('source_sensitivity.csv',systematic)
    rows('pulse_cut_diagnostic.csv',[dict(min_mV=v,kept=int(np.sum((dat['sipmmv']>=v)&(dat['coincident']==1))),
           rate_hz=float(np.sum((dat['sipmmv']>=v)&(dat['coincident']==1))/raw['live_s'])) for v in [0,10,15,20,30,40]])
    return curve,mats,buildings,unc


def figures(curve,mats,buildings,unc):
    fig,(a,b)=plt.subplots(1,2,figsize=(9,3.35),layout='constrained')
    groups=[[v for v in curve if v['soft_scale']==s] for s in [.5,1,1.5]];x=[v['concrete_cm'] for v in groups[1]]
    a.fill_between(x,[100*v['transmission'] for v in groups[0]],[100*v['transmission'] for v in groups[2]],color='#bee0de',label='Sub-0.5 GeV stress cases')
    a.plot(x,[100*v['transmission'] for v in groups[1]],'o-',ms=3,color=TEAL,label='Nominal source')
    a.set(xlabel='Concrete thickness (cm)',ylabel='Muon transmission (%)',title='Uniform concrete slab');a.grid(alpha=.18);a.legend(fontsize=7)
    labels=['concrete','steel','brick','limestone','aluminum']
    for i,(label,trial) in enumerate([('Same thickness · 15 cm','equal 15 cm'),('Same mass · 34.5 g/cm²','equal 34.5 g/cm2')]):
        v=[100*(1-x['transmission']) for x in mats if x['comparison']==trial]
        b.barh(np.arange(5)+.34*(i-.5),v,.33,label=label,color=[TEAL,ORANGE][i])
    b.set_yticks(np.arange(5),labels);b.invert_yaxis();b.set(xlabel='Muon attenuation (%)',title='Material comparison');b.legend(fontsize=7,loc='lower right');savefig(fig,'absorber_materials.png')
    fig,(a,b)=plt.subplots(1,2,figsize=(9,3.35),layout='constrained')
    names=['hayden','building4','baker'];display=['Hayden wing','Building 4 bay','Baker wing']
    for i,name in enumerate(names):
        vals=[x['lower_over_upper'] for x in unc if x['config']==name];lo,mid,hi=np.quantile(vals,[.05,.5,.95]);m={x['position']:x['transmission'] for x in buildings if x['config']==name}
        a.plot([100*lo,100*hi],[i,i],color=GRAY,lw=6,solid_capstyle='round');a.scatter(100*m['lower']/m['upper'],i,color=ORANGE,s=45,zorder=3)
    a.set_yticks(range(3),display);a.set_ylim(-.6,2.6);a.set(xlabel='Lower / upper rate (%)',title='Provisional geometry');a.grid(axis='x',alpha=.2)
    a.text(.01,.97,'Line = 5–95% of input draws; dot = nominal',transform=a.transAxes,fontsize=7,va='top')
    f=list(csv.DictReader((R/'feasibility.csv').open()))
    for col,label,colr in [('atten_3sigma','3σ',TEAL),('atten_5sigma','5σ',ORANGE)]:
        b.plot([float(r['hours']) for r in f],[100*float(r[col]) for r in f],'o-',label=label,color=colr)
    b.set(xlabel='Wall hours per position',ylabel='Detectable difference (%)',title='Two independent measurements');b.legend();b.grid(alpha=.2);savefig(fig,'planning.png')
    cfg=load(P/'configs/hayden.json');res=grid(cfg,'under_opening',np.linspace(-6,8,15),np.linspace(-5,5,11),4096,SEED);rows('hayden_map.csv',res)
    sc=scene(cfg,'under_opening')
    fig=plt.figure(figsize=(9,3.65),layout='constrained');a=fig.add_subplot(121,projection='3d');b=fig.add_subplot(122)
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    for box in sc['boxes']:
        c=np.array(box['corners']);faces=[c[list(k)] for k in [(0,1,2,3),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]]
        a.add_collection3d(Poly3DCollection(faces,facecolors=('#b5d4d5' if box['material']!='void' else '#a485bc'),edgecolors=GRAY,alpha=.13,lw=.35))
    for line in sc['rays']:a.plot(*np.array(line).T,color=ORANGE,lw=1)
    a.scatter(*sc['positions']['under_opening'],c='#a32e29',s=25);a.set(xlim=(-16,16),ylim=(-11,11),zlim=(0,12),xlabel='x (m)',ylabel='y (m)',zlabel='z (m)',title='Illustrative Hayden section')
    a.set_box_aspect((30,20,12))
    img=np.array([x['transmission'] for x in res]).reshape(11,15);o=b.imshow(100*img,origin='lower',extent=(-6.5,8.5,-5.5,5.5),cmap='viridis',aspect='equal',interpolation='nearest')
    fig.colorbar(o,ax=b,label='Predicted transmission (%)',shrink=.8);b.set(xlabel='Local x (m)',ylabel='Local y (m)',title='Assumed opening · detector z = 4 m')
    savefig(fig,'hayden_geometry_map.png')
    fig,(a,b)=plt.subplots(1,2,figsize=(9,3.4),layout='constrained')
    x=np.genfromtxt(R/'bess_comparison.csv',delimiter=',',names=True);a.loglog(x['p_GeVc'],x['measured'],'o',label='BESS Tsukuba',color=ORANGE);a.loglog(x['p_GeVc'],x['predicted'],'-',label='Guan at mean cos θ',color=TEAL);a.set(xlabel='Momentum (GeV/c)',ylabel='Flux [m⁻² s⁻¹ sr⁻¹ (GeV/c)⁻¹]',title='Near-vertical muon spectrum');a.legend(fontsize=8)
    v=np.genfromtxt(R/'water_benchmark.csv',delimiter=',',names=True)
    b.plot(v['depth_cm']/100,v['simulated_relative_to_496cm'],label='Water-only calculation',color=TEAL);b.plot(v['depth_cm']/100,v['published_fit_relative'],'--',label='SHADOW measured fit',color=ORANGE)
    b.set(xlabel='Vertical water depth (m)',ylabel='Flux relative to 4.96 m reference',title='Shallow absorber benchmark');b.legend(fontsize=8);b.grid(alpha=.2);savefig(fig,'external_benchmarks.png')


if __name__=='__main__':
    reference_checks()
    figures(*scenarios())
