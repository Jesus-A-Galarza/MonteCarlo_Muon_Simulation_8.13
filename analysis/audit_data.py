"""Reconstruct notebook figures and independently audit archived reductions.

Replays the retrospective audit from 2026-12-04 using the packaged data.
The chord-response prediction and scenario-only model inputs are archived values.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

ROOT = Path(__file__).resolve().parents[1]
ARCHIVED_FIELD = ROOT / 'analysis' / 'field'
sys.path.insert(0, str(ARCHIVED_FIELD))
from analyze_field import RUNS, read_run, weather_data

COLOURS = {'B09':'#195f89','H11':'#b14931','B12':'#88509d','J13':'#36815c','B17':'#153e63','Baker':'#195f89'}
V_EDGES = np.array([0,10,15,20,25,30,35,40,50,60,80,100,np.inf])
V_LABELS = ['<10','10-15','15-20','20-25','25-30','30-35','35-40','40-50','50-60','60-80','80-100','>=100']
T_EDGES = [-np.inf,24,26,28,30,32,np.inf]


def native(value):
    if isinstance(value, dict): return {k:native(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)): return [native(x) for x in value]
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, (np.integer,np.floating)): return value.item()
    if isinstance(value, pd.Timestamp): return value.isoformat()
    return value


def save(fig, output, name):
    fig.savefig(output/'figures'/f'{name}.pdf', bbox_inches='tight')
    fig.savefig(output/'figures'/f'{name}.png', dpi=155, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--field', type=Path, required=True, help='Completed field replay with logs and exposures')
    parser.add_argument('--out', type=Path, required=True, help='New output directory for the audit tables and plots')
    args = parser.parse_args()
    field = args.field.resolve()
    output = args.out.resolve()
    if output.exists():
        parser.error('Choose a new audit output directory. Existing results are kept.')
    for name in ('figures', 'data'):
        (output/name).mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size':9, 'axes.spines.top':False,'axes.spines.right':False,
                         'axes.grid':True,'grid.alpha':.18,'savefig.facecolor':'white',
                         'font.family':'DejaVu Sans'})
    weather = weather_data(field/'weather/KBOS_raw.csv')
    old = pd.read_csv(ARCHIVED_FIELD/'baseline/five_minute_exposures.csv')
    env5 = pd.read_csv(field/'results/five_minute_environment.csv')
    saved = json.loads((ROOT/'data/notebook_audit.json').read_text())
    original_records = {row['run']: row for row in saved['manifest']}
    env = json.loads((field/'results/environment_results.json').read_text())
    archived_runs = pd.read_csv(ARCHIVED_FIELD/'baseline/run_summary.csv').set_index('run')
    run_info, hists, board, manifest = {}, {}, {}, []
    for spec in RUNS:
        code, filename, start, place, angle = spec
        table, info = read_run(field/'logs', spec, weather)
        prior = old[old.run==code].reset_index(drop=True)
        assert len(table)==len(prior)
        for col in ('live_s','trigger_count','coinc_ge_0_mv','pressure_kbos_hpa'):
            assert np.allclose(table[col],prior[col],rtol=1e-10,atol=1e-8), (code,col)
        raw_path = field/'logs'/filename
        frame = pd.read_csv(raw_path, sep='\t', comment='#', header=None,
                            usecols=[0,3,4,5,6,7,8,9,10,11])
        frame.columns = ['event','elapsed_ms','adc_high','adc_low','pulse_mv','board_c',
                         'board_pa','dead_us','coinc','device']
        hit = frame[frame.coinc==1].copy()
        counts = np.histogram(hit.pulse_mv,V_EDGES)[0]
        by_t = np.histogram2d(hit.board_c,hit.pulse_mv,bins=(T_EDGES,V_EDGES))[0].astype(int)
        assert counts.tolist()==saved['pulse_counts'][code]
        assert by_t.tolist()==saved['board'][code]
        assert len(hit)==int(archived_runs.loc[code,'coincidences'])
        hists[code], board[code] = counts, by_t
        info.update(n=len(hit),all_triggers=len(frame),live_s=float(table.live_s.sum()),
                    raw_hz=len(hit)/table.live_s.sum(),raw_se_hz=np.sqrt(len(hit))/table.live_s.sum(),
                    first_board_c=float(frame.board_c.iloc[0]),last_board_c=float(frame.board_c.iloc[-1]),
                    first_ms=int(frame.elapsed_ms.iloc[0]),last_ms=int(frame.elapsed_ms.iloc[-1]),
                    first_pulse_mv=float(frame.pulse_mv.iloc[0]),
                    first_dead_us=int(frame.dead_us.iloc[0]),
                    min_coinc_mv=float(hit.pulse_mv.min()),max_coinc_mv=float(hit.pulse_mv.max()),
                    adc_high_1023_coinc=int((hit.adc_high==1023).sum()),
                    adc_low_1023_coinc=int((hit.adc_low==1023).sum()))
        run_info[code] = info
        frame.head(8).to_csv(output/'data'/f'{code}_raw_excerpt.csv',index=False)
        pd.DataFrame({'bin':V_LABELS,'coincidence_count':counts}).to_csv(output/'data'/f'{code}_pulse_counts.csv',index=False)
        table.to_csv(output/'data'/f'{code}_five_minute_raw.csv',index=False)
        hourly=[]
        groupenv=env5[env5.run==code]
        for hour,g in groupenv.groupby((groupenv.elapsed_start_s//3600).astype(int)):
            n=int(g.coinc_ge_0_mv.sum()); l=float(g.live_s.sum()); e=float(g.exposure_primary_s.sum())
            hourly.append(dict(hour=int(hour),elapsed_mid_h=(g.elapsed_start_s.iloc[0]+g.elapsed_end_s.iloc[-1])/7200,
                               n=n,live_s=l,exposure_s=e,raw_hz=n/l,raw_se=np.sqrt(n)/l,
                               standardized_hz=n/e,standardized_se=np.sqrt(n)/e,
                               triggers=int(g.trigger_count.sum()),board_c=np.average(g.board_c,weights=g.live_s),
                               board_hpa=np.average(g.pressure_board_hpa,weights=g.live_s)))
        hours=pd.DataFrame(hourly); hours.to_csv(output/'data'/f'{code}_hourly_audit.csv',index=False)
        # Raw logged variables: elapsed time, triggers, temperature, and pressure.
        fig,axs=plt.subplots(2,2,figsize=(7.0,5.7),layout='constrained')
        axs[0,0].errorbar(hours.elapsed_mid_h,hours.raw_hz,yerr=hours.raw_se,fmt='o',ms=3,color=COLOURS[code])
        axs[0,0].set(ylabel='Coincidences / live second (Hz)',title='Raw live-time rate; 1 h bins, 1 sigma')
        axs[0,1].plot(hours.elapsed_mid_h,hours.triggers/hours.live_s,'o-',ms=3,color='#575757')
        axs[0,1].set(ylabel='All triggers / live second (Hz)',title='All logged triggers')
        stride=max(1,len(frame)//1500)
        thin=frame.iloc[::stride]
        axs[1,0].plot(thin.elapsed_ms/3.6e6,thin.board_c,lw=.8,color='#a26725')
        axs[1,0].set(ylabel='Board temperature (C)',title='Logged BMP280 temperature')
        axs[1,1].plot(thin.elapsed_ms/3.6e6,thin.board_pa/100,lw=.8,color='#297d80')
        axs[1,1].set(ylabel='Board pressure (hPa)',title='Logged BMP280 pressure')
        for ax in axs.flat: ax.set_xlabel('Elapsed time from nominal start (h)')
        fig.suptitle(f'{code}: reconstructed raw monitoring',fontsize=11)
        save(fig,output,f'{code}_raw_monitoring')
        fig,axs=plt.subplots(1,2,figsize=(7,3.0),layout='constrained')
        axs[0].errorbar(hours.elapsed_mid_h,hours.raw_hz,yerr=hours.raw_se,fmt='o',ms=3,label='Raw',color='#8b8b8b')
        axs[0].errorbar(hours.elapsed_mid_h,hours.standardized_hz,yerr=hours.standardized_se,fmt='.',ms=6,label='Pressure + atmospheric T',color=COLOURS[code])
        axs[0].set(xlabel='Elapsed time (h)',ylabel='Coincidence rate (Hz)')
        axs[0].legend(fontsize=7)
        axs[1].bar(np.arange(12),counts,color=COLOURS[code],alpha=.8)
        axs[1].errorbar(np.arange(12),counts,yerr=np.sqrt(counts),fmt='none',color='black',lw=.65)
        axs[1].set_xticks(np.arange(12),V_LABELS,rotation=65,ha='right',fontsize=7)
        axs[1].set(xlabel='Logged pulse-height interval (mV)',ylabel='Coincidence count')
        save(fig,output,f'{code}_reduction')
        source_record = original_records[code]
        assert info['sha256'] == source_record['sha256']
        manifest.append(source_record)
    hists['Baker']=hists['B09']+hists['B17']
    assert sum(run_info[x]['n'] for x in run_info)==71624
    # Shape comparisons conditional on each run's total.
    comps=[('Hayden / Baker','H11','Baker'),('Junior Lab / Baker','J13','Baker'),
           ('Tilt / vertical Baker','B12','Baker'),('Late / early Baker','B17','B09')]
    shapes=[]
    for name,a,b in comps:
        stat,p,df,expected=chi2_contingency([hists[a],hists[b]],correction=False,lambda_='log-likelihood')
        shapes.append(dict(comparison=name,G=float(stat),df=int(df),p_raw=float(p),
                           minimum_expected=float(expected.min())))
    order=np.argsort([x['p_raw'] for x in shapes]);running=0
    for rank,i in enumerate(order):
        running=max(running,(len(shapes)-rank)*shapes[i]['p_raw'])
        shapes[i]['p_holm']=min(1.,running)
    pd.DataFrame(shapes).to_csv(output/'data/shape_tests_audit.csv',index=False)
    exposures=env['standardizations']['pressure_and_temperature']['runs']
    eb=exposures['B09']['exposure_s']+exposures['B17']['exposure_s'];eh=exposures['H11']['exposure_s']
    bl,bh=[int(x) for x in (hists['Baker'][:7].sum(),hists['Baker'][7:].sum())]
    hl,hh=[int(x) for x in (hists['H11'][:7].sum(),hists['H11'][7:].sum())]
    low=bl/eb-hl/eh; high=bh/eb-hh/eh; total=low+high;F=low/total
    # Separate Poisson counts; fixed archived weather exposures. No uncertainty clipping.
    rng=np.random.default_rng(8131204)
    boots=rng.poisson(np.array([bl,bh,hl,hh]),size=(150000,4))
    dl=boots[:,0]/eb-boots[:,2]/eh;dh=boots[:,1]/eb-boots[:,3]/eh
    fb=dl/(dl+dh)
    fci=np.quantile(fb,[.025,.975]);fse=float(fb.std(ddof=1))
    deficit=dict(low_hz=low,high_hz=high,total_hz=total,fraction=F,bootstrap_ci95=fci,
                 bootstrap_se=fse,bootstrap_draws=150000,seed=8131204,
                 counts=dict(baker_low=bl,baker_high=bh,hayden_low=hl,hayden_high=hh),
                 baker_exposure_s=eb,hayden_exposure_s=eh)
    # Board-temperature-matched diagnostics, separately from the four-test family.
    matched={}
    for name,a,b,t in [('jlab_late_baker_30_32','J13','B17',4),('hayden_early_baker_28_30','H11','B09',3)]:
        ca,cb=board[a][t],board[b][t]
        G,p,df,_=chi2_contingency([ca,cb],correction=False,lambda_='log-likelihood')
        matched[name]=dict(n_a=int(ca.sum()),n_b=int(cb.sum()),high_a=int(ca[7:].sum()),high_b=int(cb[7:].sum()),
                           G=G,df=df,p_unadjusted=p,bin_index=t)
    matched_odds=[]
    for name,a,b in comps:
        ba=board[a] if a!='Baker' else board['B09']+board['B17']
        bb=board[b] if b!='Baker' else board['B09']+board['B17']
        logs=[];weights=[]
        for x,y in zip(ba,bb):
            a1,a0=x[7:].sum(),x[:7].sum();b1,b0=y[7:].sum(),y[:7].sum()
            if min(a1,a0,b1,b0)<=0: continue
            var=1/a1+1/a0+1/b1+1/b0
            logs.append(np.log(a1*b0/(a0*b1)));weights.append(1/var)
        mean=np.average(logs,weights=weights);se=1/np.sqrt(sum(weights))
        matched_odds.append(dict(comparison=name,odds_ratio=np.exp(mean),lo95=np.exp(mean-1.96*se),
                                 hi95=np.exp(mean+1.96*se),strata=len(logs)))
    pd.DataFrame(matched_odds).to_csv(output/'data/temperature_matched_odds.csv',index=False)
    pd.DataFrame({'pulse_bin':V_LABELS,**hists}).to_csv(output/'data/all_pulse_counts.csv',index=False)
    # Archived chord transfer is retained as an archived output, not refitted here.
    transfer=np.array(saved['chord']['archived_tilt_fractions'])
    dev=2*np.sum(hists['B12']*np.log(hists['B12']/(run_info['B12']['n']*transfer)))
    chord=dict(archived_tilt_fractions=transfer,conditional_deviance=float(dev),
               high_fraction=float(transfer[7:].sum()),nominal_rate_ratio=.853425,
               rate_ratio_mc_se=.000438,source_status='archived output vector; original kernel-fit executable not recovered')
    pd.DataFrame({'pulse_bin':V_LABELS,'archived_predicted_tilt_fraction':transfer}).to_csv(output/'data/archived_tilt_transfer.csv',index=False)

    # Common analysis figures.
    fig,axs=plt.subplots(2,1,figsize=(7,5.3),layout='constrained')
    p=pd.read_csv(field/'weather/KBOS_raw.csv',na_values=['M']);p['utc']=pd.to_datetime(p.valid,utc=True)
    axs[0].plot(p.utc,p.mslp,color='#347691',lw=1)
    for spec in RUNS:
        c=spec[0];i=run_info[c];s=pd.Timestamp(i['start_est']);e=pd.Timestamp(i['end_est'])
        axs[0].axvspan(s,e,alpha=.11,color=COLOURS[c]);axs[0].text(s,1031,c,fontsize=8)
    axs[0].set(ylabel='KBOS mean sea-level pressure (hPa)',ylim=(995,1034))
    t=pd.read_csv(field/'results/radiosonde_profiles_processed.csv');t['utc']=pd.to_datetime(t.utc,utc=True)
    for station,g in t.groupby('station'):
        axs[1].plot(g.utc,g.mass_0_1000_k,'o-',ms=3,label=station)
    axs[1].set(ylabel='Mass-weighted atmospheric T (K)',xlabel='UTC date, November 2026')
    axs[1].legend(ncol=3,fontsize=8)
    save(fig,output,'environment_time_series')

    fig,axs=plt.subplots(1,2,figsize=(7,3.4),layout='constrained')
    names=['B09','B17','H11','J13','B12']
    for k,kind in enumerate(('raw','pressure_only','pressure_and_temperature')):
        rows=env['standardizations'][kind]['runs']
        x=np.arange(5)+(k-1)*.18
        axs[0].errorbar(x,[rows[n]['rate_hz'] for n in names],yerr=[rows[n]['se_hz'] for n in names],fmt='o',ms=4,label=kind.replace('_',' '))
    axs[0].set_xticks(np.arange(5),names);axs[0].set_ylabel('Coincidence rate (Hz)');axs[0].legend(fontsize=7)
    rr=env['run_comparisons']
    selected=[r for r in rr if r['name'] in ('B17/B09','H11/Baker','J13/Baker','B12/Baker')]
    for i,r in enumerate(selected):
        v=r['pressure_and_temperature'];q=v['ratio'];lo,hi=v['ci95']
        axs[1].errorbar(q,i,xerr=[[q-lo],[hi-q]],fmt='o',color='#255a7a')
    axs[1].axvline(1,color='#888',ls='--');axs[1].set_yticks(range(len(selected)),[r['name'] for r in selected],fontsize=8)
    axs[1].set_xlabel('Standardized rate ratio; 95% count interval')
    save(fig,output,'rates_and_ratios')

    roof_results = field / 'results' if (field / 'results/roof_curves.csv').exists() else ARCHIVED_FIELD / 'results'
    curves=pd.read_csv(roof_results/'roof_curves.csv');fits=pd.read_csv(roof_results/'roof_fit_summary.csv')
    fig,axs=plt.subplots(1,2,figsize=(7,3.3),layout='constrained')
    for site,g in curves.groupby('site'):
        row=fits[fits.site==site].iloc[0];ax=axs[0]
        ax.plot(g.roof_cm,g.predicted_hz,label=site)
        ax.errorbar(row.fitted_roof_cm,row.observed_pressure_temperature_hz,yerr=row.observed_counting_se_hz,fmt='o',ms=4,color='black')
    axs[0].set(xlim=(0,180),xlabel='Fitted concrete roof parameter (cm)',ylabel='Predicted rate (Hz)');axs[0].legend(fontsize=8)
    scales=pd.read_csv(roof_results/'normalization_sensitivity.csv')
    for site,g in scales.groupby('site'):axs[1].plot(g.absolute_scale,g.concrete_roof_cm,'o-',label=site,ms=4)
    axs[1].set(xlabel='Assumed absolute flux / efficiency scale',ylabel='Fitted roof parameter (cm)')
    save(fig,output,'roof_fit_and_scale')

    fig,axs=plt.subplots(2,1,figsize=(7,5.4),layout='constrained',sharex=True)
    x=np.arange(12)
    for c in ('Baker','H11','J13','B12'):
        n=hists[c];f=n/n.sum();se=np.sqrt(f*(1-f)/n.sum())
        axs[0].errorbar(x,f,yerr=se,fmt='o-',ms=3,label=c,color=COLOURS[c])
    axs[0].set_ylabel('Fraction of all coincidence events');axs[0].legend(ncol=4,fontsize=8)
    for c in ('H11','J13'):
        ee=exposures[c]['exposure_s'];q=(hists[c]/ee)/(hists['Baker']/eb)
        se=q*np.sqrt(1/hists[c]+1/hists['Baker'])
        axs[1].errorbar(x+(-.06 if c=='H11' else .06),q,yerr=se,fmt='o-',ms=3,color=COLOURS[c],label=c)
    axs[1].axhline(1,color='#777',ls='--');axs[1].set_ylabel('Rate in bin / Baker rate in bin');axs[1].set_xticks(x,V_LABELS,rotation=50,ha='right')
    axs[1].set_xlabel('Pulse-height interval (mV); unequal widths, event fractions rather than densities')
    save(fig,output,'pulse_shapes_and_bin_ratios')

    fig,axs=plt.subplots(1,2,figsize=(7,3.3),layout='constrained')
    br=hists['Baker']/eb;hr=hists['H11']/eh
    se=np.sqrt(hists['Baker']/eb**2+hists['H11']/eh**2)
    axs[0].bar(x,br-hr,color=['#ad7a29']*7+['#44878c']*5)
    axs[0].errorbar(x,br-hr,yerr=se,fmt='none',color='black',lw=.7)
    axs[0].axhline(0,color='#555',lw=.7);axs[0].set_xticks(x,V_LABELS,rotation=65,ha='right',fontsize=7)
    axs[0].set(xlabel='Pulse-height interval (mV)',ylabel='Baker minus Hayden rate (Hz)')
    axs[1].hist(fb,bins=90,range=(.3,1.2),density=True,color='#b3c9d4')
    axs[1].axvline(F,color='#1b5675');axs[1].axvspan(*fci,alpha=.15,color='#d29b29')
    axs[1].set(xlabel='Share of rate deficit below 40 mV',ylabel='Poisson bootstrap density')
    save(fig,output,'hayden_deficit_and_uncertainty')

    fig,axs=plt.subplots(1,2,figsize=(7,3.3),layout='constrained')
    tl=['<24','24-26','26-28','28-30','30-32','>=32'];pos=np.arange(6)
    for c in ('B09','H11','J13','B17'):
        y=board[c].sum(axis=1);axs[0].plot(pos,y/y.sum(),'o-',ms=4,label=c,color=COLOURS[c])
    axs[0].set_xticks(pos,tl,rotation=45);axs[0].set(xlabel='Logged board temperature interval (C)',ylabel='Coincidence-event fraction');axs[0].legend(fontsize=8)
    for c in ('J13','B17'):
        n=board[c][4];f=n/n.sum();se=np.sqrt(f*(1-f)/n.sum());axs[1].errorbar(x,f,yerr=se,fmt='o-',ms=3,label=c,color=COLOURS[c])
    axs[1].set_xticks(x,V_LABELS,rotation=65,ha='right',fontsize=7)
    axs[1].set(xlabel='Pulse interval (mV), board 30 <= T < 32 C',ylabel='Conditional event fraction');axs[1].legend(fontsize=8)
    save(fig,output,'board_temperature_check')

    fig,axs=plt.subplots(1,2,figsize=(7,3.4),layout='constrained')
    f=hists['B12']/hists['B12'].sum();se=np.sqrt(f*(1-f)/hists['B12'].sum())
    axs[0].errorbar(x,f,yerr=se,fmt='o',color=COLOURS['B12'],label='B12 observed')
    axs[0].plot(x,transfer,'s-',ms=3,color='#a97c25',label='Archived chord transfer')
    axs[0].set_xticks(x,V_LABELS,rotation=65,ha='right',fontsize=7);axs[0].set(xlabel='Pulse interval (mV)',ylabel='Fraction of tilted coincidences');axs[0].legend(fontsize=7)
    q=next(r for r in rr if r['name']=='B12/Baker')['pressure_and_temperature']
    axs[1].errorbar([q['ratio']],[2],xerr=[[q['ratio']-q['ci95'][0]],[q['ci95'][1]-q['ratio']]],fmt='o',color=COLOURS['B12'])
    axs[1].plot([.849828,.853425],[1,0],'s',color='#a97c25')
    axs[1].set_yticks([2,1,0],['Data, 95% count CI','Transport, fitted Baker','Chord response'])
    axs[1].set(xlabel='Tilt / vertical coincidence rate',xlim=(.80,1.01));axs[1].axvline(1,color='#999',ls='--')
    save(fig,output,'tilt_shape_and_rate')

    # Preserve the early study figures as dated archived results, with numeric sources.
    feasibility=pd.read_csv(ROOT/'analysis/initial/results/feasibility.csv')
    curve=pd.read_csv(ROOT/'analysis/initial/results/concrete_curve.csv')
    fig,axs=plt.subplots(1,2,figsize=(7,3.2),layout='constrained')
    axs[0].plot(feasibility.hours,100*feasibility.atten_3sigma,'o-',label='3 sigma')
    axs[0].plot(feasibility.hours,100*feasibility.atten_5sigma,'s-',label='5 sigma')
    axs[0].set(xlabel='Hours in each of two equal-duration runs',ylabel='Median detectable rate reduction (%)');axs[0].legend(fontsize=8)
    for soft,g in curve.groupby('soft_scale'):axs[1].plot(g.concrete_cm,g.transmission,label=f'Soft scale {soft:g}')
    axs[1].set(xlabel='Illustrative concrete thickness (cm)',ylabel='Model shielded / open rate');axs[1].legend(fontsize=7)
    save(fig,output,'planning_and_soft_source')
    acceptance=pd.read_csv(ROOT/'analysis/initial/results/acceptance.csv')
    bess=pd.read_csv(ROOT/'analysis/initial/results/bess_comparison.csv')
    water=pd.read_csv(ROOT/'analysis/initial/results/water_benchmark.csv')
    fig,axs=plt.subplots(1,3,figsize=(7.0,2.8),layout='constrained')
    axs[0].errorbar(acceptance.separation_cm,acceptance.mc_G,yerr=acceptance.mc_G_se,fmt='o',ms=3,label='MC')
    axs[0].plot(acceptance.separation_cm,acceptance.analytic_G_cm2_sr,'-',label='Quadrature');axs[0].set(xlabel='Paddle centers (cm)',ylabel='Geometric factor (cm2 sr)');axs[0].legend(fontsize=7)
    axs[1].semilogx(bess.p_GeVc,100*bess.rel_difference,'o-');axs[1].axhline(0,color='#777');axs[1].set(xlabel='BESS momentum (GeV/c)',ylabel='Model - measured (%)')
    axs[2].plot(water.depth_cm,water.simulated_relative_to_496cm,label='Simulation');axs[2].plot(water.depth_cm,water.published_fit_relative,'--',label='Published slope');axs[2].set(xlabel='Water depth (cm)',ylabel='Intensity / intensity at 496 cm');axs[2].legend(fontsize=7)
    save(fig,output,'simulation_benchmarks')
    spacing=json.loads((ROOT/'analysis/scenarios/spacing_curve.json').read_text())
    fig,axs=plt.subplots(1,2,figsize=(7,3.0),layout='constrained')
    for kind in ('midplane','finite_volume'):axs[0].plot(np.array(spacing['spacing_cm'])*10,spacing[kind]['ratios'],label=kind.replace('_',' '))
    axs[0].set(xlabel='Assumed center spacing (mm)',ylabel='Rate / rate at 30 mm');axs[0].legend(fontsize=8)
    for s,ys in [('Hayden',[105.96,71.84,38.52]),('Junior Lab',[87.38,53.16,19.96])]:axs[1].plot([30,32.5,35],ys,'o-',label=s)
    axs[1].set(xlabel='Assumed center spacing (mm)',ylabel='Illustrative refitted roof (cm)');axs[1].legend(fontsize=8)
    save(fig,output,'geometry_sensitivity')
    data=dict(source_audit_date=saved['audit_date'],raw_checks='passed',runs=run_info,pulse_counts=hists,board=board,
              shapes=shapes,deficit=deficit,temperature_matched=matched,temperature_matched_odds=matched_odds,
              chord=chord,manifest=manifest,total_counts=71624,total_live_h=sum(r['live_s'] for r in run_info.values())/3600)
    (output/'data/notebook_audit.json').write_text(json.dumps(native(data),indent=2)+'\n')
    (output/'data/raw_file_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(native(dict(counts=data['total_counts'],live_h=data['total_live_h'],raw_checks='passed',
                                 shape_tests=shapes,deficit=deficit,temperature_matched=matched)),indent=2))


if __name__=='__main__': main()
