"""Plot the fitted roof thicknesses and residuals at all five acquisitions."""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT/'results'
COLORS = {'Baker': '#255c96', 'Hayden': '#087a75', 'Junior Lab': '#8a4454'}
INK = '#263846'
SLATE = '#8799a3'


def main():
    fits = pd.read_csv(RESULTS/'roof_fit_summary.csv')
    curves = pd.read_csv(RESULTS/'roof_curves.csv')
    runs = pd.read_csv(RESULTS/'roof_fit_by_run.csv')
    out = ROOT/'figures'
    out.mkdir(exist_ok=True)
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.labelcolor': INK,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.edgecolor': SLATE, 'text.color': INK, 'xtick.color': INK,
        'ytick.color': INK, 'pdf.fonttype': 42, 'savefig.facecolor': 'white',
    })
    fig, (rate, residual) = plt.subplots(1,2,figsize=(9.1,3.9),layout='constrained',
                                         gridspec_kw={'width_ratios':[1.12,1]})
    rate.axvline(15, color=SLATE, lw=1, ls='--')
    rate.text(17,.1285,'Original 15 cm',fontsize=8.2,color='#526977')
    for record in fits.itertuples():
        data = curves[(curves.site == record.site) & (curves.roof_cm <= 140)]
        color = COLORS[record.site]
        if record.site != 'Hayden':
            label = 'Baker and Hayden model' if record.site == 'Baker' else 'Junior Lab model'
            rate.plot(data.roof_cm,data.predicted_hz,color=color,lw=1.6,label=label)
        rate.errorbar(record.fitted_roof_cm,record.observed_pressure_temperature_hz,
                      yerr=record.observed_counting_se_hz,fmt='o',color=color,
                      markeredgecolor='white',markersize=6,lw=1.15,capsize=2,zorder=3)
        offsets = {'Baker': (5,4), 'Hayden': (5,5), 'Junior Lab': (-45,-17)}
        rate.annotate(record.site,(record.fitted_roof_cm,record.observed_pressure_temperature_hz),
                      xytext=offsets[record.site],textcoords='offset points',fontsize=8,color=color)
    rate.set(xlabel='Equivalent concrete roof thickness (cm)', ylabel='Coincidence rate (Hz)',
             xlim=(0,143),ylim=(.125,.180),xticks=np.arange(0,141,20))
    rate.set_title('Vertical roof fits',loc='left',fontweight='semibold')
    rate.legend(loc='upper right',frameon=False,fontsize=8.2)
    rate.grid(axis='y',alpha=.2)

    labels = {'B09': 'Baker · Nov 9', 'H11':'Hayden · Nov 11',
              'B12':'Baker 25° · Nov 12', 'J13':'Junior Lab · Nov 13', 'B17':'Baker · Nov 17'}
    y = np.arange(len(runs))[::-1]
    residual.axvspan(-1,1,color='#dce9ed',lw=0,label='±1% target')
    residual.axvline(0,color=SLATE,lw=.8,ls='--')
    for row, yy in zip(runs.itertuples(), y):
        holdout = row.run == 'B12'
        sigma = (100+row.relative_difference_pct)/np.sqrt(row.observed_count)
        residual.errorbar(row.relative_difference_pct,yy,xerr=sigma,
                          fmt='D' if holdout else 'o',
                          color='#b36a24' if holdout else COLORS[row.site],ms=5,
                          lw=1.1,capsize=2,label='Held-out tilt' if holdout else None)
    residual.set_yticks(y,[labels[k] for k in runs.run])
    residual.set(xlabel='Rate error relative to measurement (%)',ylim=(-.5,4.5),xlim=(-14,3))
    residual.set_title('Agreement by run',loc='left',fontweight='semibold')
    residual.legend(loc='lower left',frameon=False,fontsize=8.2)
    residual.grid(axis='x',alpha=.2)
    fig.savefig(out/'roof_fit_and_tilt.pdf')
    fig.savefig(out/'roof_fit_and_tilt.png',dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
