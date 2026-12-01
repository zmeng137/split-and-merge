import csv,json,pathlib,sys
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent.parent/'plotting-deps'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=pathlib.Path(__file__).resolve().parent
rows=list(csv.DictReader((ROOT/'trajectory-7x4-chi512-v5-relaxed.csv').open()))
step=[int(r['step']) for r in rows]
fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
axes[0].plot(step,[float(r['exact_mz2']) for r in rows],color='black',label='Exact reference',linewidth=1.8)
axes[0].plot(step,[float(r['legacy_mz2']) for r in rows],color='#2865b0',label='PR32 strict',linewidth=2)
axes[0].plot(step,[float(r['candidate_mz2']) for r in rows],color='#da682b',linestyle='--',label='Checked partial + $10^{-3}$ band',linewidth=1.3)
axes[0].set(xlabel='Evolution step',ylabel=r'$m_z^2$',title=r'7$\times$4, $\chi=512$, all 20 steps')
axes[0].legend(fontsize=8)
nonzero=[r for r in rows if float(r['added_mz2_over_exact'])>0]
axes[1].semilogy([int(r['step']) for r in nonzero],[100*float(r['added_mz2_over_exact']) for r in nonzero],marker='o',markersize=3,color='#00857b',label='Added difference / exact value')
axes[1].axhline(.5,color='#9c3131',linestyle=':',label='Predeclared added-error budget (0.5%)')
axes[1].set(xlabel='Evolution step',ylabel='Additional difference (%)',title='Maximum: 0.0000342%')
axes[1].legend(fontsize=8,loc='upper left')
axes[1].text(.02,.02,'Zero differences omitted on log axis.',transform=axes[1].transAxes,fontsize=8,color='#555555')
for ax in axes:ax.set_xticks(range(0,21,2));ax.grid(alpha=.18)
fig.savefig(ROOT/'small-trajectory-accuracy.png',dpi=170)
fig.savefig(ROOT/'small-trajectory-accuracy.pdf')
plt.close(fig)
print(ROOT/'small-trajectory-accuracy.png')
