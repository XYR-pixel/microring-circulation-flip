"""Figs. 2-4 from data.npz (run fig_data.py first). Writes fig2/3/4 as PDF and 600 dpi PNG. Width 7 in = two OL columns."""
import os, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt; from matplotlib.colors import LinearSegmentedColormap
here = os.path.dirname(os.path.abspath(__file__)); D = np.load(here + '/data.npz'); ke = 299792458/1550e-9/D['Qe']
BL, OR, AQ, INK, MUT = '#257de0', '#f47230', '#00a283', '#191919', '#666666'
plt.rcParams.update({'font.family': 'Arial', 'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic', 'font.size': 7.5, 'axes.linewidth': .6, 'axes.edgecolor': INK, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
    'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.major.width': .6, 'ytick.major.width': .6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'lines.linewidth': 1.3, 'legend.frameon': False, 'legend.fontsize': 6.8, 'legend.handlelength': 1.6, 'pdf.fonttype': 42})
PI = ([0, np.pi/2, np.pi, 1.5*np.pi, 2*np.pi], ['0', 'π/2', 'π', '3π/2', '2π'])
def tag(ax, s, x=-.2, y=1.06): ax.text(x, y, f'({s})', transform=ax.transAxes, fontsize=8.5, fontweight='bold', va='center')
def save(f, n): f.savefig(f'{here}/{n}.pdf'); f.savefig(f'{here}/{n}.png', dpi=600); plt.close(f)
def fig2():
    f, a = plt.subplots(1, 3, figsize=(7, 2.15), gridspec_kw=dict(left=.065, right=.99, bottom=.19, top=.87, wspace=.33))
    for n, c, s in ((35, MUT, '--'), (44, INK, '-')): l, y = D[f'lam{n}']*1e3, D[f'cross{n}']*100; a[0].plot(l, y, s, color=c); a[0].text(1503, y[-1] + 5.2, f'{n} µm', color=c)
    a[0].axhline(50, color='#bbbbbb', lw=.6, zorder=0); a[0].axvline(1550, color='#bbbbbb', lw=.6, zorder=0); a[0].set(xlabel='Wavelength (nm)', ylabel='Coupler cross power (%)', xlim=(1500, 1600), ylim=(20, 70))
    p = D['phi']; P = D['two_phi44']*100
    for i, c, s, t in ((0, BL, '-', 'CW'), (1, OR, '--', 'CCW')): a[1].plot(p, P[:, i], s, color=c, label=t)
    a[1].set(xlabel='MZI heater phase (rad)', ylabel='Output of second ring (%)', xlim=(0, 2*np.pi), ylim=(0, 14.5)); a[1].set_xticks(*PI); a[1].legend(loc='upper center', ncol=2, columnspacing=1.2, borderaxespad=.2)
    x = D['df2']/1e9
    a[2].plot(x, D['two_keep44'][:, 0]*100, color=BL, label='keep: CW'); a[2].plot(x, D['two_flip44'][:, 1]*100, '--', color=OR, label='flip: CCW')
    w = np.maximum(D['two_keep44'][:, 1], D['two_flip44'][:, 0]).max()*100; a[2].set(xlabel='Detuning (GHz)', ylabel='Output of second ring (%)', xlim=(x[0], x[-1]), ylim=(0, 14.5)); a[2].legend(loc='upper right', borderaxespad=.2)
    print('fig2c largest wrong-direction output %', w)
    for q, s in zip(a, 'abc'): tag(q, s)
    save(f, 'fig2')
def fig3():
    cm = LinearSegmentedColormap.from_list('b', ['#ffffff', '#cfe2f9', '#86b6ef', '#257de0', '#12488a', '#0b2547']); f = plt.figure(figsize=(7, 3.2)); g = f.add_gridspec(2, 4, width_ratios=[1, 1, 1, .045], left=.07, right=.935, bottom=.125, top=.93, wspace=.16, hspace=.46)
    x, fl = D['df3']/1e9, D['flux']; v = D['hex0'].sum(-1).max()*100
    for n, t in enumerate(('No flip', 'One flip', 'Two flips, one per arm')):
        P = D[f'hex{n}']*100; a = f.add_subplot(g[0, n]); h = a.pcolormesh(fl, x, P.sum(-1).T, cmap=cm, vmin=0, vmax=v, rasterized=True, shading='gouraud'); a.set_xticks(*PI); a.set_title(t, fontsize=7.5, pad=4); tag(a, 'abc'[n], -.06 if n else -.2, 1.08)
        b = f.add_subplot(g[1, n]); b.plot(fl, P[:, :, 1].max(1), color=BL, label='CW port'); b.plot(fl, P[:, :, 0].max(1), '--', color=OR, label='CCW port'); b.set(xlim=(0, 2*np.pi), ylim=(-.2, 9.6), xlabel='Loop phase (rad)'); b.set_xticks(*PI); tag(b, 'def'[n], -.06 if n else -.2)
        if n == 1: b.plot(fl, P.sum(-1).max(1), ':', color=INK, label='_'); b.text(np.pi, 4.45, 'both ports together', ha='center', color=INK, fontsize=6.8)
        if n: a.set_yticklabels([]); b.set_yticklabels([])
        else: a.set_ylabel('Detuning (GHz)'); b.set_ylabel('Peak output (%)')
        b.legend(loc='upper center', ncol=2, columnspacing=.9, handletextpad=.4, borderaxespad=.2)
    c = f.colorbar(h, cax=f.add_subplot(g[0, 3])); c.set_label('Total output (%)'); c.outline.set_linewidth(.6); save(f, 'fig3')
def fig4():
    f, a = plt.subplots(1, 3, figsize=(7, 2.3), gridspec_kw=dict(left=.06, right=.99, bottom=.2, top=.88, wspace=.3, width_ratios=[1, 1, 1.15]))
    for k, (bs, c) in enumerate(((19, BL), (97, OR))):
        for n in range(4):
            s = D[f'S{n}_{bs}'].ravel(); q = np.percentile(s, [5, 95]); X = n + (k - .5)*.34
            a[0].plot([X, X], q, color=c, lw=3.2, alpha=.35, solid_capstyle='round'); a[0].plot(X, s.mean(), 'os'[k], color=c, ms=4, label=f'{bs} MHz' if n == 0 else None)
    a[0].set(xlabel='Number of flipped edges', ylabel='Interference contrast $S$', ylim=(0, 1.04), xlim=(-.5, 3.5), xticks=range(4)); a[0].legend(title='Backscattering', title_fontsize=6.8, loc='center', bbox_to_anchor=(.37, .64), borderaxespad=0)
    C = D['C']*100
    for k, c, t in (('Sc2', AQ, 'two flips'), ('Sc1', INK, 'one flip')): y = D[k]; a[1].fill_between(C, y.min(1), y.max(1), color=c, alpha=.18, lw=0); a[1].plot(C, y.mean(1), color=c); a[1].text(*((62, .8) if k == 'Sc2' else (67, .07)), t, color=INK, ha='center')
    for v, t in ((36.7, '35 µm'), (50.2, '44 µm')): a[1].axvline(v, color=MUT, lw=.7, ls=':'); a[1].text(v + .8, .5, t, color=MUT, rotation=90, va='center', fontsize=6.8)
    a[1].set(xlabel='Coupler cross power (%)', ylabel='Interference contrast $S$', xlim=(30, 75), ylim=(0, 1.04))
    R = [('keep', 'Keep all'), ('flip', 'Flip one edge'), ('cut_end', 'Cut end edge'), ('cut_mid', 'Cut middle edge'), ('detune', 'Detune one ring')]
    for i, (k, t) in enumerate(R):
        S, P, _ = D['cmp_' + k]; y = len(R) - 1 - i
        for v, c, mk, o in ((P, AQ, 'D', .14), (S, INK, 'o', -.14)): q = np.percentile(v, [5, 95]); a[2].plot(q, [y + o]*2, color=c, lw=3, alpha=.3, solid_capstyle='round'); a[2].plot(v.mean(), y + o, mk, color=c, ms=3.8, label=('Peak output / keep' if c == AQ else 'Contrast $S$') if i == 0 else None)
    a[2].set(xlim=(-.03, 1.08), ylim=(-.6, 4.6), yticks=range(len(R)), xlabel='Value'); a[2].set_yticklabels([t for _, t in R][::-1]); a[2].tick_params(axis='y', length=0); a[2].legend(loc='lower right', bbox_to_anchor=(1.03, .995), ncol=2, columnspacing=1, borderaxespad=0, handletextpad=.2)
    b = a[2].get_position(); a[2].set_position([b.x0 + .06, b.y0, b.width - .06, b.height]); tag(a[0], 'a'); tag(a[1], 'b'); tag(a[2], 'c', -.42); save(f, 'fig4')
fig2(); fig3(); fig4()
