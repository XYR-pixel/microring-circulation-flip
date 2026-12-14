"""Output spectra of the hexagon (rings R0-R5) at fixed loop phase, from data.npz (same data as Fig. 3): Fig. S1; and from 1540 to 1560 nm, from broadband.npz: Fig. S2."""
import os, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
here = os.path.dirname(os.path.abspath(__file__)); D = np.load(here + '/data.npz'); f, fl = D['df3']/1e9, D['flux']
plt.rcParams.update({'font.family': 'Arial', 'font.size': 7, 'axes.linewidth': .7, 'xtick.direction': 'in', 'ytick.direction': 'in', 'mathtext.fontset': 'custom'})
C = (('#0b3c78', '-', '0'), ('#3f8fe8', '--', r'$\pi$/2'), ('#e0722c', ':', r'$\pi$'))
fig, ax = plt.subplots(2, 3, figsize=(5.4, 3.0), sharex=True, sharey=True)
for c, t in enumerate(('No flip', 'One flip (M0)', 'Two flips (M0 and M3)')):
    P = 100*D[f'hex{c}']                                  # loop phase, detuning, (CCW, CW)
    for r, (name, k) in enumerate((('CW port', 1), ('CCW port', 0))):
        a = ax[r, c]
        for (col, ls, lab), th in zip(C, (0, np.pi/2, np.pi)):
            y = P[abs(fl - th).argmin(), :, k]; a.plot(f, y, color=col, ls=ls, lw=1.4, label=lab); w = f[y > y.max()/2]
            print(f'{t:22s} {name:8s} phase {th/np.pi:.1f} pi: peak {y.max():.4f}% at {f[y.argmax()]:+.2f} GHz, FWHM {w[-1]-w[0]:.2f} GHz')
        a.set_ylim(0, 8.8); a.set_xlim(f[0], f[-1]); a.text(.05, .9, f'({"abcdef"[3*r + c]}) {name}', transform=a.transAxes, weight='bold', va='center')
        if r == 0: a.set_title(t, fontsize=7)
        else: a.set_xlabel('Detuning (GHz)')
        if c == 0: a.set_ylabel('Output (% of input)')
ax[0, 2].legend(title='Loop phase (rad)', frameon=False, fontsize=7, title_fontsize=7, loc='center right')
fig.tight_layout(pad=.5, w_pad=.9); fig.savefig(here + '/spectra_hexagon.png', dpi=250); fig.savefig(here + '/spectra_hexagon.pdf')

B = np.load(here + '/broadband.npz'); x, d, res = B['lam'], B['d']/1e9, B['res']/1e9; BL, OR = '#257de0', '#f47230'
fig = plt.figure(figsize=(5.4, 4.1)); g = fig.add_gridspec(3, 3, width_ratios=[2.5, 1, 1], left=.085, right=.985, bottom=.1, top=.94, wspace=.1, hspace=.14); z = [int(abs(res - v).argmin()) for v in (0, 888.5)]
for n, t in enumerate(('No flip', 'One flip (M0)', 'Two flips (M0, M3)')):
    P = 100*B[f'P{n}']; ax = [fig.add_subplot(g[n, i]) for i in range(3)]
    ax[0].plot(x, P[0, :, 1], color=BL, lw=1); ax[0].plot(x, -P[0, :, 0], color=OR, lw=1); ax[0].set_xlim(1540, 1560); ax[0].set_xticks(range(1540, 1561, 5))
    for a, k in zip(ax[1:], z):
        for q, ls, al in ((0, '-', 1), (1, '--', .8)): a.plot(d - res[k], P[q, :, 1], color=BL, ls=ls, lw=1.3, alpha=al); a.plot(d - res[k], -P[q, :, 0], color=OR, ls=ls, lw=1.3, alpha=al)
        a.set_xlim(-2.6, 2.6); a.set_xticks((-2, -1, 0, 1, 2))
    for i, a in enumerate(ax):
        a.axhline(0, color='#191919', lw=.6); a.set_ylim(-13, 13); a.set_yticks((-8, -4, 0, 4, 8), ('8', '4', '0', '4', '8') if i == 0 else []); a.text(.03 if i == 0 else .07, .9, f'({"abcdefghi"[3*n + i]})' + (f' {t}' if i == 0 else ''), transform=a.transAxes, weight='bold', va='center')
        if n < 2: a.set_xticklabels([])
    ax[0].set_ylabel('Output (%)')
    if n == 0:
        for a, s_ in zip(ax, ('Loop phase 0', '1550.00 nm', '1542.91 nm')): a.set_title(s_, fontsize=7, pad=4)
        ax[0].text(.985, .9, 'CW port (up)', color=BL, transform=ax[0].transAxes, ha='right', va='center'); ax[0].text(.985, .1, 'CCW port (down)', color='#c9541a', transform=ax[0].transAxes, ha='right', va='center')
        ax[1].plot([], [], '-', color='#444444', label='0'); ax[1].plot([], [], '--', color='#444444', label='π'); ax[1].legend(title='Loop phase', frameon=False, fontsize=6.5, title_fontsize=6.5, loc='lower center', ncol=2, handlelength=2, borderaxespad=.3, columnspacing=1)
    if n == 2: ax[0].set_xlabel('Wavelength (nm)'); ax[1].set_xlabel('Detuning (GHz)'); ax[2].set_xlabel('Detuning (GHz)')
fig.savefig(here + '/spectra_broadband.png', dpi=300); fig.savefig(here + '/spectra_broadband.pdf')
