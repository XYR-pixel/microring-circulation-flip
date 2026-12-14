"""Data for Figs. 2-4 with the 800 nm calibration. usage: fig_data.py <netlist_n1.json> ; writes data.npz and data_summary.txt
Model: sim/flip_vs_cut/model.py (frequency-domain CMT + exact waves in the MZI edges), with the path lengths of the given netlist."""
import sys, os, json, itertools
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here + '/../sim/flip_vs_cut')
import model as m, numpy as np
from model import F0
net = json.load(open(sys.argv[1], encoding='utf-8')); m.hf.NG = 2.148; C0 = 299792458.
L = {k: {p['path_lengths_um'][k] for e in net['edges'] for p in e['paths']} for k in ('upper_long', 'lower_short')}
assert all(len(v) == 1 for v in L.values()), L
L1, L2 = (next(iter(L[k]))*1e-6 for k in ('upper_long', 'lower_short')); print('netlist', net['layout_revision'], 'edge paths', L1, L2)
old = json.load(open(m.SRC + '/layout/out/netlist_n1.json', encoding='utf-8'))         # connections used by the model
key = lambda n: [(e['ring_a']['ring_id'], e['ring_a']['port'], e['ring_b']['ring_id'], e['ring_b']['port'], [(w['lane'], w['a']['bus_end'], w['b']['bus_end']) for w in e['waveguides']]) for e in n['edges']]
assert key(net) == key(old), 'connections differ from the model'
CR = [0.5017]                                                                                     # cross power of each MZI coupler (25 nm FDTD, 44 um)
def edge(df, flip, a, b, dphi, ds, loss):
    k = 2*np.pi*m.hf.NG/C0*df; th = np.arcsin(np.sqrt(CR[0])) + ds; c = np.array([[np.cos(th), 1j*np.sin(th)], [1j*np.sin(th), np.cos(th)]])
    arm = np.zeros((df.size, 2, 2), complex); arm[:, 0, 0] = np.exp(1j*k*L1); arm[:, 1, 1] = np.exp(1j*(k*L2 + (0 if flip else np.pi) + dphi))
    return 10**(-loss/20)*np.diag([np.exp(1j*b), 1]) @ c @ arm @ c @ np.diag([1, np.exp(1j*a)])
m.edge = edge
Qe, Qi = 2.2e5, 1e6; ke = F0/Qe; ki = F0/Qi; out = dict(Qe=Qe, Qi=Qi, L1=L1, L2=L2); log = [f'netlist {net["layout_revision"]}, edge paths {L1*1e6:.6f} / {L2*1e6:.6f} um, Qe {Qe:.2g}, Qi {Qi:.2g}, coupler {CR[0]}']
def say(s): print(s, flush=True); log.append(s)
# --- Fig. 2: couplers from FDTD, and two rings joined by one MZI
cal = here + '/../sim/coupler_cal/data/'
for n, t in ((35, 'dc_35_g0.5_h0.8_a25'), (44, 'dc_44_g0.5_h0.8_a25')):
    d = json.load(open(cal + t + '.json')); out[f'lam{n}'] = np.array(d['lam']); out[f'cross{n}'] = np.array(d['cross'])/(np.array(d['cross']) + np.array(d['bar']))
def two(df, phi, C):
    """input CW at ring A, output (CW, CCW) of ring B; each ring has three ports, the unused ones are matched. phi = 0 flip, pi keep"""
    CR[0] = C; M = np.zeros((df.size, 4, 4), complex)
    for n in range(4): M[:, n, n] += 1j*df - (ki + 3*ke)/2
    M += ke*m.edge_block(edge(df, True, 0, 0, phi, 0, .1)); r = np.zeros((df.size, 4, 1), complex); r[:, 0] = -np.sqrt(ke); s = np.linalg.solve(M, r)[..., 0]; return ke*np.abs(s[:, 2:])**2
out['phi'] = np.linspace(0, 2*np.pi, 181); df = np.linspace(-3, 3, 401)*ke; out['df2'] = df
for n, C in ((44, .5017), (35, .3673)):
    P = np.array([two(np.array([0.]), p, C)[0] for p in out['phi']]); out[f'two_phi{n}'] = P; out[f'two_keep{n}'] = two(df, np.pi, C); out[f'two_flip{n}'] = two(df, 0., C)
    k, f = out[f'two_keep{n}'][200], out[f'two_flip{n}'][200]; say(f'two rings, {n} um: keep CW {k[0]:.4f} CCW {k[1]:.2e}; flip CW {f[0]:.2e} CCW {f[1]:.4f}; wrong/right in flip {f[0]/f[1]:.4f}')
CR[0] = .5017
# --- Fig. 3: hexagon, 0/1/2 flips against loop phase, no random errors
A, B = m.arms(); one, pair = (A[0][1],), (A[0][1], B[0][0]); fl = np.linspace(0, 2*np.pi, 73); d3 = np.linspace(-2.5, 2.5, 301)*ke; out.update(flux=fl, df3=d3)
for n, f in enumerate(((), one, pair)):
    P = m.spectrum(d3, 'flip' if n else 'keep', f if n else 0, fl, Qi=Qi, Qe=Qe, ro=1.); out[f'hex{n}'] = P; T = P.sum(-1)
    say(f'hexagon, {n} flips {f}: S {m.hf.sens(P[::6]):.4f}, total peak {T.max():.4f}, lowest peak over loop phase {T.max(1).min():.2e}, port peaks CCW/CW {P.max((0, 1)).round(4)}')
# --- Fig. 4: errors
f13 = np.linspace(0, 2*np.pi, 13)[:-1]; d4 = np.linspace(-2.2, 2.2, 161)*ke; err = dict(sd=.1, sab=.1, sphi=.1, sds=.05, loss=.2); N = 60
for bs in (19.3e6, 97e6):
    for n in range(4):
        r = [[m.metrics(m.spectrum(d4, 'flip' if n else 'keep', c if n else 0, f13, Qi=Qi, Qe=Qe, ro=1., beta=bs/ki, rng=np.random.default_rng(q), **err), d4) for q in range(N)] for c in itertools.combinations(range(6), n)]
        S, P = (np.array([[x[k] for x in a] for a in r]) for k in ('S', 'peak')); out[f'S{n}_{bs/1e6:.0f}'], out[f'P{n}_{bs/1e6:.0f}'] = S, P
        say(f'errors, backscatter {bs/1e6:.0f} MHz, {n} flips: S mean {S.mean():.3f} [5% {np.percentile(S, 5):.3f}, 95% {np.percentile(S, 95):.3f}], peak {P.mean():.4f}')
out['C'] = np.linspace(.3, .75, 19); SS = []
for C in out['C']:
    CR[0] = C; SS.append([[m.metrics(m.spectrum(d4, 'flip', c, f13, Qi=Qi, Qe=Qe, ro=1.), d4)['S'] for c in itertools.combinations(range(6), n)] for n in (1, 2)])
out['Sc1'] = np.array([s[0] for s in SS]); out['Sc2'] = np.array([s[1] for s in SS]); CR[0] = .5017
e0, e1, r0 = A[0][1], A[0][0], A[1][0]; keep = None
for name, st, j, kw in (('keep', 'keep', 0, {}), ('flip', 'flip', e0, {}), ('flip_end', 'flip', e1, {}), ('cut_mid', 'remove', e0, {}), ('cut_end', 'remove', e1, {}), ('detune', 'detune', r0, dict(D=20.))):
    r = [m.metrics(m.spectrum(d4, st, j, f13, Qi=Qi, Qe=Qe, ro=1., beta=19.3e6/ki, rng=np.random.default_rng(q), **err, **kw), d4) for q in range(N)]
    S, P, B1 = np.array([x['S'] for x in r]), np.array([x['peak'] for x in r]), np.array([max(x['lane']) for x in r]); keep = P if keep is None else keep; out['cmp_' + name] = np.array([S, P/keep, B1/keep])
    say(f'control {name:8s}: S {S.mean():.3f}, peak/keep {(P/keep).mean():.3f}, best port/keep {(B1/keep).mean():.3f}')
np.savez_compressed(here + '/data.npz', **out); open(here + '/data_summary.txt', 'w', encoding='utf-8').write('\n'.join(log) + '\n')
