"""Output spectra of the hexagon from 1540 to 1560 nm for 0, 1 (M0) and 2 (M0, M3) flips, no disorder. Writes broadband.npz and broadband.txt.
Travelling-wave solver of sim/flip_vs_cut/check.py (current paths) with two additions: wavelength-dependent couplers (3D FDTD, 25 nm mesh) and the length of the pulley buses.
Rings resonate at 1550 nm; all heater phases are set there and kept. The group index 2.148 is constant (no group-velocity dispersion)."""
import os, sys, json, inspect, time; here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here + '/../sim/flip_vs_cut')
import model as m, check as c, numpy as np; from model import F0
C0 = c.C0; LB = 294.734756e-6      # centre-line length of one pulley bus between its two ends (layout/unit_cell.py, _pulley_samples(51.5, 20, 30, 8))
Qe, Qi = 2.2e5, 1e6; A, B = m.arms(); one, pair = (A[0][1],), (A[0][1], B[0][0]); cal = here + '/../sim/coupler_cal/data/'
def fit(tag, a, b):                # cubic fit of the normalised FDTD cross power against wavelength (um)
    d = json.load(open(cal + tag + '.json')); x = np.array(d['lam']) - 1.55; y = np.array(d[a])/(np.array(d[a]) + np.array(d[b])); p = np.polyfit(x, y, 3); assert abs(np.polyval(p, x) - y).max() < .01*y.max(); return p
pC, pK = fit('dc_44_g0.5_h0.8_a25', 'cross', 'bar'), fit('pulley_20_g0.5_h0.8_a25', 'ring', 'bus')
c.NG = 2.148; c.Trt = c.NG*2*np.pi*50e-6/C0; FSR = 1/c.Trt; lam = lambda d: C0/(F0 + d)*1e6
cross = lambda d: np.polyval(pC, lam(d) - 1.55) - np.polyval(pC, 0.) + .5017; kap = lambda d: 2*np.pi*F0*c.Trt/Qe*np.polyval(pK, lam(d) - 1.55)/np.polyval(pK, 0.)
src = inspect.getsource(c.wave)
for a, b in (("e == j; q", "e in j; q"), ("m.flux_edge(state, j)", "m.flux_edge('flip', j)"), ("np.exp(1j*K*425.670035e-6)", f"np.exp(1j*K*({m.L2!r} + LBUS))"), m.PATHS[1],
             ("bs = np.array([[1, 1j], [1j, 1]])/np.sqrt(2)", "bs = np.array([[np.cos(TH(df)), 1j*np.sin(TH(df))], [1j*np.sin(TH(df)), np.cos(TH(df))]])"),
             ("np.sqrt(ke*Trt*(ro if (i, p) in ext else 1))", "np.sqrt(KK(df))")): assert src.count(a) == 1, a; src = src.replace(a, b)
exec(src, c.__dict__)
def run(d, f, q, wide=True, shift=0., LBUS=LB):
    """(CCW, CW) output; wide: couplers follow the wavelength, otherwise they are taken at the offset shift"""
    g = (lambda x: x) if wide else (lambda x: 0*x + shift)
    c.TH = lambda x: np.arcsin(np.sqrt(cross(g(x)))); c.KK = lambda x: kap(g(x)); c.LBUS = LBUS
    return np.concatenate([c.wave(x, 'flip', f, q, Qi=Qi, Qe=Qe, ro=1.) for x in np.array_split(d, max(1, d.size//400))])
log = []
def say(s): print(s, flush=True); log.append(s)
ke = F0/Qe; f13 = np.linspace(0, 2*np.pi, 13)[:-1]; STATES = (('0 flips', ()), ('1 flip', one), ('2 flips', pair)); dn = np.linspace(-2.5, 2.5, 101)*ke
def narrow(t, **k):
    for n, f in STATES: P = np.array([run(dn, f, q, wide=False, **k) for q in f13]); T = P.sum(-1); say(f'{t} {n}: S {m.hf.sens(P):.4f}, total peak {100*T.max():.2f}%, lowest peak over loop phase {100*T.max(1).min():.4f}%')
if __name__ == '__main__':
    narrow('narrow band, bus length 0      ', LBUS=0.); narrow('narrow band, with bus length   ')
    lo, hi = C0/1.56e-6 - F0, C0/1.54e-6 - F0; res = [k for k in range(-5, 6) if lo < k*FSR < hi]
    say(f'ring free spectral range {FSR/1e9:.2f} GHz, MZI period {C0/c.NG/(m.L1 - m.L2)/1e9:.2f} GHz; resonances at ' + ', '.join(f'{1e3*lam(k*FSR):.2f}' for k in res) + ' nm')
    d = np.unique(np.concatenate([np.arange(lo, hi, .25e9)] + [k*FSR + np.arange(-40e9, 40.01e9, .05e9) for k in res])); out = dict(d=d, lam=lam(d)*1e3, res=np.array(res)*FSR); t0 = time.time()
    for n, (t, f) in enumerate(STATES):
        out[f'P{n}'] = P = np.array([run(d, f, q) for q in (0., np.pi)])           # loop phase, detuning, (CCW, CW)
        for k in res:
            w = abs(d - k*FSR) < 40e9; say(f'fixed heaters, {t}, {1e3*lam(k*FSR):.2f} nm: ' + '; '.join(f'loop phase {q}: CW {100*P[i, w, 1].max():.3f}%, CCW {100*P[i, w, 0].max():.3f}%' for i, q in enumerate(('0', 'pi'))))
        w = np.all([abs(d - k*FSR) > 40e9 for k in res], axis=0); say(f'fixed heaters, {t}: largest output more than 40 GHz away from every ring resonance {100*P[:, w].max():.1e}%')
    for n, (t, f) in enumerate(STATES):
        for k in res: P = out[f'P{n}'][0].sum(-1); w = np.flatnonzero((abs(d - k*FSR) < 40e9) & (P > .05*P[abs(d - k*FSR) < 40e9].max())); say(f'    extent above 5% of the local maximum, {t}, {1e3*lam(k*FSR):.2f} nm: {(d[w[0]] - k*FSR)/1e9:+.2f} to {(d[w[-1]] - k*FSR)/1e9:+.2f} GHz')
    for k in res:                                                                     # all heaters stay at their settings for 1550 nm
        s = k*FSR; say(f'{1e3*lam(s):.2f} nm, heaters set at 1550 nm: MZI cross power {100*cross(s):.1f}%, Qe {Qe*kap(0.)/kap(s):.2e}')
        for n, f in STATES: P = np.array([run(s + dn, f, q) for q in f13]); T = P.sum(-1); out[f'R{n[0]}_{k}'] = np.array([m.hf.sens(P), T.max()]); say(f'    {n}: S {m.hf.sens(P):.5f}, total peak {100*T.max():.3f}%, ports CW {100*P[..., 1].max():.3f}%, CCW {100*P[..., 0].max():.3f}%')
    k = res[1]; x = k*FSR + np.arange(-15e9, 15e9, .01e9); P = run(x, one, 0.); w = abs(d - k*FSR) < 15e9; say(f'grid check, 1 flip, {1e3*lam(k*FSR):.2f} nm: largest output {100*out["P1"][0, w].max():.4f}% (0.05 GHz step), {100*P.max():.4f}% (0.01 GHz step)')
    x = np.arange(.1*FSR, .9*FSR, .05e9); say(f'finer grid (0.05 GHz) between two resonances: largest output ' + ', '.join(f'{t} {100*run(x, f, 0.).max():.1e}%' for t, f in STATES)); say(f'time {time.time() - t0:.0f} s')
    np.savez_compressed(here + '/broadband.npz', **out); open(here + '/broadband.txt', 'w', encoding='utf-8').write('\n'.join(log) + '\n')
