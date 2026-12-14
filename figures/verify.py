"""Independent travelling-wave check of the current hexagon at the calibrated point, for 0, 1, 2 flips (same arm / one per arm). Reuses check.wave with current path lengths."""
import os, sys, inspect; here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here + '/../sim/flip_vs_cut')
import model as m, check as c, numpy as np; from model import F0
src = inspect.getsource(c.wave)
for a, b in (*m.PATHS, ("e == j; q", "e in j; q"), ("m.flux_edge(state, j)", "m.flux_edge('flip', j)"), ("bs = np.array([[1, 1j], [1j, 1]])/np.sqrt(2)", "bs = np.array([[np.cos(TH), 1j*np.sin(TH)], [1j*np.sin(TH), np.cos(TH)]])")): assert src.count(a) == 1, a; src = src.replace(a, b)
c.NG = 2.148; c.Trt = c.NG*2*np.pi*50e-6/c.C0; c.TH = np.arcsin(np.sqrt(.5017)); exec(src, c.__dict__)
D = np.load(here + '/data.npz'); Qe, Qi = float(D['Qe']), float(D['Qi']); d = np.linspace(-2.5, 2.5, 301)[::10]*F0/Qe; fl = np.linspace(0, 2*np.pi, 73)[::6]; A, B = m.arms(); e0, e1, b0 = A[0][1], A[0][0], B[0][0]
for n, f in (('0 flips', ()), ('1 flip', (e0,)), ('2 flips, one per arm', (e0, b0)), ('2 flips, same arm', (e0, e1))):
    P = np.array([c.wave(d, 'flip', f, q, Qi=Qi, Qe=Qe, ro=1.) for q in fl]); T = P.sum(-1); s = f'{n:22s} S {m.hf.sens(P[:-1]):.4f} total peak {T.max():.4f}, lowest over loop phase {T.max(1).min():.1e}, ports (CCW, CW) {P.max((0, 1)).round(4)}'
    k = {(): 'hex0', (e0,): 'hex1', (e0, b0): 'hex2'}.get(f)
    if k: s += f', largest difference from the main model / peak {abs(P - D[k][::6, ::10]).max()/T.max():.1e}'
    print(s)
