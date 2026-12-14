"""Hexagon without the external ports of the four intermediate rings R1-R4; everything else as in Figs. 3 and 4 (paths of the current layout, Qe 2.2e5).
Writes no_side_ports.txt. The ports of R0 (input) and R5 (output) stay. Baseline rows must reproduce data.npz.
The separate travelling-wave solver (check.wave) is run for both cases and four flip patterns."""
import os, sys, inspect, itertools; here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here + '/../sim/flip_vs_cut')
import model as m, check as c, numpy as np; from model import F0
src = open(here + '/review_checks.py', encoding='utf-8').read().split("z = np.array([0.])")[0]; exec(src.replace('__file__', 'os.path.join(here, "review_checks.py")'))    # edge() with the current paths
s = inspect.getsource(m.spectrum); a = '- (ki + ko)/2 - ke'; assert s.count(a) == 1
m.PORT = np.ones(6); exec(s.replace(a, '- (ki + ko*PORT[n])/2 - ke'), m.__dict__)
A, B = m.arms(); one, pair, same = (A[0][1],), (A[0][1], B[0][0]), (A[0][1], A[0][0]); Qe = 2.2e5; ke = F0/Qe
f13 = np.linspace(0, 2*np.pi, 13)[:-1]; d3 = np.linspace(-2.5, 2.5, 301)*ke; d4 = np.linspace(-2.2, 2.2, 161)*ke; err = dict(sd=.1, sab=.1, sphi=.1, sds=.05, loss=.2)
log = []
def say(x): print(x, flush=True); log.append(x)
def run(f, d, Qi=1e6, **k): return m.spectrum(d, 'flip' if f else 'keep', f or 0, f13, Qi=Qi, Qe=Qe, ro=1., **k)
OPEN = np.array([1. if n in (m.IN, m.OUT) else 0. for n in range(6)])
say(f'rings IN {m.IN} OUT {m.OUT}, arms {A}, {B}; flips: one {one}, one per arm {pair}, same arm {same}')
for name, port in (('all ports', np.ones(6)), ('no ports on R1-R4', OPEN)):
    m.PORT = port
    for Qi in (1e6, 1e7):
        for t, f in (('0 flips', ()), ('1 flip', one), ('2 flips, one per arm', pair), ('2 flips, same arm', same)):
            P = run(f, d3, Qi); T = P.sum(-1); i = np.unravel_index(T.argmax(), T.shape); h = d3[T[i[0]] > T.max()/2]
            say(f'{name:18s} Qi {Qi:.0e} {t:21s} S {m.hf.sens(P):.4f} total peak {100*T.max():.2f}%, lowest peak over loop phase {T.max(1).min():.1e}, port peaks CCW/CW {(100*P.max((0, 1))).round(3)}%, FWHM at that phase {(h[-1]-h[0])/1e9:.2f} GHz')
    for bs in (19.3e6, 97e6):
        for n in range(4):
            r = [m.metrics(run(f, d4, beta=bs/(F0/1e6), rng=np.random.default_rng(q), **err), d4) for f in itertools.combinations(range(6), n) for q in range(60)]; S, P = (np.array([x[k] for x in r]) for k in ('S', 'peak'))
            say(f'{name:18s} errors, backscatter {bs/1e6:.0f} MHz, {n} flips: S {S.mean():.5f} [{np.percentile(S, 5):.5f}, {np.percentile(S, 95):.5f}], peak {100*P.mean():.2f}% [{100*np.percentile(P, 5):.1f}, {100*np.percentile(P, 95):.1f}]')
# separate travelling-wave solver with the current paths; same changes as in verify.py, plus a port factor per ring
w = inspect.getsource(c.wave)
for a, b in (*m.PATHS, ("e == j; q", "e in j; q"), ("m.flux_edge(state, j)", "m.flux_edge('flip', j)"), ("bs = np.array([[1, 1j], [1j, 1]])/np.sqrt(2)", "bs = np.array([[np.cos(TH), 1j*np.sin(TH)], [1j*np.sin(TH), np.cos(TH)]])"),
             ("(ro if (i, p) in ext else 1)", "(PORT[m.RID[i]] if (i, p) in ext else 1)")): assert w.count(a) == 1, a; w = w.replace(a, b)
c.NG = 2.148; c.Trt = c.NG*2*np.pi*50e-6/c.C0; c.TH = TH; exec(w, c.__dict__); d = d3[::10]
for name, port in (('all ports', np.ones(6)), ('no ports on R1-R4', OPEN)):
    m.PORT = c.PORT = port
    for t, f in (('0 flips', ()), ('1 flip', one), ('2 flips, one per arm', pair), ('2 flips, same arm', same)):
        P = run(f, d); W = np.array([c.wave(d, 'flip', f, q, Qi=1e6, Qe=Qe, ro=1.) for q in f13])
        say(f'travelling-wave check, {name:18s} {t:21s} S {m.hf.sens(P):.4f} / {m.hf.sens(W):.4f}, peak {100*P.sum(-1).max():.2f}% / {100*W.sum(-1).max():.2f}%, largest difference / peak {100*abs(P - W).max()/W.sum(-1).max():.2f}%')
m.PORT = np.ones(6)
for L in (.1, .2): say(f'edge loss {L} dB, all ports: ' + ', '.join(f'{t} S {m.hf.sens(P):.4f} peak {100*P.sum(-1).max():.2f}%' for t, f in (('0 flips', ()), ('1 flip', one)) for P in [run(f, d3, loss=L)]))
open(here + '/no_side_ports.txt', 'w', encoding='utf-8').write('\n'.join(log) + '\n')
