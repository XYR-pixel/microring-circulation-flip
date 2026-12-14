"""Flip-versus-cut control for the single hexagon (netlist_n1). Linear, reciprocal.
CMT part reuses edge/edge_block of sim/structure/hexagon_full.py.
States: 'keep' all edges keep; 'flip' edge j flipped; 'remove' edge j and its two couplers absent;
'term' couplers of edge j stay, both buses end in matched loads; 'detune' ring r shifted by D*kappa_e.
Input CW at R0, output both lanes of R5. The flux knob sits on an intact keep edge."""
import json, os, sys
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v] = '2'
import numpy as np
SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.dont_write_bytecode = True
sys.path.insert(0, SRC + '/sim/structure')
import hexagon_full as hf
from hexagon_full import F0, EDGES, RID, IN, OUT, edge, edge_block
NAMES = {i: r for r, i in RID.items()}
_p = json.load(open(SRC + '/layout/out/netlist_n1.json', encoding='utf-8'))['edge_path_ranges_um']
L1, L2 = (_p[k]['min']*1e-6 for k in ('upper_long', 'lower_short')); assert all(v['min'] == v['max'] for v in _p.values())   # the two paths of an edge in the current layout (m)
PATHS = (("425.670035e-6", repr(L2)), ("K*500e-6", f"K*{L1 - L2!r}"))                                                  # put them into the source of check.wave
def arms():
    """edges of the two arms R0 -> R5, in order; and the two inner rings of each arm"""
    adj = {}
    for j, (a, b, *_) in enumerate(EDGES): adj.setdefault(a, []).append((j, b)); adj.setdefault(b, []).append((j, a))
    out = []
    for j, n in adj[IN]:
        p, r = [j], [n]
        while n != OUT:
            j, n = next((k, m) for k, m in adj[n] if k != p[-1]); p.append(j); r.append(n)
        out.append((p, r[:-1]))
    return out
def flux_edge(state, j):
    """an intact keep edge in the arm that does not hold the modified element"""
    A, B = arms()
    if state == 'keep': return A[0][1]
    if isinstance(j, tuple): return next(e for e in (A[0][1], B[0][1], *A[0], *B[0]) if e not in j)   # several flips
    return (B if j in (A[1] if state == 'detune' else A[0]) else A)[0][1]
def spectrum(df, state, j, flux, Qi=1e7, Qe=1e6, ro=1., D=0., loss=.1, rng=None, sd=0., beta=0., sab=0., sphi=0., sds=0.):
    ki, ke = F0/Qi, F0/Qe; ko = ro*ke; r = rng or np.random.default_rng(0)
    z = r.normal(size=(6, 5)); ph = r.uniform(0, 2*np.pi, 6); fe = flux_edge(state, j)
    M0 = np.zeros((df.size, 12, 12), complex)
    for n in range(6):
        x = sd*ke*z[n, 0] + (D*ke if state == 'detune' and n == j else 0)
        for m in (0, 1): M0[:, 2*n+m, 2*n+m] += 1j*(df - x) - (ki + ko)/2 - ke
        b = beta*ki*np.exp(1j*ph[n]); M0[:, 2*n, 2*n+1] += 1j*b; M0[:, 2*n+1, 2*n] += 1j*np.conj(b)
    def add(M, e, a):
        A, B = EDGES[e][:2]; ix = [2*A, 2*A+1, 2*B, 2*B+1]
        if state in ('remove', 'term') and e == j:
            if state == 'remove': M[:, ix, ix] += ke/2          # no coupler: give back its ke/2 decay
            return
        T = edge(df, state == 'flip' and (e in j if isinstance(j, tuple) else e == j), -a + sab*z[e, 1], a + sab*z[e, 2], sphi*z[e, 3], sds*z[e, 4], loss)
        M[np.ix_(range(df.size), ix, ix)] += ke*edge_block(T)
    for e in range(6):
        if e != fe: add(M0, e, 0.)
    rhs = np.zeros((df.size, 12, 1), complex); rhs[:, 2*IN] = -np.sqrt(ko); res = []
    for fl in np.atleast_1d(flux):
        M = M0.copy(); add(M, fe, fl); s = np.linalg.solve(M, rhs)[..., 0]
        res.append(ko*np.abs(s[:, [2*OUT+1, 2*OUT]])**2)
    return np.array(res)                                        # (nflux, nf, 2)
def metrics(P, df):
    T = P.sum(-1)
    return dict(S=float(hf.sens(P)), peak=float(T.max()), worst_flux_peak=float(T.max(1).min()),
                area=float(np.trapezoid(T, df).max()), area_min=float(np.trapezoid(T, df).min()), lane=[float(x) for x in P.max((0, 1))])
