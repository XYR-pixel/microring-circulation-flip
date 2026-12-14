"""Linear transmission of the laid-out single hexagon (connections from layout/out/netlist_n1.json).
Frequency-domain CMT for the rings, exact waves in every MZI edge (dispersion, loss, multiple passes).
Only reciprocal parts. The path lengths below are those of an earlier layout (35 um couplers); figures/fig_data.py replaces edge() with the final values. Fields ~ exp(-i w t); frequencies in Hz; rates kappa/2pi in Hz.
Heaters as laid out: a on the lower lane at side A, b on the upper lane at side B, phi on the short arm.
Edge states: 'keep' = MZI bar (CW -> CW), 'flip' = MZI cross (CW -> CCW). Anti-resonant loop needs a + b = 0;
in 'keep' edges b = -a = flux knob."""
import json, os
import numpy as np
C0 = 299792458.0; F0 = C0/1550e-9; NG = 2.0
net = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../layout/out/netlist_n1.json'), encoding='utf-8'))
RID = {r['id']: i for i, r in enumerate(net['rings'])}
EDGES = []
for e in net['edges']:
    for w in e['waveguides']:                         # lane/end map used below must match the layout
        up = w['lane'] == 'upper_long'
        assert w['a']['bus_end'] == ('end1' if up else 'end2') and w['b']['bus_end'] == ('end2' if up else 'end1')
        assert (w['a']['phase_link']['heater'] is None) == up and (w['b']['phase_link']['heater'] is None) != up
    EDGES.append((RID[e['ring_a']['ring_id']], RID[e['ring_b']['ring_id']], 925.670035e-6, 425.670035e-6))
IN, OUT = RID['R0'], RID['R5']                        # IN02 and the opposite ring (OUT02)

def edge(df, flip, a, b, dphi, ds, loss_dB):
    """2x2 lane transfer T (A -> B), shape (nf,2,2); phases are referred to the design point at df = 0."""
    k = 2*np.pi*NG/C0*df
    th = np.pi/4 + ds                                 # coupler angle, ds = splitting error
    c = np.array([[np.cos(th), 1j*np.sin(th)], [1j*np.sin(th), np.cos(th)]])
    phi = (0 if flip else np.pi) + dphi
    arm = np.zeros((df.size, 2, 2), complex)
    arm[:, 0, 0] = np.exp(1j*k*925.670035e-6); arm[:, 1, 1] = np.exp(1j*(k*425.670035e-6 + phi))
    return 10**(-loss_dB/20)*np.diag([np.exp(1j*b), 1]) @ c @ arm @ c @ np.diag([1, np.exp(1j*a)])

X = np.array([[0, 1], [1, 0]], complex)
def edge_block(T):
    """contribution of one edge to d[cwA,ccwA,cwB,ccwB]/dt divided by kappa_e."""
    Tt = np.swapaxes(T, 1, 2); R = Tt @ X @ T
    PA = X; PB = np.eye(2)                            # s_A = [ccw_A, cw_A], s_B = [cw_B, ccw_B]
    G = np.linalg.inv(np.eye(2) - R @ X)
    Aa, Ab = -G @ R @ PA, -G @ Tt @ PB                # wA_in = Aa mA + Ab mB
    Ba, Bb = T @ (X @ Aa - PA), T @ X @ Ab            # wB_in
    out = np.zeros((T.shape[0], 4, 4), complex)
    out[:, :2, :2], out[:, :2, 2:] = Aa, Ab           # cwA <- upper, ccwA <- lower
    out[:, 2:, :2], out[:, 2:, 2:] = X @ Ba, X @ Bb   # cwB <- lower, ccwB <- upper
    return out

def spectrum(df, flips, flux, Qi=1e7, Qe=1e6, ro=1.0, rng=None, sd=0., beta=0., sab=0., sphi=0., sds=0., loss=0.1, flux_edge=2, alpha0=None):
    """transmission to the two output lanes, shape (nflux, nf, 2): [O1 (CCW), O2 (CW)], input CW at R0.
    sd, beta in units of kappa_e, kappa_i; sab, sphi phase errors [rad]; sds coupler angle error."""
    ki, ke = F0/Qi, F0/Qe; ko = ro*ke; tp = 2*np.pi
    r = rng if rng is not None else np.random.default_rng(0)
    z = r.normal(size=(6, 5)); ph = r.uniform(0, tp, 6)
    M0 = np.zeros((df.size, 12, 12), complex)
    for n in range(6):
        for m, s in ((0, 1), (1, -1)):
            M0[:, 2*n+m, 2*n+m] += 1j*(df - sd*ke*z[n, 0]) - (ki + ko)/2 - ke
        bb = beta*ki*np.exp(1j*ph[n]); M0[:, 2*n, 2*n+1] += 1j*bb; M0[:, 2*n+1, 2*n] += 1j*np.conj(bb)
    def add(M, j, b):
        A, B = EDGES[j][:2]; f = j in flips
        T = edge(df, f, -b + sab*z[j, 1], b + sab*z[j, 2], sphi*z[j, 3], sds*z[j, 4], loss)
        ix = [2*A, 2*A+1, 2*B, 2*B+1]; M[np.ix_(range(df.size), ix, ix)] += ke*edge_block(T)
    for j in range(6):
        if j != flux_edge: add(M0, j, 0 if alpha0 is None or j in flips else alpha0[j])
    rhs = np.zeros(12, complex); rhs[2*IN] = -np.sqrt(ko)
    res = []
    for fl in np.atleast_1d(flux):
        M = M0.copy(); add(M, flux_edge, fl)
        s = np.linalg.solve(M, np.broadcast_to(rhs[:, None], (df.size, 12, 1)))[..., 0]
        res.append(np.abs(np.sqrt(ko)*s[:, [2*OUT+1, 2*OUT]])**2)
    return np.array(res)

def sens(P):
    """largest flux-induced change of the total output spectrum, normalised (0 = insensitive)."""
    S = P.sum(-1); d = np.abs(S[:, None] - S[None]).sum(-1); n = (S[:, None] + S[None]).sum(-1)
    return (d/n).max()
