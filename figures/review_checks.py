"""Checks made while reviewing the draft: (1) when does a link send light back into the same ring; (2) backscattering as large as kappa_i; (3) S against Qi; (4) residual S against Qe."""
import os, sys; here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here + '/../sim/flip_vs_cut')
import model as m, numpy as np, itertools; from model import F0
m.hf.NG = 2.148; C0 = 299792458.; TH = np.arcsin(np.sqrt(.5017)); L1, L2 = m.L1, m.L2
def edge(df, flip, a, b, dphi, ds, loss, th0=TH):
    k = 2*np.pi*2.148/C0*df; th = th0 + ds; c = np.array([[np.cos(th), 1j*np.sin(th)], [1j*np.sin(th), np.cos(th)]]); arm = np.zeros((df.size, 2, 2), complex)
    arm[:, 0, 0] = np.exp(1j*k*L1); arm[:, 1, 1] = np.exp(1j*(k*L2 + (0 if flip else np.pi) + dphi)); return 10**(-loss/20)*np.diag([np.exp(1j*b), 1]) @ c @ arm @ c @ np.diag([1, np.exp(1j*a)])
m.edge = edge; z = np.array([0.]); X = np.array([[0, 1], [1, 0]])
print('(1) lossless 50:50 link at resonance. phi, |T11|^2, |T21|^2, unitary error, |A_cw <- A_ccw| return coupling / (kappa_e), |2 T11 T21|, |B_cw <- A_cw|, |B_ccw <- A_cw|')
for p in np.linspace(0, np.pi, 7):
    T = edge(z, True, 0, 0, p, 0, 0., np.pi/4)[0]; B = m.edge_block(T[None])[0]; R = T.T @ X @ T
    print(f'  {p:.3f}', *(f'{v:.4f}' for v in (abs(T[0, 0])**2, abs(T[1, 0])**2, abs(T.conj().T @ T - np.eye(2)).max(), abs(B[0, 1]), abs(2*T[0, 0]*T[1, 0]), abs(B[2, 0]), abs(B[3, 0]))), ' |R11|', f'{abs(R[0, 0]):.4f}')
f13 = np.linspace(0, 2*np.pi, 13)[:-1]; err = dict(sd=.1, sab=.1, sphi=.1, sds=.05, loss=.2)
def stat(n, Qe, Qi, bs, N, kw): 
    d = np.linspace(-2.2, 2.2, 161)*F0/Qe; r = [m.metrics(m.spectrum(d, 'flip' if n else 'keep', c if n else 0, f13, Qi=Qi, Qe=Qe, ro=1., beta=bs/(F0/Qi), rng=np.random.default_rng(q), **kw), d) for c in itertools.combinations(range(6), n) for q in range(N)]
    return np.array([x['S'] for x in r]), np.array([x['peak'] for x in r])
print('(2) backscattering 193 MHz = kappa_i/2pi at Qi 1e6, all errors, 60 devices')
for n in range(4): S, P = stat(n, 2.2e5, 1e6, F0/1e6, 60, err); print(f'  {n} flips S {S.mean():.3f} [{np.percentile(S, 5):.3f}, {np.percentile(S, 95):.3f}] peak {P.mean():.4f}', flush=True)
print('(3) no disorder, S and peak against Qi')
for Qi in (5e5, 8e5, 1e6, 1e7): print(f'  Qi {Qi:.0e}', *(f'{n} flips S {s[0].mean():.4f} peak {s[1].mean():.4f};' for n in (0, 1) for s in [stat(n, 2.2e5, Qi, 0, 1, {})]))
print('(4) residual one-flip S against Qe', *(f'{Qe:.1e}: {stat(1, Qe, 1e7, 0, 1, {})[0].mean():.4f};' for Qe in (1.1e5, 2.2e5, 4.4e5, 8.8e5)))
