"""Checks: (1) keep/flip against the original hexagon_full.spectrum; (2) all states against a separate
travelling-wave solver (explicit ring arcs and point couplers); (3) power balance without loss."""
import json, model as m, numpy as np      # model first: it sets the thread limit
from model import F0
C0 = 299792458.; NG = 2.; net = json.load(open(m.SRC+'/layout/out/netlist_n1.json', encoding='utf-8'))
Trt = NG*2*np.pi*50e-6/C0; CW = {'W': 'U', 'U': 'D', 'D': 'W'}; CCW = {b: a for a, b in CW.items()}
def wave(df, state, j, flux, Qi=1e7, Qe=1e6, ro=1., D=0., loss=.1, total=False):
    ids = {}; v = lambda *k: ids.setdefault(k, len(ids)); ki, ke = 2*np.pi*F0/Qi, 2*np.pi*F0/Qe; eq = []
    outs = [(o['ring_id'], o['port'], o['bus_end']) for o in net['outputs']]; inp = [(i['ring']['ring_id'], i['ring']['port']) for i in net['inputs']]
    ext = {q[:2] for q in outs} | set(inp); cut = net['edges'][j] if state in ('remove', 'term') else None
    cutp = {(cut[s]['ring_id'], cut[s]['port']) for s in ('ring_a', 'ring_b')} if cut else set()
    for r in net['rings']:
        i = r['id']; x = D*F0/Qe if state == 'detune' and m.RID[i] == j else 0
        arc = np.exp(1j*2*np.pi*(df - x)*Trt/3 - ki*Trt/6)
        for d in ('CW', 'CCW'):
            for p in 'WUD':
                k = 0. if state == 'remove' and (i, p) in cutp else np.sqrt(ke*Trt*(ro if (i, p) in ext else 1)); t = np.sqrt(1 - k*k)
                a, b = ('end1', 'end2') if d == 'CW' else ('end2', 'end1')
                eq += [(v('ro', i, p, d), v('ri', i, p, d), t), (v('ro', i, p, d), v('in', i, p, a), 1j*k),
                       (v('out', i, p, b), v('in', i, p, a), t), (v('out', i, p, b), v('ri', i, p, d), 1j*k), (v('ri', i, (CW if d == 'CW' else CCW)[p], d), v('ro', i, p, d), arc)]
    fe = m.flux_edge(state, j); K = 2*np.pi*NG*df/C0; bs = np.array([[1, 1j], [1j, 1]])/np.sqrt(2)
    for e, E in enumerate(net['edges']):
        if cut is E: continue
        f = state == 'flip' and e == j; q = flux if e == fe else 0.; w = {x['lane']: x for x in E['waveguides']}
        A, B = ([(w[l][s]['ring_id'], w[l][s]['port'], w[l][s]['bus_end']) for l in ('upper_long', 'lower_short')] for s in 'ab')
        for y in (0, 1):
            for n in (0, 1):
                g = 10**(-loss/20)*np.exp(1j*K*425.670035e-6)*(bs[y, 0]*np.exp(1j*K*500e-6)*bs[0, n] + bs[y, 1]*(1 if f else -1)*bs[1, n])*np.exp(1j*q*((y == 0) - (n == 1)))
                eq += [(v('in', *B[y]), v('out', *A[n]), g), (v('in', *A[n]), v('out', *B[y]), g)]
    M = np.tile(np.eye(len(ids), dtype=complex), (df.size, 1, 1))
    for r, c, g in eq: M[:, r, c] -= g
    rhs = np.zeros((df.size, len(ids), 1), complex); rhs[:, ids['in', 'R0', 'W', 'end1'], 0] = 1
    x = np.linalg.solve(M, rhs)[..., 0]; P = lambda *k: np.abs(x[:, ids[k]])**2
    if total: return sum(P('out', *p, e) for p in ext | (cutp if state == 'term' else set()) for e in ('end1', 'end2'))
    return np.stack([P('out', *q) for q in outs if q[0] == 'R5'], -1)
if __name__ == '__main__':
    fl = np.linspace(0, 2*np.pi, 13)[:-1]; A, B = m.arms(); print('arms (edges, inner rings):', [(p, [m.NAMES[r] for r in q]) for p, q in (A, B)])
    for Qe, ro in ((1e6, 1.), (1e6, .1), (7e4, 1.)):
        d = np.linspace(-2.2, 2.2, 121)*F0/Qe
        for st, x in (('keep', 0), ('flip', 0)):
            fe = m.flux_edge(st, x); a = m.spectrum(d, st, x, fl, Qe=Qe, ro=ro); b = m.hf.spectrum(d, (x,) if st == 'flip' else (), fl, Qe=Qe, ro=ro, flux_edge=fe)
            print(f'original model  Qe={Qe:.0e} ro={ro} {st}: max difference {abs(a-b).max():.1e}')
        cases = [('keep', 0)] + [(s, j) for s in ('flip', 'remove', 'term') for j in range(6)] + [('detune', r) for r in A[1]+B[1]]
        worst = {}; dw = d[::4]; fw = fl[::3]     # the separate solver uses fewer points
        for st, x in cases:
            a = m.spectrum(dw, st, x, fw, Qe=Qe, ro=ro, D=20.); b = np.array([wave(dw, st, x, q, Qe=Qe, ro=ro, D=20.) for q in fw])
            worst[st] = max(worst.get(st, 0), abs(a-b).max()/a.max())
        print(f'travelling-wave solver Qe={Qe:.0e} ro={ro}: largest difference / peak', {k: f'{u:.1e}' for k, u in worst.items()})
        print('  lossless power balance:', {st: f"{abs(wave(d, st, x, .7, Qi=1e16, Qe=Qe, ro=ro, loss=0, D=20., total=True)-1).max():.1e}" for st, x in (('keep', 0), ('flip', 0), ('remove', 0), ('term', 0), ('detune', A[1][0]))})
