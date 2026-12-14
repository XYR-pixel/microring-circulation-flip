"""Table of all FDTD runs at 1.55 um and over 1.53-1.57 um, against the integral method. Writes data/summary.json."""
import json, glob, numpy as np, cmt
from math import asin, sin, sqrt
out = []
for p in sorted(glob.glob('data/dc_*.json') + glob.glob('data/pulley_*.json')):
    d = json.load(open(p)); l = np.array(d['lam'])[::-1]; t = d['tag'].split('_'); a, g, h, dx = float(t[1]), float(t[2][1:]), t[3][1:], float(t[4][1:])
    v = lambda k, x=1.55: float(np.interp(x, l, np.array(d[k])[::-1])); A, B = ('cross', 'bar') if t[0] == 'dc' else ('ring', 'bus'); F = lambda x: v(A, x)/(v(A, x) + v(B, x)); C = F(1.55)
    r = dict(kind=t[0], a=a, gap=g, h=h, dx=dx, value=C, v1530=F(1.53), v1570=F(1.57), total=v(A) + v(B), back=v('back' if t[0] == 'dc' else 'ring_back'))
    if t[0] == 'dc': c = sin(cmt.dc_angle(h, a, g))**2; print(f'DC     L={a:g} gap={g} h={h} dx={dx:g}: cross {C:.4f} (1530 {r["v1530"]:.3f}, 1570 {r["v1570"]:.3f}) MZI leak {(1-2*C)**2:.4f} total {r["total"]:.4f} | integral {c:.3f}')
    else: r['Qe'] = cmt.Qe(h, C); c = cmt.pulley(h, g, a); print(f'pulley {a:g} deg gap={g} h={h} dx={dx:g}: K {C:.5f} Qe {r["Qe"]:.3e} (1530 {cmt.Qe(h, r["v1530"]):.2e}, 1570 {cmt.Qe(h, r["v1570"]):.2e}) total {r["total"]:.4f} | integral {c:.5f}')
    r['integral'] = c; out.append(r)
for p in sorted(glob.glob('data/ring*_*_*.json')):
    d = json.load(open(p)); l = np.array(d['lam'])[::-1]; v = lambda k: float(np.interp(1.55, l, np.array(d[k])[::-1])); K = v('bus')/(v('bus') + v('through'))
    print(f"{d['tag']}: launched in the ring, K {K:.5f} Qe {cmt.Qe('0.8', K):.3e}, total {v('bus')+v('through'):.5f}, back {v('ring_back'):.1e}"); out.append(dict(kind=d['tag'], K=K, total=v('bus')+v('through')))
json.dump(out, open('data/summary.json', 'w'), indent=1)
