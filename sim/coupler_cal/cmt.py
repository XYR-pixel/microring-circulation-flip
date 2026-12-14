"""Couplers of layout v2 from the FDE data: directional coupler (DC) split and ring Qe, by integrating the local coupling along the drawn centre lines.
kappa(g) = pi*dn(g)/lambda, log dn interpolated in g. Ring: single pass, weak coupling, phase mismatch from the two path lengths."""
import json, os, numpy as np
from math import acos, cos, pi, radians, sin
from scipy.optimize import brentq
here = os.path.dirname(os.path.abspath(__file__)); D = json.load(open(here + '/data/modes.json')); lam = 1.55; w = 1.
def kap(h):
    g = np.array([float(x) for x in D[h]['dn']]); d = np.array([a - b for a, b in D[h]['dn'].values()]); c = np.polyfit(g, np.log(d), 3)
    return lambda x: np.where(x < 2.4, np.exp(np.polyval(c, np.minimum(x, 2.4))), 0)*pi/lam
def dc_angle(h, L, gap=.5, R=30., pitch=8.):
    """coupling angle theta of one DC with both S-bends; cross power = sin(theta)^2"""
    k = kap(h); s = np.linspace(0, 14, 4001); g = gap + 2*R*(1 - np.cos(s/R)); return float(k(gap)*L + 2*np.trapezoid(k(g), s))
def pulley(h, gap=.5, theta=20., Rr=50., Rb=30., dn_bus=0., parts=False):
    """K = single-pass power coupling ring-bus"""
    k = kap(h); rb = Rr + w + gap; ha = radians(theta/2); nr, nb, n3 = (D[h]['neff'] + D[h]['bend'][r] - D[h]['neff'] for r in ('50.0', '51.5', '30.0')); nb += dn_bus; n3 += dn_bus
    s1 = np.linspace(0, rb*ha, 1501); s2 = np.linspace(0, 12, 3001)[1:]                   # half of the symmetric structure: arc, then bend away (opposite curvature)
    a = s2/Rb; e = np.array([cos(ha), sin(ha)]); t = np.array([-sin(ha), cos(ha)]); c = e*(rb + Rb)
    p2 = c - Rb*(np.cos(a)[:, None]*e - np.sin(a)[:, None]*t); 
    # pair each bus point with the ring point seen along the normal of the bisector of the two directions (a radial pairing gives a wrong phase once they diverge)
    hb = pi/2 + ha - a; th = np.arctan2(p2[:, 1], p2[:, 0])
    def F(x): return (p2[:, 0] - Rr*np.cos(x))*(np.cos(hb) - np.sin(x)) + (p2[:, 1] - Rr*np.sin(x))*(np.sin(hb) + np.cos(x))
    for _ in range(30): th = th - F(th)/((F(th + 1e-6) - F(th - 1e-6))/2e-6)
    assert np.abs(F(th)).max() < 1e-9
    g2 = np.hypot(p2[:, 0] - Rr*np.cos(th), p2[:, 1] - Rr*np.sin(th)) - w; s = np.r_[s1, s1[-1] + s2]; g = np.r_[np.full(s1.size, gap), g2]; th = np.r_[s1/rb, th]
    ph = 2*pi/lam*(np.r_[nb*s1, nb*s1[-1] + n3*s2] - nr*Rr*th); f = k(g)*np.cos(ph)         # symmetric about the middle
    return float((2*np.trapezoid(f, s))**2)
def Qe(h, K): return 2*pi*D[h]['ng']*2*pi*50/(lam*K)
if __name__ == '__main__':
    out = {}
    for h in D:
        th = dc_angle(h, 35.); C = sin(th)**2; L50 = brentq(lambda L: dc_angle(h, L) - pi/4, 5, 120); K = pulley(h)
        out[h] = dict(neff=D[h]['neff'], ng=D[h]['ng'], theta35=th, cross35=C, L50=L50, flip_leak=(1 - 2*C)**2, K=K, Qe=Qe(h, K), n_TE=D[h]['n_TE'])
        print(f'h={h}: neff {D[h]["neff"]:.4f} ng {D[h]["ng"]:.3f} | DC 35 um: cross {C:.3f}, MZI flip: wanted {1-(1-2*C)**2:.3f} leak {(1-2*C)**2:.3f}; 50:50 needs {L50:.1f} um | pulley K {K:.4f} Qe {Qe(h,K):.2e}')
    h = '0.8'; print('\nDC tolerance at h=0.8, cross power:', {f'L={L},gap={g}': round(sin(dc_angle(h, L, g))**2, 3) for L in (35, round(out[h]['L50'])) for g in (.45, .5, .55)})
    print('pulley h=0.8, Qe against gap and angle'); 
    for g in (.4, .5, .6, .7, .8, .9, 1.0): print(f'  gap {g}:', {t: f'{Qe(h, pulley(h, g, t)):.2e}' for t in (2, 5, 10, 15, 20, 25, 30, 35)})
    json.dump(out, open(here + '/data/cmt.json', 'w'), indent=1)
