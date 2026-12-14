"""3D FDTD of the two couplers with the layout v2 centre lines. usage: fdtd_sim.py dc L gap h dx_nm | pulley theta gap h dx_nm | ringin / ringonly theta gap h dx_nm (uniform mesh: the auto mesh refines at every polygon vertex)
dc: full coupler incl. both S-bends (8 um pitch to 8 um pitch). pulley: 20 deg arc and the 30 um bends until the gap is >2.5 um, then a reverse bend to leave the box
at right angles (this last part is not in the layout but is uncoupled). Power through planes, normalised to the source."""
import sys, os, json, time
import importlib, numpy as np
sys.path.append(os.environ['FDTD_API_PATH']); solver = importlib.import_module(os.environ['FDTD_API_MODULE'])   # Python API of the commercial solver
from modes_sim_idx import n_sin, n_ox
here = os.path.dirname(os.path.abspath(__file__)); um = 1e-6; w = 1.
def path(start, heading, segs, ds=.1):
    """segs: ('l', length) or ('a', R, turn). returns centre line points and headings"""
    P = [np.array(start, float)]; H = [heading]
    for s in segs:
        if s[0] == 'l': P.append(P[-1] + s[1]*np.array([np.cos(H[-1]), np.sin(H[-1])])); H.append(H[-1]); continue
        R = np.copysign(s[1], s[2]); n = max(2, int(np.ceil(s[1]*abs(s[2])/ds))); h0, p0 = H[-1], P[-1]
        for a in np.linspace(0, s[2], n + 1)[1:]: P.append(p0 + R*np.array([np.sin(h0 + a) - np.sin(h0), np.cos(h0) - np.cos(h0 + a)])); H.append(h0 + a)
    return np.array(P), np.array(H)
def poly(P, H):
    n = np.c_[-np.sin(H), np.cos(H)]*w/2; return np.vstack([P + n, (P - n)[::-1]])*um
kind, a1, gap, h, acc = sys.argv[1], *map(float, sys.argv[2:6]); tag = f'{kind}_{a1:g}_g{gap:g}_h{h:g}_a{acc:g}'
shapes, Z = [], h/2 + 1.4
if kind == 'dc':
    pull = (8 - w - gap)/2; R = 30.; t = np.arccos(1 - pull/(2*R)); X = a1/2 + 2*R*np.sin(t)
    for s in (1, -1): shapes.append(poly(*path((-X - 6, s*4.), 0., [('l', 6.), ('a', R, -s*t), ('a', R, s*t), ('l', a1), ('a', R, s*t), ('a', R, -s*t), ('l', 6.)])))
    box = (-X - 2, X + 2, -6.2, 6.2); ax = 'x'; src = (-X - 1, 4.); mons = {'bar': (X + 1, 4., 3.5), 'cross': (X + 1, -4., 3.5), 'back': (-X - 1.5, 4., 3.5), 'back_other': (-X - 1.5, -4., 3.5)}; T = (2*X + 10)*2.3/299.79*1.5
else:
    Rr, Rb = 50., 30.; rb = Rr + w + gap; ha = np.radians(a1/2); turn = np.radians(17.5); up = [('a', Rb, -turn), ('a', Rb, turn - ha), ('l', 8.)]   # ends at heading 90 deg
    P, H = path((rb*np.cos(ha), rb*np.sin(ha)), np.pi/2 + ha, up); A = A0 = np.linspace(-ha, ha, 400); Pa = rb*np.c_[np.cos(A), np.sin(A)]
    PP = np.vstack([P[::-1]*[1, -1], Pa[1:-1], P]); HH = np.r_[np.pi - H[::-1], np.pi/2 + A[1:-1], H]; shapes.append(poly(PP, HH))
    ye = P[-2, 1] + 1.5; xb = P[-1, 0]; xr = np.sqrt(Rr**2 - ye**2)
    box = (xr - 3, max(xb, rb) + 2.5, -ye - 1, ye + 1); ax = 'y'; src = (xb, -ye + .5)
    mid = lambda y: np.sqrt(Rr**2 - y**2); mons = {'bus': (xb, ye, 3.), 'ring': (mid(ye), ye, 3.), 'ring_back': (mid(ye), -ye, 3.), 'bus_back': (xb, -ye, 3.)}; T = (2*ye + 12)*2.3/299.79*1.6
if kind.startswith('ring'):          # launch in the ring guide (16 deg arc each side, then a reverse bend to leave at right angles); 'ringonly' has no bus
    he = np.radians(16.); Q, G = path((Rr*np.cos(he), Rr*np.sin(he)), np.pi/2 + he, [('a', Rr, -he), ('l', 8.)]); A = np.linspace(-he, he, 400)
    QQ = np.vstack([Q[::-1]*[1, -1], Rr*np.c_[np.cos(A), np.sin(A)][1:-1], Q]); GG = np.r_[np.pi - G[::-1], np.pi/2 + A[1:-1], G]
    P, H = path((rb*np.cos(ha), rb*np.sin(ha)), np.pi/2 + ha, [('a', Rb, -turn), ('a', Rb, turn - ha), ('l', 25.)])
    PP = np.vstack([P[::-1]*[1, -1], Pa[1:-1], P]); HH = np.r_[np.pi - H[::-1], np.pi/2 + A0[1:-1], H]
    shapes = [poly(QQ, GG)] + ([poly(PP, HH)] if kind == 'ringin' else [])
    ye = Q[-2, 1] + 1.5; xr, xb = Q[-1, 0], P[-1, 0]; box = (xr - 2.5, max(xb, rb) + 2.5, -ye - 1, ye + 1); src = (xr, -ye + .5)
    mons = {'through': (xr, ye, 3.), 'bus': (xb, ye, 3.), 'ring_back': (xr, -ye, 3.), 'bus_back': (xb, -ye, 3.)}; T = (2*ye + 12)*2.3/299.79*1.6
f = solver.FDTD(hide=True)
f.addrect(name='ox', x=0, y=0, z=0, x_span=400*um, y_span=400*um, z_span=20*um, index=float(n_ox(1.55)))
if kind == 'pulley': f.addring(name='ringwg', x=0, y=0, z=0, z_span=h*um, inner_radius=(Rr - w/2)*um, outer_radius=(Rr + w/2)*um, index=float(n_sin(1.55)))
for i, v in enumerate(shapes): f.addpoly(name=f'wg{i}', x=0, y=0, z=0, z_span=h*um, vertices=v, index=float(n_sin(1.55)))
f.addfdtd(x_min=box[0]*um, x_max=box[1]*um, y_min=box[2]*um, y_max=box[3]*um, z_min=-Z*um, z_max=Z*um); f.set('mesh type', 'uniform'); [f.set(q, acc*1e-9) for q in ('dx', 'dy', 'dz')]; f.set('simulation time', T*1e-12); f.set('auto shutoff min', 1e-6)
f.set('z min bc', 'Symmetric')
f.addmode(); f.set('injection axis', f'{ax}-axis'); f.set('direction', 'Forward'); o = 'y' if ax == 'x' else 'x'
p = dict(zip(('x', 'y'), src)); f.set('x', p['x']*um); f.set('y', p['y']*um); f.set(f'{o} span', 3.4*um); f.set('z', 0); f.set('z span', 2*Z*um); f.set('mode selection', 'fundamental TE mode')
f.set('override global source settings', 1); f.set('wavelength stop', 1.6*um); f.set('wavelength start', 1.5*um); f.setglobalmonitor('use source limits', 1); f.setglobalmonitor('frequency points', 11)
for n, (c1, c2, sp) in mons.items():
    xy = (c1, c2); f.addpower(name=n, monitor_type='2D X-normal' if ax == 'x' else '2D Y-normal', x=xy[0]*um, y=xy[1]*um, z=0, z_span=2*Z*um); f.set(f'{o} span', sp*um)
os.makedirs(here + '/projects', exist_ok=True); f.save(f'{here}/projects/{tag}'); t0 = time.time()
try: f.run('FDTD', 'GPU'); eng = 'GPU'
except Exception as e: print('GPU failed:', str(e)[:500]); sys.exit(1)
lam = 299792458/np.squeeze(f.getdata(next(iter(mons)), 'f'))*1e6; assert abs(lam.min() - 1.5) < 1e-3 and abs(lam.max() - 1.6) < 1e-3, lam; R = {n: np.squeeze(f.transmission(n)).tolist() for n in mons}
json.dump(dict(tag=tag, engine=eng, seconds=time.time() - t0, lam=lam.tolist(), **R), open(f'{here}/data/{tag}.json', 'w'), indent=1)
print(tag, eng, f'{time.time()-t0:.0f}s', 'lam', np.round(lam, 4).tolist()); [print('  ', n, np.round(v, 5).tolist()) for n, v in R.items()]; print('   sum', np.round(np.sum([np.abs(v) for k, v in R.items() if 'back' not in k], 0), 5).tolist()); f.close()
