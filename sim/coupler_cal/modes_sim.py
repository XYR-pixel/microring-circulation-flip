"""FDE modes of the layout v2 waveguide (1.0 um wide SiN in SiO2, vertical walls). Thickness is NOT fixed by the layout, so it is scanned.
Axes: x in plane (radial), y vertical, propagation z. Writes data/modes.json."""
import sys, json, time, os
import importlib, numpy as np
sys.path.append(os.environ['FDTD_API_PATH']); solver = importlib.import_module(os.environ['FDTD_API_MODULE'])   # Python API of the commercial solver
um = 1e-6; here = os.path.dirname(os.path.abspath(__file__))
def n_sin(l): return np.sqrt(1 + 3.0249*l*l/(l*l - .1353406**2) + 40314*l*l/(l*l - 1239.842**2))            # Luke 2015
def n_ox(l): return np.sqrt(1 + .6961663*l*l/(l*l - .0684043**2) + .4079426*l*l/(l*l - .1162414**2) + .8974794*l*l/(l*l - 9.896161**2))   # Malitson 1965
m = solver.MODE(hide=True)
def solve(h, centers, lam=1.55, w=1., R=0., dx=.025, span=None, pml=False, trials=8):
    """returns list of (neff, TE fraction, loss dB/cm), sorted by neff; R>0: centre of curvature at -x"""
    m.switchtolayout(); m.deleteall()
    X = span or (max(centers) - min(centers) + w + 4.); Y = h + 3.
    m.addrect(name='ox', x=0, y=0, z=0, x_span=3*X*um, y_span=3*Y*um, z_span=um, index=float(n_ox(lam)))
    for i, c in enumerate(centers): m.addrect(name=f'g{i}', x=c*um, y=0, z=0, x_span=w*um, y_span=h*um, z_span=um, index=float(n_sin(lam)))
    m.addfde(solver_type='2D Z normal', x=0, y=0, z=0, x_span=X*um, y_span=Y*um)
    m.set('define x mesh by', 'maximum mesh step'); m.set('define y mesh by', 'maximum mesh step'); m.set('dx', dx*um); m.set('dy', dx*um)
    for b in ('x min bc', 'x max bc', 'y min bc', 'y max bc'): m.set(b, 'PML' if pml else 'Metal')
    m.setanalysis('wavelength', lam*um); m.setanalysis('number of trial modes', trials); m.setanalysis('search', 'near n'); m.setanalysis('use max index', 1)
    m.setanalysis('bent waveguide', 1 if R else 0)
    if R: m.setanalysis('bend radius', R*um); m.setanalysis('bend orientation', 0)
    k = int(m.findmodes()); out = []
    for i in range(1, k + 1):
        d = f'FDE::data::mode{i}'; out.append((float(np.real(np.squeeze(m.getdata(d, 'neff')))), float(np.squeeze(m.getdata(d, 'TE polarization fraction'))), float(np.squeeze(m.getdata(d, 'loss')))/100))
    return sorted(out, key=lambda t: -t[0])
te = lambda r: [a for a in r if a[1] > .5 and a[0] > 1.447]
if __name__ == '__main__':
    res = {}; t0 = time.time()
    for h in (.8, .6, .7, .9):
        r = {}; q = solve(h, [0.]); r['single_all'] = q; r['n_TE'] = len(te(q))
        a, b = te(solve(h, [0.], 1.54))[0][0], te(solve(h, [0.], 1.56))[0][0]; r['neff'] = te(q)[0][0]; r['ng'] = r['neff'] - 1.55*(b - a)/.02
        r['bend'] = {R: te(solve(h, [0.], R=R))[0][0] for R in (30., 50., 51.5)}
        r['dn'] = {}
        for g in (.4, .5, .6, .8, 1., 1.3, 1.6, 2.):
            s = te(solve(h, [-(1 + g)/2, (1 + g)/2], trials=10)); r['dn'][g] = [s[0][0], s[1][0]]
        res[h] = r; print(f'h={h}: TE modes {r["n_TE"]}, neff {r["neff"]:.4f}, ng {r["ng"]:.3f}, all {[(round(x, 4), round(y, 2)) for x, y, _ in q]}')
        print('   bend neff - straight', {R: round(v - r['neff'], 5) for R, v in r['bend'].items()}, ' supermode dn', {g: round(v[0] - v[1], 6) for g, v in r['dn'].items()}, f'{time.time()-t0:.0f}s', flush=True)
        json.dump(res, open(here + '/data/modes.json', 'w'), indent=1)
    for dx in (.05, .025, .0125):
        s = te(solve(.8, [-.75, .75], dx=dx, trials=6)); print(f'mesh {dx}: neff {te(solve(.8, [0.], dx=dx))[0][0]:.5f}, dn(0.5) {s[0][0]-s[1][0]:.6f}', flush=True)
    m.close()
