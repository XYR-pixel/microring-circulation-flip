"""Where the light goes at the output maximum of the no-flip hexagon (current layout, no disorder)."""
import re, numpy as _n
src = open('review_checks.py', encoding='utf-8').read().split("z = np.array([0.])")[0]
exec(src.replace('__file__', "'review_checks.py'"))
import numpy as np
cap = {}; solve = np.linalg.solve
def spy(M, r): cap['s'] = solve(M, r); return cap['s']
np.linalg.solve = spy; Qe = 2.2e5; d = np.linspace(-2.2, 2.2, 801)*F0/Qe; ke = F0/Qe
print('e0 (flip/cut middle) and arms:', m.arms(), 'IN, OUT', m.IN, m.OUT)
print('percent of input at the detuning of the output maximum, loop phase 0')
for Qi, loss in ((1e6, .1), (1e7, .1), (1e7, 0.), (1e12, 0.)):
    P = m.spectrum(d, 'keep', 0, np.array([0.]), Qi=Qi, Qe=Qe, ro=1., loss=loss)[0]; i = P.sum(-1).argmax(); s = cap['s'][i, :, 0]; a = ke*np.abs(s)**2
    thr = abs(1 + np.sqrt(ke)*s[2*m.IN])**2; alt = abs(1 - np.sqrt(ke)*s[2*m.IN])**2
    out = a[2*m.OUT:2*m.OUT+2].sum(); oth = sum(a[2*n:2*n+2].sum() for n in range(6) if n not in (m.IN, m.OUT)); back = a[2*m.IN+1]; intr = (F0/Qi)/ke*a.sum()
    t = min(thr, alt) if Qi > 1e11 and abs(min(thr, alt)+out+oth+back-1) < abs(max(thr, alt)+out+oth+back-1) else None
    print(f'Qi {Qi:.0e} edge loss {loss} dB: out R5 {100*out:.2f}, R1-R4 ports {100*oth:.2f}, reflected lane of R0 {100*back:.2f}, through (two signs) {100*thr:.2f}/{100*alt:.2f}, ring intrinsic loss {100*intr:.2f}; sums {100*(out+oth+back+thr+intr):.2f}/{100*(out+oth+back+alt+intr):.2f}')
