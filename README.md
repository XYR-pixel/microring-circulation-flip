# Switching loop interference in a microring hexagon by heater-controlled circulation flips

Simulation code, data and chip layout for the manuscript of the same title. All results are numerical; no device has been fabricated.

Six microring resonators sit at the corners of a hexagon and are joined by asymmetric Mach-Zehnder interferometers (MZIs). A heater sets each MZI to bar ("keep", CW drives CW) or cross ("flip", CW drives CCW). With an even number of flipped edges the two paths around the hexagon interfere; with an odd number they do not.

## Contents
| Folder | Contents |
|---|---|
| `layout/` | Parametric gdsfactory code, GDS files, netlists and design-check report. `lattice_n1`: single hexagon; `lattice_n3`: 24 rings (layout only, not simulated) |
| `sim/coupler_cal/` | Mode-solver and 3D FDTD scripts for the MZI and ring couplers, with all extracted results in `data/` |
| `sim/structure/`, `sim/flip_vs_cut/` | Network model (coupled modes in the rings, exact waves in the MZI edges), and an independent travelling-wave solver |
| `figures/` | Data and scripts for Figs. 2-4 and the supplementary spectra, and the checks quoted in the text |

## Reproducing the results
Python 3.12 with `pip install -r requirements.txt`. No commercial software is needed except for the FDTD and mode-solver runs.

```
cd figures
python fig_data.py ../layout/out/netlist_n1.json   # data.npz and data_summary.txt (Figs. 2-4)
python plot.py                                     # fig2, fig3, fig4
python verify.py                                   # comparison with the travelling-wave solver
python review_checks.py                            # backscattering, Q_i and Q_e dependence
python power_budget.py                             # where the input power goes
python no_side_ports.py                            # hexagon without the external ports of the intermediate rings
python broadband.py                                # spectra from 1540 to 1560 nm
python plot_spectra.py                             # supplementary spectra
cd ../sim/flip_vs_cut
python check.py                                    # solver checks and power conservation (edge lengths of an earlier layout)
```

Coupler simulations need a commercial photonic solver (3D FDTD and eigenmode) with a Python interface. Set `FDTD_API_PATH` to the folder of its Python module and `FDTD_API_MODULE` to the module name, then for example:

```
cd sim/coupler_cal
python fdtd_sim.py dc 44 0.5 0.8 25        # MZI coupler: length (um), gap (um), thickness (um), mesh (nm)
python fdtd_sim.py pulley 20 0.5 0.8 25    # ring coupler: wrap angle (deg), gap, thickness, mesh
python summary.py
```

The solver project files are not included because the scripts rebuild them.

To rebuild and check the layout: `pip install -r layout/requirements.txt`, then `python -m layout.check` and `python -m layout.netlist` from the top folder.

## Conventions
- Field ~ exp(-i omega t); rates are kappa/2pi in Hz; lengths in the netlists are in micrometres.
- The MZI arm difference is one ring circumference, and the two lanes of an edge plus its two pulley buses are six circumferences long, so that one heater setting holds at every ring resonance.
- MZI heater phase 0 is flip (cross), pi is keep (bar).
- Values used in the paper: Q_e = 2.2e5 per coupler, Q_i = 1e6 (assumed), group index 2.148, MZI coupler cross power 50.17 %.
- Disorder and backscattering magnitudes are assumptions, not process data.
