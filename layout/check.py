"""Regenerate GDS/PNG outputs and audit the actual exported GDS polygons."""

import argparse
import sys
from collections import Counter
from math import dist, sqrt
from pathlib import Path

import gdsfactory as gf
import numpy as np
from klayout import db
from matplotlib import use
from shapely import STRtree
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from layout.lattice import build_honeycomb
from layout.netlist import LAYOUT_REVISION, build_netlist, validate_ring_ports
from layout.unit_cell import DEFAULT_PULLEY_GAP, DEFAULT_RING_RADIUS, DEFAULT_WIDTH, axes, build_pulley_ring, build_unit_cell, place

use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import PathPatch, Patch
from matplotlib.path import Path as PlotPath


OUT = Path(__file__).resolve().parent / "out"
MIN_GAP = 0.3
GAP_TOLERANCE = 0.005
COLORS = {"wg": "#174e69", "heater": "#bd6228", "phase": "#9333aa", "floorplan": "#6d7a86"}


def export_gds(design, path):
    design.finish().write_gds(path)


def load_polygons(design, path, errors):
    """Recover the exact per-piece regions after GDS quantization and polygon fracture."""
    gds = db.Layout()
    gds.read(str(path))
    top_cells = gds.top_cells()
    if len(top_cells) != 1 or top_cells[0].name != design.component.name:
        raise ValueError(f"{path.name}: unexpected GDS top-level cells")
    top = top_cells[0]
    instances = {instance.cell.name: instance for instance in top.each_inst()}
    expected = {name for name, _, _ in design.pieces.values()}
    if set(instances) != expected or len(list(top.each_inst())) != len(expected):
        errors.append("GDS hierarchy has missing, repeated, or unexpected piece instances")
    allowed = {gds.find_layer(*layer) for _, _, layer in design.pieces.values()}
    if any(not top.shapes(layer).is_empty() for layer in allowed if layer is not None):
        errors.append("Unexpected device geometry directly in GDS top cell")

    def coordinates(points):
        return [(point.x * gds.dbu, point.y * gds.dbu) for point in points]

    polygons = {}
    for key, (name, _, layer) in design.pieces.items():
        instance = instances.get(name)
        layer_index = gds.find_layer(*layer)
        if instance is None or layer_index is None:
            continue
        child = instance.cell
        if any(not child.shapes(other).is_empty() for other in allowed - {layer_index} if other is not None):
            errors.append(f"Unexpected device layer in piece {key}")
        region = db.Region(child.shapes(layer_index))
        region.transform(instance.cplx_trans)
        regions = list(region.each_merged())
        if len(regions) != 1:
            errors.append(f"{key}: expected a single connected region, found {len(regions)}")
        parts = [
            Polygon(coordinates(poly.each_point_hull()),
                    [coordinates(poly.each_point_hole(i)) for i in range(poly.holes())])
            for poly in regions
        ]
        if parts and all(part.is_valid and part.area > 0.0 for part in parts):
            polygons[key] = unary_union(parts)
        else:
            errors.append(f"{key}: empty or invalid polygon on layer {layer}")
    for key in design.pieces.keys() - polygons.keys():
        errors.append(f"Missing usable GDS polygon for {key}")
    return polygons, gds.dbu


def check_ports(design, polygons, tolerance, errors):
    usage = Counter()
    junctions = {}
    for first, second in design.joins:
        usage.update((first, second))
        delta = abs((first.angle - second.angle) % 360 - 180)
        if dist(first.center, second.center) > tolerance or delta > 1e-5 or abs(first.width - second.width) > tolerance:
            errors.append(f"Misaligned intended connection {first.piece}/{second.piece}")
        junctions[frozenset((first.piece, second.piece))] = first
    for name, (end, _) in design.interfaces.items():
        usage[end] += 1
        port = design.component.ports[name]
        if dist(tuple(port.center), end.center) > tolerance or abs(port.width - end.width) > tolerance:
            errors.append(f"Top port {name} differs from its trace endpoint")
    if {port.name for port in design.component.ports} != set(design.interfaces):
        errors.append("Gdsfactory top port names differ from declared interfaces")
    for key, endpoints in design.ends.items():
        for end in endpoints:
            if usage[end] != 1:
                errors.append(f"{key} port {end.index}: expected one connection or exposure, found {usage[end]}")
            if key in polygons:
                distance = polygons[key].boundary.distance(Point(end.center))
                if distance > tolerance:
                    errors.append(f"{key} port {end.index}: {distance:.4g} um from exported polygon boundary")
    return junctions


def check_spacing(design, polygons, junctions, tolerance, errors):
    wg_keys = [key for key, (_, _, layer) in design.pieces.items()
               if layer == design.wg_layer and key in polygons]
    shapes = [polygons[key] for key in wg_keys]
    exceptions = {frozenset(coupling.pieces): coupling for coupling in design.couplings}
    tree = STRtree(shapes)
    seen = set()
    minima = []
    # 10 um also includes the nominal nearest adjacent uncoupled waveguides.
    first_ids, second_ids = tree.query(shapes, predicate="dwithin", distance=10.0)
    for first_id, second_id in zip(first_ids, second_ids):
        if first_id >= second_id:
            continue
        a, b = wg_keys[first_id], wg_keys[second_id]
        first, second = shapes[first_id], shapes[second_id]
        pair = frozenset((a, b))
        seen.add(pair)
        distance = first.distance(second)
        if pair in junctions:
            end = junctions[pair]
            seam = first.intersection(second)
            near = Point(end.center).buffer(end.width / 2 + tolerance)
            if seam.length < end.width - 2 * tolerance or seam.area > tolerance * end.width:
                errors.append(f"{a}/{b}: GDS seam is open or overlaps beyond grid tolerance")
            if not near.covers(seam):
                errors.append(f"{a}/{b}: GDS contact outside the expected port seam")
            outside = Point(end.center).buffer(1.5 * end.width + MIN_GAP)
            if min(first.difference(outside).distance(second), second.difference(outside).distance(first)) < MIN_GAP:
                errors.append(f"{a}/{b}: insufficient spacing outside the port seam")
            continue
        if distance == 0:
            errors.append(f"{a}/{b}: unintended WG contact or overlap ({first.intersection(second).area:.6f} um^2)")
            continue
        if pair in exceptions:
            coupling = exceptions[pair]
            windows = [Polygon(place(((x0, y0), (x1, y0), (x1, y1), (x0, y1)), center, angle))
                       for center, angle, x0, y0, x1, y1 in coupling.windows]
            for station, window in enumerate(windows, start=1):
                gap = first.intersection(window).distance(second.intersection(window))
                if not np.isfinite(gap) or abs(gap - coupling.gap) > GAP_TOLERANCE:
                    errors.append(f"{a}/{b}: station {station} gap {gap:.4f} um, expected {coupling.gap:.4f} um")
            if distance < MIN_GAP:
                exempt = unary_union(windows)
                outside = min(first.difference(exempt).distance(second), second.difference(exempt).distance(first))
                if outside < MIN_GAP:
                    errors.append(f"{a}/{b}: {outside:.4f} um spacing outside the coupling windows")
            continue
        minima.append(distance)
        if distance < MIN_GAP:
            errors.append(f"{a}/{b}: {distance:.4f} um < {MIN_GAP:.3f} um")
    for pair in (junctions.keys() | exceptions.keys()) - seen:
        if pair <= polygons.keys():
            errors.append(f"{'/'.join(sorted(pair))}: intended interacting regions are too far apart")
    return min(minima, default=10.0)


def check_phase_heaters(design, polygons, tolerance, errors):
    guides = [key for key in polygons if design.pieces[key][2] == design.wg_layer]
    tree = STRtree([polygons[key] for key in guides])
    for heater in design.phase_heaters:
        if heater.metal not in polygons or heater.guide not in polygons:
            continue
        metal = polygons[heater.metal]
        contacts = {guides[index] for index in tree.query(metal, predicate="intersects")}
        if contacts != {heater.guide} or design.pieces[heater.guide][1] != "phase_lane_2":
            errors.append(f"{heater.metal}: phase heater must cover only ring waveguide 2; contacts={sorted(contacts)}")
        expected_width = min(heater.width, design.ends[heater.guide][0].width)
        area = metal.intersection(polygons[heater.guide]).area
        if area < heater.length * expected_width - 2 * tolerance * (heater.length + expected_width):
            errors.append(f"{heater.metal}: phase heater has insufficient coverage of waveguide 2")


def check_design(design, path):
    design.finish()
    errors = []
    try:
        if hasattr(design, "n_layers"):
            audit_count = build_netlist(design)["counts"]["ring_bus_ends"]
        else:
            audit_count = len(validate_ring_ports(design, allow_exposed=True))
    except (ValueError, KeyError, AssertionError) as exc:
        errors.append(f"Ring port / netlist audit: {exc}")
        audit_count = None
    polygons, dbu = load_polygons(design, path, errors)
    tol = 2 * dbu
    junctions = check_ports(design, polygons, tol, errors)
    min_gap = check_spacing(design, polygons, junctions, tol, errors)
    check_phase_heaters(design, polygons, tol, errors)
    count = Counter(design.pieces[key][1] for key in polygons)
    interfaces = Counter(role for _, role in design.interfaces.values())
    edge_mzis = count["edge_mzi_heater"]
    input_mzis = count["input_mzi_heater"]
    mzi_count = edge_mzis + input_mzis
    phase_count = count["phase_heater"]
    heaters = count["ring_heater"] + mzi_count + phase_count
    terminations = count["input_termination"] + count["boundary_termination"]
    if count["pulley"] != 3 * count["ring"] or count["ring_heater"] != count["ring"]:
        errors.append("Expected three pulleys and one heater per ring")
    if count["mzi_lane"] != 2 * mzi_count or mzi_count != len(design.delay_lengths):
        errors.append("Expected two waveguide lanes and one heater per MZI")
    if input_mzis != interfaces["input"] or input_mzis != count["input_termination"]:
        errors.append("Expected one input MZI and one spare-input termination per single-waveguide input")
    if phase_count != 2 * edge_mzis + input_mzis or phase_count != len(design.phase_heaters):
        errors.append("Expected one phase heater per MZI-to-ring link")
    if count["phase_lane_1"] != phase_count or count["phase_lane_2"] != phase_count:
        errors.append("Expected two distinct phase-section waveguides per phase heater")
    info = design.component.info.model_dump()
    edges = info.get("lattice_edges")
    if edges is not None and edge_mzis != edges:
        errors.append("GDS edge MZI count differs from the number of honeycomb edges")
    for key, (actual, target) in design.delay_lengths.items():
        if abs(actual - target) > 1e-6:
            errors.append(f"{key}: computed arm length difference {actual:.6f} um differs from {target:.6f} um")
    bounds = np.asarray([polygon.bounds for polygon in polygons.values()])
    x0, y0 = np.min(bounds[:, :2], axis=0)
    x1, y1 = np.max(bounds[:, 2:], axis=0)
    if "DIE" in polygons:
        chip = polygons["DIE"]
        x0, y0, x1, y1 = chip.bounds
        for key, polygon in polygons.items():
            if key != "DIE" and not chip.buffer(tol).covers(polygon):
                errors.append(f"{key}: extends outside the chip")
        for name, (end, role) in design.interfaces.items():
            expected_x, expected_angle = (x0, 180) if role == "input" else (x1, 0)
            if abs(end.center[0] - expected_x) > tol or abs((end.angle - expected_angle + 180) % 360 - 180) > 1e-5:
                errors.append(f"{name}: does not face the designated chip facet")
        if count["input_facing"] != interfaces["input"] or count["output_facing"] != interfaces["output"]:
            errors.append("Facet route counts differ from I/O port counts")
        output_pairs = {}
        for name, (end, role) in design.interfaces.items():
            if role == "output":
                pair, _, lane = name.rpartition("_")
                output_pairs.setdefault(pair, set()).add(lane)
        if any(lanes != {"O1", "O2"} for lanes in output_pairs.values()):
            errors.append("Each output ring port must have both O1 and O2 at the facet")
        if 4 * edge_mzis + 2 * input_mzis + count["boundary_termination"] + interfaces["output"] != 6 * count["ring"]:
            errors.append("Ring waveguide endpoints do not balance with MZIs, I/O and terminations")
    scope = "chip bbox" if "DIE" in polygons else "device bbox"
    gap_text = f"{min_gap:.4f}" if min_gap < 10 else ">=10"
    lines = [
        f"{path.stem}: {'FAIL' if errors else 'PASS'}",
        f"  Rings={count['ring']}, MZIs={mzi_count} (edge={edge_mzis}, input={input_mzis}), "
        f"inputs={interfaces['input']}, outputs={interfaces['output']}",
        f"  Heaters={heaters} (ring={count['ring_heater']}, MZI-arm={mzi_count}, relative-phase={phase_count}), "
        f"estimated DC pads={heaters + 1} (includes common ground)",
        f"  Waveguide terminations={terminations} (input spare={count['input_termination']}, "
        f"unused boundary={count['boundary_termination']}), exposed component ports={interfaces['external']}, "
        f"WG seams={len(junctions)}",
        f"  {scope}={x1 - x0:.3f} x {y1 - y0:.3f} um",
        f"  Minimum unrelated-waveguide gap={gap_text} um; intended coupling interfaces={len(design.couplings)}",
    ]
    if "pitch_um" in info:
        lines.insert(4, f"  Pitch={info['pitch_um']:.3f} um, axial geometry minimum={info['minimum_pitch_um']:.3f} um, "
                        f"dL={info['mzi_delay_um']:g} um, smallest routing bend R={info['bend_radius_um']:g} um")
    if audit_count is not None:
        lines.append(f"  Ring port audit: {audit_count // 2} pulleys, {audit_count} distinct bus ends used once, CW/CCW verified")
    lines.extend(f"  ERROR: {error}" for error in errors)
    return lines, errors, polygons


def _patch(ax, polygon, color, *, stroke=0.0, alpha=1.0):
    loops = [polygon.exterior, *polygon.interiors]
    path = PlotPath.make_compound_path(*(PlotPath(np.asarray(loop.coords), closed=True) for loop in loops))
    ax.add_patch(PathPatch(path, fc=color, ec=color if stroke else "none", lw=stroke, alpha=alpha))


def preview(design, polygons, path, *, zoom=False):
    fig, ax = plt.subplots(figsize=(7, 6) if zoom else (11, 8), layout="constrained")
    ax.set_aspect("equal", "box")
    ax.set_facecolor("#f8fafc")
    is_lattice = "DIE" in polygons
    layers = ("floorplan", "wg", "heater") if is_lattice else ("floorplan", "heater", "wg")
    for kind in layers:
        for key, polygon in polygons.items():
            _, role, layer = design.pieces[key]
            if kind == "floorplan" and role == "floorplan" and not zoom:
                ax.plot(*polygon.exterior.xy, color=COLORS[kind], linewidth=0.7)
            elif kind == "heater" and layer == design.heater_layer and not zoom:
                color = COLORS["phase"] if role == "phase_heater" else COLORS[kind]
                _patch(ax, polygon, color, stroke=0.25 if is_lattice else 0,
                       alpha=0.72 if is_lattice else 1.0)
            elif kind == "wg" and layer == design.wg_layer:
                _patch(ax, polygon, COLORS[kind], stroke=0.2 if is_lattice else 0)
    if zoom:
        edge = -(DEFAULT_RING_RADIUS + DEFAULT_WIDTH / 2)
        bus_edge = edge - DEFAULT_PULLEY_GAP
        ax.annotate("", xy=(edge, 0), xytext=(bus_edge, 0),
                    arrowprops={"arrowstyle": "<->", "color": "#aa361c", "shrinkA": 0, "shrinkB": 0, "mutation_scale": 6})
        ax.annotate("0.50 µm", xy=((edge + bus_edge) / 2, 0), xytext=(edge - 10, 3),
                    ha="left", va="center", fontsize=11, color="#aa361c",
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9},
                    arrowprops={"arrowstyle": "-", "color": "#aa361c"})
        bus_radius = DEFAULT_RING_RADIUS + DEFAULT_WIDTH + DEFAULT_PULLEY_GAP
        ax.annotate("Bus", xy=(-sqrt(bus_radius ** 2 - 8 ** 2), 8), xytext=(edge - 10, 13),
                    fontsize=9, color=COLORS["wg"], arrowprops={"arrowstyle": "-", "color": COLORS["wg"]})
        ax.annotate("Ring", xy=(-sqrt(DEFAULT_RING_RADIUS ** 2 - 12 ** 2), -12), xytext=(edge + 4, -17),
                    fontsize=9, color=COLORS["wg"], arrowprops={"arrowstyle": "-", "color": COLORS["wg"]})
        ax.set(xlim=(edge - 13, edge + 9), ylim=(-25, 25), title="W pulley coupling gap")
    else:
        ax.autoscale_view()
        ax.margins(x=0.055, y=0.04)
        for name, (end, _) in design.interfaces.items():
            forward, left = axes(end.angle)
            lane = 1 if name.endswith("1") else -1
            offset = (4 * forward if is_lattice else 10 * forward + 7 * lane * left)
            ax.annotate(name, end.center, offset, textcoords="offset points",
                        ha="left" if forward[0] > 0 else "right", va="center",
                        fontsize=6 if is_lattice else 8, color="#0d344a", annotation_clip=False)
        title = {"pulley_ring": "Three-port pulley microring", "unit_cell": "Asymmetric MZI and pulley microring"}
        info = design.component.info.model_dump()
        lattice_title = (f"Honeycomb lattice · {info['faces']} hexagons · $\\Delta L$ {info['mzi_delay_um']:g} µm"
                         if is_lattice else "Component")
        ax.set_title(title.get(path.stem, lattice_title), pad=11)
        legend = [Patch(color=COLORS["wg"], label=f"Waveguide {design.wg_layer}"),
                  Patch(color=COLORS["heater"], label=f"Ring / arm heaters {design.heater_layer}")]
        if design.phase_heaters:
            legend.append(Patch(color=COLORS["phase"], label=f"Relative-phase heaters {design.heater_layer}"))
        ax.legend(handles=legend, loc="upper right", framealpha=0.93, fontsize=8)
    ax.set_xlabel("x (µm)")
    ax.set_ylabel("y (µm)")
    fig.savefig(path, dpi=240, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Check existing default GDS files without rewriting them")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    builders = (
        build_pulley_ring, build_unit_cell, lambda: build_honeycomb(1), lambda: build_honeycomb(3),
    )
    report = [
        f"Layout {LAYOUT_REVISION} verification | gdsfactory {gf.__version__}",
        f"Minimum WG edge spacing {MIN_GAP:.3f} um outside intended coupling windows.",
        "Checks use exported GDS regions and the declared port graph; optical response and foundry rules are outside scope.",
        "",
    ]
    n_errors = 0
    for build in builders:
        try:
            design = build()
            path = OUT / f"{design.component.name}.gds"
            if not args.check_only:
                export_gds(design, path)
            lines, errors, polygons = check_design(design, path)
            report.extend([*lines, ""])
            n_errors += len(errors)
            if not args.check_only and polygons:
                preview(design, polygons, path.with_suffix(".png"))
                if design.component.name == "pulley_ring":
                    preview(design, polygons, OUT / "pulley_gap_zoom.png", zoom=True)
        except (OSError, ValueError, RuntimeError, AssertionError) as exc:
            report.extend([f"ERROR: {build.__name__}: {exc}", ""])
            n_errors += 1
    report.append(f"TOTAL ERRORS: {n_errors}")
    result = "\n".join(report) + "\n"
    (OUT / "check_report.txt").write_text(result, encoding="utf-8")
    print(result, end="")
    return int(n_errors > 0)


if __name__ == "__main__":
    raise SystemExit(main())
