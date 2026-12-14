"""Parametric thick-SiN building blocks. Lengths are in micrometres."""

from dataclasses import dataclass
from math import acos, ceil, cos, degrees, pi, radians, sin

import gdsfactory as gf
import numpy as np
from gdsfactory.gpdk import LAYER, get_generic_pdk
from klayout import db


DEFAULT_WIDTH = 1.0
DEFAULT_RING_RADIUS = 50.0
DEFAULT_PULLEY_GAP = 0.5
DEFAULT_THETA = 20.0
DEFAULT_BEND_RADIUS = 30.0
DEFAULT_PORT_PITCH = 8.0
DEFAULT_DELAY = 314.159  # one ring circumference: the MZI phase repeats at every ring resonance
DEFAULT_DC_GAP = 0.5
DEFAULT_DC_LENGTH = 44.0
DEFAULT_HEATER_WIDTH = 3.0
DEFAULT_HEATER_LENGTH = 140.0
DEFAULT_PHASE_LENGTH = 60.0
DEFAULT_FOLD_BRIDGE = 12.0
DEFAULT_TERMINATION_LENGTH = 80.0
MIN_BEND_RADIUS = 30.0
PHASE_END_CLEARANCE = 4.0
PORT_ANGLES = {"W": 180, "U": 60, "D": 300}
SAMPLE_ANGLE = radians(0.5)


def axes(angle):
    heading = radians(angle)
    return np.array(((cos(heading), sin(heading)), (-sin(heading), cos(heading))))


def place(points, center, angle):
    return np.asarray(points) @ axes(angle) + center


class Trace:
    """Sample an analytic tangent-continuous line/arc centerline."""

    def __init__(self, x=0.0, y=0.0, angle=0.0):
        self.samples = np.array([[x, y, radians(angle)]])
        self.length = 0.0

    @property
    def end(self):
        return self.samples[-1, :2]

    def line(self, length):
        if length < -1e-7:
            raise ValueError(f"Negative straight length ({length:.3f} um); increase available pitch/margin")
        if length > 1e-9:
            x, y, heading = self.samples[-1]
            self.samples = np.vstack((self.samples, (x + length * cos(heading), y + length * sin(heading), heading)))
            self.length += length
        return self

    def arc(self, radius, turn):
        if abs(turn) < 1e-10:
            return self
        x, y, heading = self.samples[-1]
        signed_radius = np.copysign(radius, turn)
        phi = heading + np.linspace(0, turn, ceil(abs(turn) / SAMPLE_ANGLE) + 1)[1:]
        points = np.column_stack((
            x + signed_radius * (np.sin(phi) - sin(heading)),
            y + signed_radius * (cos(heading) - np.cos(phi)),
            phi,
        ))
        self.samples = np.vstack((self.samples, points))
        self.length += radius * abs(turn)
        return self

    def shift(self, delta, radius):
        """Parallel S-bend with a straight between quadrants for large offsets."""
        if abs(delta) < 1e-9:
            return self
        turn = np.copysign(acos(max(0.0, 1 - abs(delta) / (2 * radius))), delta)
        return self.arc(radius, turn).line(max(0.0, abs(delta) - 2 * radius)).arc(radius, -turn)


@dataclass(frozen=True)
class End:
    piece: str
    index: int
    center: tuple[float, float]
    angle: float
    width: float


@dataclass(frozen=True)
class Coupling:
    pieces: tuple[str, str]
    gap: float
    # Each window is specified by an oriented rectangle in local coordinates.
    windows: tuple


@dataclass(frozen=True)
class PhaseHeater:
    metal: str
    guide: str
    length: float
    width: float


@dataclass(frozen=True)
class PulleyGeometry:
    angle: float
    ends: tuple[End, End]  # Named end1, end2 in this order.
    coupling_arc: np.ndarray  # Global XY in the trace's start-to-finish order.

    def assert_circulation(self, ring_center):
        radial = (self.coupling_arc[1:] + self.coupling_arc[:-1]) / 2 - ring_center
        tangent = np.diff(self.coupling_arc, axis=0)
        # The radial/tangent cross product points toward +z for CCW from above.
        cross_z = radial[:, 0] * tangent[:, 1] - radial[:, 1] * tangent[:, 0]
        normalizer = np.linalg.norm(radial, axis=1) * np.linalg.norm(tangent, axis=1)
        assert len(cross_z) and np.all(normalizer > 0), "Degenerate pulley coupling arc"
        assert {end.index for end in self.ends} == {0, 1}, "Pulley ends must span one bus"
        for end, expected_sign in zip(self.ends, (-1, 1)):
            # Light launched at the last endpoint traverses the sampled arc in reverse.
            direction = 1 if end.index == 0 else -1
            assert np.all(expected_sign * direction * cross_z > 0.999 * normalizer), (
                f"{end.piece}: pulley launch is not tangent in the named circulation direction"
            )


@dataclass(frozen=True)
class RingGeometry:
    center: tuple[float, float]
    radius: float
    sublattice: str | None
    ports: dict[str, PulleyGeometry]


@dataclass(frozen=True)
class MziArm:
    ports: tuple[End, End]
    input_coupler_length: float
    arm_length: float
    output_coupler_length: float


@dataclass(frozen=True)
class MziGeometry:
    kind: str
    arms: dict[str, MziArm]
    heated_arm: str
    heater_id: str
    delay: float


def _new_component(name):
    candidate = name
    index = 1
    while gf.kcl.layout.has_cell(candidate):
        index += 1
        candidate = f"{name}_{index}"
    return gf.Component(candidate)


class Layout:
    """gdsfactory component with named physical pieces and explicit port ownership."""

    def __init__(self, name, wg_layer, heater_layer):
        get_generic_pdk().activate()
        self.component = _new_component(name)
        self.wg_layer = gf.get_layer_tuple(wg_layer)
        self.heater_layer = gf.get_layer_tuple(heater_layer)
        self.pieces = {}
        self.ends = {}
        self.interfaces = {}
        self.joins = []
        self.couplings = []
        self.vertices = []
        self.delay_lengths = {}
        self.phase_heaters = []
        self.rings = {}
        self.mzis = {}
        self.trace_lengths = {}

    def _child(self, key, role, layer, points, hole=None):
        # Short, deterministic names preserve piece identity through the GDS round trip.
        name = self.component.name + "_" + key
        if key in self.pieces:
            raise ValueError(f"Duplicate piece: {key}")
        child = _new_component(name)
        if hole is None:
            child.add_polygon(points, layer=layer)
        else:
            polygon = db.DPolygon([db.DPoint(*p) for p in points])
            polygon.insert_hole([db.DPoint(*p) for p in hole])
            region = db.Region(polygon.to_itype(child.kcl.dbu))
            child.add_polygon(region, layer=layer)
        self.component.add_ref(child)
        self.pieces[key] = (child.name, role, layer)
        self.vertices.append(np.vstack((np.min(points, axis=0), np.max(points, axis=0))))

    def trace(self, key, role, geometry, width, center=(0, 0), angle=0, tip=None):
        if isinstance(geometry, Trace):
            samples = geometry.samples
            self.trace_lengths[key] = float(geometry.length)
        else:
            samples = geometry
        points, heading = samples[:, :2], samples[:, 2]
        normals = np.column_stack((-np.sin(heading), np.cos(heading)))
        widths = np.full(len(points), width, dtype=float)
        if tip is not None:
            widths[-1] = tip
        offset = normals * widths[:, None] / 2
        polygon = np.vstack((points + offset, (points - offset)[::-1]))
        self._child(key, role, self.wg_layer, place(polygon, center, angle))
        end_points = place(points[[0, -1]], center, angle)
        first = End(key, 0, tuple(end_points[0]), (degrees(heading[0]) + angle + 180) % 360, width)
        last = End(key, 1, tuple(end_points[1]), (degrees(heading[-1]) + angle) % 360, float(widths[-1]))
        self.ends[key] = (first,) if tip == 0 else (first, last)
        return first, last

    def annulus(self, key, role, layer, center, radius, width):
        angle = np.linspace(0, 2 * pi, 720, endpoint=False)
        radial = np.column_stack((np.cos(angle), np.sin(angle)))
        self._child(key, role, layer, center + radial * (radius + width / 2),
                    center + radial * (radius - width / 2))

    def rectangle(self, key, role, layer, center, angle, x0, y0, x1, y1):
        points = place(((x0, y0), (x1, y0), (x1, y1), (x0, y1)), center, angle)
        self._child(key, role, gf.get_layer_tuple(layer), points)

    def expose(self, name, end, role="external"):
        if name in self.interfaces:
            raise ValueError(f"Duplicate interface: {name}")
        self.component.add_port(name=name, center=end.center, width=end.width,
                                orientation=end.angle, layer=self.wg_layer)
        self.interfaces[name] = (end, role)

    def join(self, first, second):
        self.joins.append((first, second))

    def finish(self):
        roles = [role for _, role, _ in self.pieces.values()]
        self.component.info["rings"] = roles.count("ring")
        self.component.info["mzis"] = len(self.delay_lengths)
        self.component.info["heaters"] = sum(role.endswith("_heater") for role in roles)
        self.component.info["dc_pad_estimate"] = self.component.info["heaters"] + 1
        if self.delay_lengths:
            self.component.info["mzi_delay_um"] = next(iter(self.delay_lengths.values()))[1]
            self.component.info["dc_target_cross_power"] = 0.5
        return self.component


def _validate_ring(ring_radius, ring_width, width, gap, theta_c, bend_radius, port_pitch, heater_width):
    if min(width, ring_width, heater_width) <= 0 or ring_radius <= max(ring_width, heater_width) / 2:
        raise ValueError("Ring and guide widths must be positive and leave an annular opening")
    if gap <= 0 or not 0 < theta_c < 120:
        raise ValueError("Use a positive pulley gap and a coupling angle between 0 and 120 degrees")
    if min(bend_radius, ring_radius + (ring_width + width) / 2 + gap) < MIN_BEND_RADIUS:
        raise ValueError(f"Routing and pulley bend radii must be at least {MIN_BEND_RADIUS:g} um")
    if port_pitch < width + 0.3:
        raise ValueError("Port pitch must leave at least 0.3 um between waveguides")


def _pulley_samples(radius, theta_c, bend_radius, port_pitch):
    half = radians(theta_c / 2)
    x, y = radius * cos(half), radius * sin(half)
    upper = Trace(x, y, 90 + theta_c / 2).arc(bend_radius, -pi / 2 - half)
    upper.shift(port_pitch / 2 - upper.end[1], bend_radius).line(12.0)
    lower = upper.samples[::-1] * (1, -1, -1) + (0, 0, pi)
    coupling = Trace(x, -y, 90 - theta_c / 2).arc(radius, 2 * half)
    samples = np.vstack((lower, coupling.samples[1:], upper.samples[1:]))
    arc = slice(len(lower) - 1, len(lower) + len(coupling.samples) - 1)
    return samples, arc


def pulley_reach(ring_radius, ring_width, width, gap, theta_c, bend_radius, port_pitch):
    bus_radius = ring_radius + (ring_width + width) / 2 + gap
    samples, _ = _pulley_samples(bus_radius, theta_c, bend_radius, port_pitch)
    return float(samples[-1, 0])


def add_ring(layout, key, center, port_angles, *, ring_radius, ring_width, width,
             gap, theta_c, bend_radius, port_pitch, heater_width, sublattice=None):
    _validate_ring(ring_radius, ring_width, width, gap, theta_c, bend_radius, port_pitch, heater_width)
    layout.annulus(key, "ring", layout.wg_layer, center, ring_radius, ring_width)
    layout.annulus(f"{key}h", "ring_heater", layout.heater_layer, center, ring_radius, heater_width)
    bus_radius = ring_radius + (ring_width + width) / 2 + gap
    samples, arc = _pulley_samples(bus_radius, theta_c, bend_radius, port_pitch)
    ports = {}
    pulleys = {}
    guard = radians(theta_c / 2 + 8.0)
    outer = bus_radius + 2 * max(ring_width, width) + 1.0
    window = ((ring_radius - ring_width) * cos(guard), -outer * sin(guard), outer, outer * sin(guard))
    for label, angle in port_angles.items():
        bus_key = f"{key}{label}"
        start, finish = layout.trace(bus_key, "pulley", samples, width, center, angle)
        pulley = PulleyGeometry(angle, (finish, start), place(samples[arc, :2], center, angle))
        pulley.assert_circulation(center)
        pulleys[label] = pulley
        ports[f"{label}1"], ports[f"{label}2"] = pulley.ends
        layout.couplings.append(Coupling((key, bus_key), gap, ((center, angle, *window),)))
    layout.rings[key] = RingGeometry(tuple(center), ring_radius, sublattice, pulleys)
    return ports, samples[-1, 0]


def phase_span(phase_length):
    if phase_length <= 0:
        raise ValueError("Phase-heater length must be positive")
    return phase_length + 2 * PHASE_END_CLEARANCE


def add_phase_link(layout, key, ring_ports, phase_length, heater_width):
    """Extend the two ring ports and heat only ring waveguide 2."""
    span = phase_span(phase_length)
    ends = []
    for i, port in enumerate(ring_ports, start=1):
        trace = Trace(*port.center, port.angle).line(span)
        start, end = layout.trace(f"{key}{i}", f"phase_lane_{i}", trace, port.width)
        layout.join(port, start)
        ends.append(end)
    heated_port = ring_ports[1]
    layout.rectangle(f"{key}h", "phase_heater", layout.heater_layer, heated_port.center, heated_port.angle,
                     PHASE_END_CLEARANCE, -heater_width / 2, span - PHASE_END_CLEARANCE, heater_width / 2)
    layout.phase_heaters.append(PhaseHeater(f"{key}h", ends[1].piece, phase_length, heater_width))
    return ends


def add_termination(layout, key, port, length, role, lead=None):
    if length <= 0:
        raise ValueError("Termination length must be positive")
    trace = Trace(*port.center, port.angle) if lead is None else lead
    trace.line(length)
    start, _ = layout.trace(key, role, trace, port.width, tip=0.0)
    layout.join(port, start)


def _fold_parameters(delay, radius, bridge):
    if delay < 0:
        raise ValueError("dL must be nonnegative")
    limit = 4 * radius * (pi / 2 - 1)
    if delay >= limit:
        turn, rise = pi / 2, (delay - limit) / 2
    else:
        low, high = 0.0, pi / 2
        for _ in range(48):
            mid = (low + high) / 2
            if 4 * radius * (mid - sin(mid)) < delay:
                low = mid
            else:
                high = mid
        turn, rise = (low + high) / 2, 0.0
    footprint = 4 * radius * sin(turn) + bridge
    return turn, rise, footprint


def _coupler_span(width, port_pitch, bend_radius, dc_gap, dc_length):
    if not 0 < dc_gap < port_pitch - width or dc_length <= 0:
        raise ValueError("Use a positive DC length and width + DC gap below the port pitch")
    pull = (port_pitch - width - dc_gap) / 2
    return 2 * Trace().shift(pull, bend_radius).end[0] + dc_length


def minimum_mzi_length(width, port_pitch, bend_radius, dL, dc_gap, dc_length, heater_length, fold_bridge):
    if min(heater_length, fold_bridge) <= 0:
        raise ValueError("Heater length and fold bridge must be positive")
    dc_span = _coupler_span(width, port_pitch, bend_radius, dc_gap, dc_length)
    _, _, footprint = _fold_parameters(dL, bend_radius, fold_bridge)
    return 2 * dc_span + max(footprint + 4.0, heater_length)


def add_mzi(layout, key, center, angle, length, *, width, port_pitch, bend_radius,
            dL, dc_gap, dc_length, heater_width, heater_length, fold_bridge, kind):
    minimum = minimum_mzi_length(width, port_pitch, bend_radius, dL, dc_gap, dc_length, heater_length, fold_bridge)
    if length < minimum - 1e-8:
        raise ValueError(f"MZI requires {minimum:.2f} um between ports, available {length:.2f} um")
    pull = (port_pitch - width - dc_gap) / 2
    dc_span = _coupler_span(width, port_pitch, bend_radius, dc_gap, dc_length)
    arm_span = length - 2 * dc_span
    turn, rise, footprint = _fold_parameters(dL, bend_radius, fold_bridge)

    def coupler(trace, sign):
        trace.shift(-sign * pull, bend_radius).line(dc_length).shift(sign * pull, bend_radius)

    ports = []
    lengths = []
    arms = {}
    heated_arm = "lower_short"
    heater_id = f"{key}h"
    for sign, suffix, arm_name in ((1, "p", "upper_long"), (-1, "m", heated_arm)):
        trace = Trace(y=sign * port_pitch / 2)
        coupler(trace, sign)
        first_length = trace.length
        if sign > 0 and dL > 0:
            lead = (arm_span - footprint) / 2
            trace.line(lead).arc(bend_radius, turn).line(rise)
            trace.arc(bend_radius, -turn).line(fold_bridge).arc(bend_radius, -turn)
            trace.line(rise).arc(bend_radius, turn).line(lead)
        else:
            trace.line(arm_span)
        arm_end = trace.length
        coupler(trace, sign)
        lane_ports = layout.trace(f"{key}{suffix}", "mzi_lane", trace, width, center, angle)
        ports.append(lane_ports)
        arms[arm_name] = MziArm(lane_ports, first_length, arm_end - first_length, trace.length - arm_end)
        lengths.append(trace.length)
    layout.delay_lengths[key] = (lengths[0] - lengths[1], dL)
    layout.rectangle(heater_id, f"{kind}_mzi_heater", layout.heater_layer, center, angle,
                     (length - heater_length) / 2, -(port_pitch + heater_width) / 2,
                     (length + heater_length) / 2, -(port_pitch - heater_width) / 2)
    half = (port_pitch + width) / 2 + 0.5
    windows = tuple((center, angle, x0 - 0.5, -half, x0 + dc_span + 0.5, half)
                    for x0 in (0, length - dc_span))
    layout.couplings.append(Coupling((f"{key}p", f"{key}m"), dc_gap, windows))
    layout.mzis[key] = MziGeometry(kind, arms, heated_arm, heater_id, dL)
    return tuple(ports)


def build_pulley_ring(
    ring_radius=DEFAULT_RING_RADIUS, ring_width=DEFAULT_WIDTH, width=DEFAULT_WIDTH,
    gap=DEFAULT_PULLEY_GAP, theta_c=DEFAULT_THETA, bend_radius=DEFAULT_BEND_RADIUS,
    port_pitch=DEFAULT_PORT_PITCH, heater_width=DEFAULT_HEATER_WIDTH,
    wg_layer=LAYER.WG, heater_layer=LAYER.HEATER,
):
    layout = Layout("pulley_ring", wg_layer, heater_layer)
    ports, _ = add_ring(layout, "R0", (0, 0), PORT_ANGLES, ring_radius=ring_radius,
                        ring_width=ring_width, width=width, gap=gap, theta_c=theta_c,
                        bend_radius=bend_radius, port_pitch=port_pitch, heater_width=heater_width)
    for label, end in ports.items():
        layout.expose(label, end)
    return layout


def pulley_ring(
    ring_radius=DEFAULT_RING_RADIUS, ring_width=DEFAULT_WIDTH, width=DEFAULT_WIDTH,
    gap=DEFAULT_PULLEY_GAP, theta_c=DEFAULT_THETA, bend_radius=DEFAULT_BEND_RADIUS,
    port_pitch=DEFAULT_PORT_PITCH, heater_width=DEFAULT_HEATER_WIDTH,
    wg_layer=LAYER.WG, heater_layer=LAYER.HEATER,
) -> gf.Component:
    """One closed ring and three continuous C-shaped buses, with six radial ports."""
    return build_pulley_ring(ring_radius, ring_width, width, gap, theta_c, bend_radius,
                             port_pitch, heater_width, wg_layer, heater_layer).finish()


def build_unit_cell(
    ring_radius=DEFAULT_RING_RADIUS, ring_width=DEFAULT_WIDTH, width=DEFAULT_WIDTH,
    gap=DEFAULT_PULLEY_GAP, theta_c=DEFAULT_THETA, bend_radius=DEFAULT_BEND_RADIUS,
    port_pitch=DEFAULT_PORT_PITCH, dL=DEFAULT_DELAY, dc_gap=DEFAULT_DC_GAP,
    dc_length=DEFAULT_DC_LENGTH, mzi_length=None, heater_width=DEFAULT_HEATER_WIDTH,
    heater_length=DEFAULT_HEATER_LENGTH, fold_bridge=DEFAULT_FOLD_BRIDGE,
    wg_layer=LAYER.WG, heater_layer=LAYER.HEATER,
    phase_length=DEFAULT_PHASE_LENGTH, termination_length=DEFAULT_TERMINATION_LENGTH,
):
    layout = Layout("unit_cell", wg_layer, heater_layer)
    ports, reach = add_ring(layout, "R0", (0, 0), PORT_ANGLES, ring_radius=ring_radius,
                            ring_width=ring_width, width=width, gap=gap, theta_c=theta_c,
                            bend_radius=bend_radius, port_pitch=port_pitch, heater_width=heater_width)
    first, second = add_phase_link(layout, "P0", (ports["W1"], ports["W2"]), phase_length, heater_width)
    if mzi_length is None:
        mzi_length = minimum_mzi_length(width, port_pitch, bend_radius, dL, dc_gap, dc_length, heater_length, fold_bridge)
    plus, minus = add_mzi(layout, "I0", (-reach - phase_span(phase_length) - mzi_length, 0.0), 0, mzi_length,
                          width=width, port_pitch=port_pitch, bend_radius=bend_radius, dL=dL,
                          dc_gap=dc_gap, dc_length=dc_length, heater_width=heater_width,
                          heater_length=heater_length, fold_bridge=fold_bridge, kind="input")
    layout.join(plus[1], second)
    layout.join(minus[1], first)
    layout.expose("IN1", minus[0], "input")
    add_termination(layout, "T0", plus[0], termination_length, "input_termination")
    for label in ("U1", "U2", "D1", "D2"):
        layout.expose(label, ports[label])
    return layout


def unit_cell(
    ring_radius=DEFAULT_RING_RADIUS, ring_width=DEFAULT_WIDTH, width=DEFAULT_WIDTH,
    gap=DEFAULT_PULLEY_GAP, theta_c=DEFAULT_THETA, bend_radius=DEFAULT_BEND_RADIUS,
    port_pitch=DEFAULT_PORT_PITCH, dL=DEFAULT_DELAY, dc_gap=DEFAULT_DC_GAP,
    dc_length=DEFAULT_DC_LENGTH, mzi_length=None, heater_width=DEFAULT_HEATER_WIDTH,
    heater_length=DEFAULT_HEATER_LENGTH, fold_bridge=DEFAULT_FOLD_BRIDGE,
    wg_layer=LAYER.WG, heater_layer=LAYER.HEATER,
    phase_length=DEFAULT_PHASE_LENGTH, termination_length=DEFAULT_TERMINATION_LENGTH,
) -> gf.Component:
    """Single input, terminated spare MZI port, and a heated connection to W2."""
    return build_unit_cell(ring_radius, ring_width, width, gap, theta_c, bend_radius,
                           port_pitch, dL, dc_gap, dc_length, mzi_length, heater_width,
                           heater_length, fold_bridge, wg_layer, heater_layer, phase_length, termination_length).finish()
