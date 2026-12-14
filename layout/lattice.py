"""Honeycomb ring/MZI network with edge I/O and boundary tapers."""

from dataclasses import dataclass
from math import ceil, radians, sqrt

import numpy as np
from gdsfactory.gpdk import LAYER

from .unit_cell import (
    DEFAULT_BEND_RADIUS, DEFAULT_DC_GAP, DEFAULT_DC_LENGTH, DEFAULT_DELAY,
    DEFAULT_FOLD_BRIDGE, DEFAULT_HEATER_LENGTH, DEFAULT_HEATER_WIDTH,
    DEFAULT_PHASE_LENGTH, DEFAULT_PORT_PITCH, DEFAULT_TERMINATION_LENGTH,
    DEFAULT_PULLEY_GAP, DEFAULT_RING_RADIUS, DEFAULT_THETA, DEFAULT_WIDTH,
    PORT_ANGLES, End, Layout, Trace, add_mzi, add_phase_link, add_ring, add_termination,
    minimum_mzi_length, phase_span, place, pulley_reach,
)


HEX_VERTICES = ((2, 0), (1, 1), (-1, 1), (-2, 0), (-1, -1), (1, -1))
A_DIRECTIONS = {"W": (2, 0), "U": (-1, 1), "D": (-1, -1)}
B_DIRECTIONS = {"W": (-2, 0), "U": (1, 1), "D": (1, -1)}
A_ANGLES = {"W": 0, "U": 120, "D": 240}
OPPOSITE = {"W": "W", "U": "D", "D": "U"}
PITCH_GRID = 1.0
DEFAULT_PITCH = 786.993  # two lanes + two pulley buses of an edge = six ring circumferences


def honeycomb_graph(n_layers):
    """Use integer coordinates for exact deduplication of shared vertices and edges."""
    if isinstance(n_layers, bool) or not isinstance(n_layers, int) or n_layers < 1:
        raise ValueError("n_layers must be a positive integer")
    radius = n_layers // 2
    vertices, edges = set(), set()
    face_count = 0
    for q in range(-radius, radius + 1):
        for r in range(-radius, radius + 1):
            if max(abs(q), abs(r), abs(q + r)) > radius or (n_layers % 2 == 0 and r == -radius):
                continue
            face_count += 1
            hexagon = [(3 * q + x, q + 2 * r + y) for x, y in HEX_VERTICES]
            vertices.update(hexagon)
            edges.update(frozenset((first, second)) for first, second in zip(hexagon, hexagon[1:] + hexagon[:1]))
    return sorted(vertices), edges, face_count


@dataclass
class FacetRoute:
    start: End
    turn: Trace
    sign: int
    offset: float
    bend_radius: float

    @classmethod
    def from_port(cls, port, sign, bend_radius, lane=0, port_pitch=0.0, io_pitch=0.0):
        horizontal = 0 if sign > 0 else 180
        turn = (horizontal - port.angle + 180) % 360 - 180
        # Output turns are concentric, so the two lanes preserve spacing.
        pair_radius = bend_radius + port_pitch / 2 - np.sign(turn) * lane * port_pitch / 2
        trace = Trace(*port.center, port.angle).line(20.0).arc(pair_radius, radians(turn))
        return cls(port, trace, sign, lane * (io_pitch - port_pitch) / 2, bend_radius)

    def nearest_facet(self, taper_length):
        shift_span = Trace().shift(self.offset, self.bend_radius).end[0]
        return self.turn.end[0] + self.sign * (shift_span + taper_length)

    def draw(self, layout, key, facet_x, taper_length, tip_width):
        straight = self.sign * (facet_x - self.nearest_facet(taper_length))
        self.turn.line(straight).shift(self.offset, self.bend_radius).line(taper_length)
        role = "output" if self.sign > 0 else "input"
        start, facet = layout.trace(key, f"{role}_facing", self.turn, self.start.width, tip=tip_width)
        layout.join(self.start, start)
        return facet


def build_honeycomb(
    n_layers=3, pitch=None, ring_radius=DEFAULT_RING_RADIUS, ring_width=DEFAULT_WIDTH,
    width=DEFAULT_WIDTH, gap=DEFAULT_PULLEY_GAP, theta_c=DEFAULT_THETA,
    bend_radius=DEFAULT_BEND_RADIUS, port_pitch=DEFAULT_PORT_PITCH, dL=DEFAULT_DELAY,
    dc_gap=DEFAULT_DC_GAP, dc_length=DEFAULT_DC_LENGTH, heater_width=DEFAULT_HEATER_WIDTH,
    heater_length=DEFAULT_HEATER_LENGTH, fold_bridge=DEFAULT_FOLD_BRIDGE, io_pitch=127.0, io_margin=25.0,
    io_taper_length=150.0, io_tip_width=0.2, termination_length=DEFAULT_TERMINATION_LENGTH, y_margin=100.0,
    wg_layer=LAYER.WG, heater_layer=LAYER.HEATER, floorplan_layer=LAYER.FLOORPLAN,
    phase_length=DEFAULT_PHASE_LENGTH,
):
    if min(io_taper_length, termination_length) <= 0 or min(io_margin, y_margin) < 0:
        raise ValueError("Taper lengths must be positive and chip margins nonnegative")
    if io_pitch < port_pitch or not 0 < io_tip_width < width:
        raise ValueError("Require I/O pitch >= port pitch and 0 < I/O tip width < waveguide width")
    vertices, edges, face_count = honeycomb_graph(n_layers)
    suffix = "" if dL == DEFAULT_DELAY else f"_dL{dL:g}".replace(".", "p")
    layout = Layout(f"lattice_n{n_layers}{suffix}", wg_layer, heater_layer)
    layout.n_layers = n_layers
    mzi_options = dict(width=width, port_pitch=port_pitch, bend_radius=bend_radius, dL=dL,
                       dc_gap=dc_gap, dc_length=dc_length, heater_width=heater_width,
                       heater_length=heater_length, fold_bridge=fold_bridge)
    mzi_length = minimum_mzi_length(width, port_pitch, bend_radius, dL, dc_gap, dc_length, heater_length, fold_bridge)
    span = phase_span(phase_length)
    reach = pulley_reach(ring_radius, ring_width, width, gap, theta_c, bend_radius, port_pitch)
    minimum_pitch = 2 * (reach + span) + mzi_length
    if pitch is None:
        pitch = max(DEFAULT_PITCH, PITCH_GRID * ceil(minimum_pitch / PITCH_GRID))
    if pitch < minimum_pitch - 1e-8:
        raise ValueError(f"Pitch must be at least {minimum_pitch:.3f} um for the selected ring, phase sections and MZI")
    # The lattice uses edge displacement vectors, while geometry uses micrometres.
    scale = (pitch / 2, sqrt(3) * pitch / 2)
    positions = {vertex: tuple(np.multiply(vertex, scale)) for vertex in vertices}
    ports = {}
    for i, vertex in enumerate(vertices):
        sublattice = "A" if vertex[0] % 3 == 2 else "B"
        angles = A_ANGLES if sublattice == "A" else PORT_ANGLES
        ports[vertex], _ = add_ring(
            layout, f"R{i}", positions[vertex], angles, ring_radius=ring_radius,
            ring_width=ring_width, width=width, gap=gap, theta_c=theta_c,
            bend_radius=bend_radius, port_pitch=port_pitch, heater_width=heater_width, sublattice=sublattice,
        )
    for vertex in vertices:
        if vertex[0] % 3 != 2:
            continue
        for name, (dx, dy) in A_DIRECTIONS.items():
            target = (vertex[0] + dx, vertex[1] + dy)
            if frozenset((vertex, target)) not in edges:
                continue
            angle = A_ANGLES[name]
            edge_id = len(layout.delay_lengths)
            origin = place((reach + span, 0.0), positions[vertex], angle)
            plus, minus = add_mzi(
                layout, f"M{edge_id}", origin, angle, pitch - 2 * (reach + span), **mzi_options, kind="edge",
            )
            peer = OPPOSITE[name]
            a1, a2 = add_phase_link(layout, f"PA{edge_id}", _ring_pair(ports[vertex], name), phase_length, heater_width)
            b1, b2 = add_phase_link(layout, f"PB{edge_id}", _ring_pair(ports[target], peer), phase_length, heater_width)
            layout.join(a1, plus[0])
            layout.join(a2, minus[0])
            layout.join(b2, plus[1])
            layout.join(b1, minus[1])

    max_x = max(abs(x) for x, _ in vertices)
    input_routes, output_pairs = [], []
    boundary_index = 0
    for vertex in vertices:
        directions = A_DIRECTIONS if vertex[0] % 3 == 2 else B_DIRECTIONS
        for name, (dx, dy) in directions.items():
            target = (vertex[0] + dx, vertex[1] + dy)
            if frozenset((vertex, target)) in edges:
                continue
            boundary_index += 1
            side = 1 if dx > 0 else -1
            has_facet = vertex[0] * dx > 0 and abs(vertex[0]) >= max_x / 2
            pair = _ring_pair(ports[vertex], name)
            if has_facet and side < 0:
                key = f"I{boundary_index}"
                first, second = add_phase_link(layout, f"P{key}", pair, phase_length, heater_width)
                angle = pair[0].angle
                origin = place((reach + span + mzi_length, 0.0), positions[vertex], angle)
                plus, minus = add_mzi(layout, key, origin, angle + 180, mzi_length, **mzi_options, kind="input")
                layout.join(second, plus[1])
                layout.join(first, minus[1])
                spare = FacetRoute.from_port(plus[0], -1, bend_radius, -1, port_pitch, port_pitch)
                add_termination(layout, f"T{key}", plus[0], termination_length, "input_termination", lead=spare.turn)
                input_routes.append(FacetRoute.from_port(minus[0], -1, bend_radius, 1, port_pitch, port_pitch))
            elif has_facet:
                output_pairs.append(tuple(FacetRoute.from_port(port, 1, bend_radius, lane, port_pitch, io_pitch)
                                          for port, lane in zip(pair, (1, -1))))
            else:
                for i, port in enumerate(pair, start=1):
                    add_termination(layout, f"T{boundary_index}_{i}", port, termination_length, "boundary_termination")

    core_bounds = np.vstack(layout.vertices)
    left_facet = min(float(np.min(core_bounds[:, 0])),
                     *(route.nearest_facet(io_taper_length) for route in input_routes)) - io_margin
    right_facet = max(float(np.max(core_bounds[:, 0])),
                      *(route.nearest_facet(io_taper_length) for pair in output_pairs for route in pair)) + io_margin
    for i, route in enumerate(sorted(input_routes, key=lambda item: item.turn.end[1]), start=1):
        name = f"IN{i:02}"
        layout.expose(name, route.draw(layout, name, left_facet, io_taper_length, io_tip_width), "input")
    for i, pair in enumerate(sorted(output_pairs, key=lambda items: sum(item.turn.end[1] for item in items)), start=1):
        for lane, route in enumerate(pair, start=1):
            name = f"OUT{i:02}_O{lane}"
            layout.expose(name, route.draw(layout, name, right_facet, io_taper_length, io_tip_width), "output")

    bounds = np.vstack(layout.vertices)
    layout.rectangle("DIE", "floorplan", floorplan_layer, (0, 0), 0, left_facet,
                     np.min(bounds[:, 1]) - y_margin, right_facet, np.max(bounds[:, 1]) + y_margin)
    layout.component.info["faces"] = face_count
    layout.component.info["lattice_edges"] = len(edges)
    layout.component.info["pitch_um"] = pitch
    layout.component.info["minimum_pitch_um"] = minimum_pitch
    layout.component.info["bend_radius_um"] = bend_radius
    return layout


def _ring_pair(ports, label):
    return ports[f"{label}1"], ports[f"{label}2"]


def honeycomb_lattice(
    n_layers=3, pitch=None, ring_radius=DEFAULT_RING_RADIUS, ring_width=DEFAULT_WIDTH,
    width=DEFAULT_WIDTH, gap=DEFAULT_PULLEY_GAP, theta_c=DEFAULT_THETA,
    bend_radius=DEFAULT_BEND_RADIUS, port_pitch=DEFAULT_PORT_PITCH, dL=DEFAULT_DELAY,
    dc_gap=DEFAULT_DC_GAP, dc_length=DEFAULT_DC_LENGTH, heater_width=DEFAULT_HEATER_WIDTH,
    heater_length=DEFAULT_HEATER_LENGTH, fold_bridge=DEFAULT_FOLD_BRIDGE, io_pitch=127.0, io_margin=25.0,
    io_taper_length=150.0, io_tip_width=0.2, termination_length=DEFAULT_TERMINATION_LENGTH, y_margin=100.0,
    wg_layer=LAYER.WG, heater_layer=LAYER.HEATER, floorplan_layer=LAYER.FLOORPLAN,
    phase_length=DEFAULT_PHASE_LENGTH,
):
    """Create a lattice with single-waveguide inputs and two-lane outputs."""
    return build_honeycomb(
        n_layers, pitch, ring_radius, ring_width, width, gap, theta_c, bend_radius, port_pitch,
        dL, dc_gap, dc_length, heater_width, heater_length, fold_bridge, io_pitch, io_margin,
        io_taper_length, io_tip_width, termination_length, y_margin, wg_layer, heater_layer, floorplan_layer, phase_length,
    ).finish()
