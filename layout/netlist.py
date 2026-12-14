"""Export the optical circuit described by the layout builder's physical seams."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import atan2, isclose
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from layout.lattice import build_honeycomb
from layout.unit_cell import End, Layout


OUT = Path(__file__).resolve().parent / "out"
LAYOUT_REVISION = "v4"


def _um(value):
    return round(float(value), 6)


@dataclass(frozen=True)
class BusEnd:
    ring_id: str
    port: str
    bus_end: str

    def json(self):
        return {"ring_id": self.ring_id, "port": self.port, "bus_end": self.bus_end}


def validate_ring_ports(design, *, allow_exposed=False):
    """Audit both endpoints of all three physical pulley buses on every ring."""
    joins = Counter(end for seam in design.joins for end in seam)
    exposed = Counter(end for end, _ in design.interfaces.values())
    bus_ends = {}
    ring_ids = {key for key, (_, role, _) in design.pieces.items() if role == "ring"}
    if ring_ids != design.rings.keys():
        raise ValueError("Ring ownership does not match the generated optical pieces")
    for ring_id, ring in design.rings.items():
        if set(ring.ports) != {"W", "U", "D"}:
            raise ValueError(f"{ring_id}: expected exactly three W/U/D pulley ports")
        for port_name, port in ring.ports.items():
            port.assert_circulation(ring.center)
            if len({end.piece for end in port.ends}) != 1:
                raise ValueError(f"{ring_id}.{port_name}: bus ends belong to different waveguides")
            for i, end in enumerate(port.ends, start=1):
                if end in bus_ends or joins[end] + exposed[end] != 1 or (not allow_exposed and joins[end] != 1):
                    raise ValueError(f"{ring_id}.{port_name}.end{i}: expected one use, found "
                                     f"{joins[end]} joined and {exposed[end]} exposed")
                bus_ends[end] = BusEnd(ring_id, port_name, f"end{i}")
    pulley_ends = {end for key, ends in design.ends.items() if design.pieces[key][1] == "pulley" for end in ends}
    if pulley_ends != bus_ends.keys():
        raise ValueError("Pulley endpoint ownership does not match the generated optical pieces")
    return bus_ends


@dataclass
class OpticalGraph:
    design: Layout
    peers: dict[End, End]
    bus_ends: dict[End, BusEnd]
    facets: dict[End, tuple[str, str]]

    @classmethod
    def from_layout(cls, design):
        buses = validate_ring_ports(design)
        peers = {}
        for first, second in design.joins:
            if first == second or first in peers or second in peers:
                raise ValueError(f"Repeated seam at {first.piece}/{second.piece}")
            peers[first], peers[second] = second, first
        facets = {end: (name, role) for name, (end, role) in design.interfaces.items()}
        if peers.keys() & facets.keys() or len(facets) != len(design.interfaces):
            raise ValueError("An optical endpoint is declared more than once")
        if {end for ends in design.ends.values() for end in ends} != peers.keys() | facets.keys():
            raise ValueError("The exported optical topology does not use every waveguide endpoint")
        if any(ring.sublattice not in {"A", "B"} for ring in design.rings.values()):
            raise ValueError("A lattice annulus is missing its sublattice")
        return cls(design, peers, buses, facets)

    def other_end(self, end):
        first, last = self.design.ends[end.piece]
        return last if end == first else first

    def role(self, end):
        return self.design.pieces[end.piece][1]

    def length(self, end):
        return self.design.trace_lengths[end.piece]

    def attachment(self, mzi_end):
        phase_end = self.peers[mzi_end]
        bus = self.bus_ends[self.peers[self.other_end(phase_end)]]
        heater = next((heater for heater in self.design.phase_heaters if heater.guide == phase_end.piece), None)
        number = bus.bus_end[-1]
        if self.role(phase_end) != f"phase_lane_{number}" or (heater is not None) != (number == "2"):
            raise ValueError(f"{bus}: relative-phase section must heat only end2")
        phase = {"waveguide_id": phase_end.piece, "length_um": _um(self.length(phase_end)),
                 "heater": {"id": heater.metal, "length_um": _um(heater.length)} if heater else None}
        return {**bus.json(), "phase_link": phase}

    def facet(self, route_end, expected_role):
        name, role = self.facets[self.other_end(route_end)]
        if role != expected_role:
            raise ValueError(f"{name}: expected a facet with role {expected_role}, got {role}")
        return name


def _mzi_fields(mzi):
    delay = mzi.arms["upper_long"].arm_length - mzi.arms["lower_short"].arm_length
    if not isclose(delay, mzi.delay, abs_tol=1e-6):
        raise ValueError(f"{mzi.heater_id}: measured MZI arm difference {delay:g} differs from {mzi.delay:g}")
    return {
        "dL_um": _um(delay),
        "arms": {name: {"waveguide_id": arm.ports[0].piece,
                        "between_couplers_length_um": _um(arm.arm_length)}
                 for name, arm in mzi.arms.items()},
        "mzi_arm_heater": {"id": mzi.heater_id, "arm": mzi.heated_arm},
    }


def _paths(mzi, start_lane, finish_lane, before, after):
    first = mzi.arms[start_lane].input_coupler_length
    last = mzi.arms[finish_lane].output_coupler_length
    common = before + first + last + after
    return {
        "shared_sections_um": {
            "before_mzi": _um(before),
            "input_coupler": _um(first),
            "output_coupler": _um(last),
            "after_mzi": _um(after),
            "total": _um(common),
        },
        "path_lengths_um": {name: _um(common + arm.arm_length) for name, arm in mzi.arms.items()},
    }


def _edge(graph, key, mzi):
    lanes = {name: (graph.attachment(arm.ports[0]), graph.attachment(arm.ports[1]))
             for name, arm in mzi.arms.items()}
    first, second = next(iter(lanes.values()))
    ring_a = {key: first[key] for key in ("ring_id", "port")}
    ring_b = {key: second[key] for key in ("ring_id", "port")}
    for start, finish in lanes.values():
        if ({key: start[key] for key in ring_a} != ring_a or {key: finish[key] for key in ring_b} != ring_b
                or graph.design.rings[start["ring_id"]].sublattice != "A"
                or graph.design.rings[finish["ring_id"]].sublattice != "B"):
            raise ValueError(f"{key}: the two MZI lanes must join the same A/B ring ports")
    return {
        "id": key,
        "ring_a": ring_a,
        "ring_b": ring_b,
        **_mzi_fields(mzi),
        "waveguides": [{"lane": lane, "waveguide_id": mzi.arms[lane].ports[0].piece,
                        "a": ends[0], "b": ends[1]} for lane, ends in lanes.items()],
        "paths": [{"from_bus_end": start[0]["bus_end"], "to_bus_end": finish[1]["bus_end"],
                   **_paths(mzi, lane_a, lane_b, graph.design.trace_lengths[start[0]["phase_link"]["waveguide_id"]],
                            graph.design.trace_lengths[finish[1]["phase_link"]["waveguide_id"]])}
                  for lane_a, start in lanes.items() for lane_b, finish in lanes.items()],
    }


def _input(graph, key, mzi):
    routes = {graph.role(graph.peers[arm.ports[0]]): (name, graph.peers[arm.ports[0]])
              for name, arm in mzi.arms.items()}
    if set(routes) != {"input_facing", "input_termination"}:
        raise ValueError(f"{key}: expected one input facet and one spare termination")
    active_lane, active = routes["input_facing"]
    spare_lane, spare = routes["input_termination"]
    name = graph.facet(active, "input")
    outputs = {lane: graph.attachment(arm.ports[1]) for lane, arm in mzi.arms.items()}
    first = next(iter(outputs.values()))
    ring = {key: first[key] for key in ("ring_id", "port")}
    if any({key: output[key] for key in ring} != ring for output in outputs.values()):
        raise ValueError(f"{key}: input MZI outputs must join the same ring port")
    return {
        "id": name,
        "chip_port": name,
        "mzi_id": key,
        "ring": ring,
        "active_input_lane": active_lane,
        "facet_route_length_um": _um(graph.length(active)),
        "spare_input_termination": {
            "id": spare.piece, "mzi_input_lane": spare_lane,
            "length_um": _um(graph.length(spare)), "type": "zero_tip_taper",
        },
        **_mzi_fields(mzi),
        "mzi_outputs": [{"lane": lane, "waveguide_id": mzi.arms[lane].ports[1].piece, **output,
                         **_paths(mzi, active_lane, lane, graph.length(active),
                                  graph.design.trace_lengths[output["phase_link"]["waveguide_id"]])}
                        for lane, output in outputs.items()],
    }


def _ring_records(graph, edges, inputs, outputs, terminations):
    connections = {}

    def attach(bus, kind, component_id):
        key = (bus["ring_id"], bus["port"], bus["bus_end"])
        if key in connections:
            raise ValueError(f"{key}: repeated netlist connection")
        connections[key] = {"type": kind, "id": component_id}

    for edge in edges:
        for wg in edge["waveguides"]:
            attach(wg["a"], "edge_mzi", edge["id"])
            attach(wg["b"], "edge_mzi", edge["id"])
    for source in inputs:
        for output in source["mzi_outputs"]:
            attach(output, "input_mzi", source["mzi_id"])
    for output in outputs:
        attach(output, "output", output["id"])
    for termination in terminations:
        attach(termination, "termination", termination["id"])

    expected = {(bus.ring_id, bus.port, bus.bus_end) for bus in graph.bus_ends.values()}
    if expected != connections.keys():
        raise ValueError(f"Netlist bus-end coverage differs from layout seams: {expected ^ connections.keys()}")
    rings = []
    for ring_id, ring in graph.design.rings.items():
        ports = {}
        for name, port in ring.ports.items():
            ends = {}
            for i, end in enumerate(port.ends, start=1):
                label = f"end{i}"
                ends[label] = {"center_um": [_um(x) for x in end.center],
                               "connection": connections[ring_id, name, label]}
            kinds = {end["connection"]["type"] for end in ends.values()}
            if len(kinds) != 1:
                raise ValueError(f"{ring_id}.{name}: both ends must serve the same kind of connection")
            kind = next(iter(kinds))
            if kind in {"edge_mzi", "input_mzi"} and len({end["connection"]["id"] for end in ends.values()}) != 1:
                raise ValueError(f"{ring_id}.{name}: bus ends connect to different MZIs")
            ports[name] = {"direction_deg": _um(port.angle), "connection_type": kind, "ends": ends}
        rings.append({"id": ring_id, "center_um": [_um(x) for x in ring.center],
                      "sublattice": ring.sublattice, "radius_um": _um(ring.radius), "ports": ports})
    return rings


def _simulation_mapping(rings, edges, inputs, outputs):
    """Map the layout cycle to a k = 0..5 ring numbering without renumbering physical I/O."""
    neighbours = defaultdict(set)
    edge_by_pair = {}
    for edge in edges:
        a, b = edge["ring_a"]["ring_id"], edge["ring_b"]["ring_id"]
        neighbours[a].add(b)
        neighbours[b].add(a)
        edge_by_pair[frozenset((a, b))] = edge
    input_rings = {source["ring"]["ring_id"] for source in inputs}
    middle = [ring_id for ring_id in input_rings if neighbours[ring_id] <= input_rings]
    if len(middle) != 1:
        return {"status": "mismatch", "reason": "Layout inputs are not three consecutive rings."}
    cycle = [ring["id"] for ring in sorted(rings, key=lambda ring: atan2(ring["center_um"][1], ring["center_um"][0]))]
    offset = cycle.index(middle[0])
    cycle = cycle[offset:] + cycle[:offset]
    rank = {ring_id: k for k, ring_id in enumerate(cycle)}
    next_edge = {}
    next_port, previous_port = {}, {}
    for k, ring_id in enumerate(cycle):
        peer = cycle[(k + 1) % len(cycle)]
        edge = edge_by_pair[frozenset((ring_id, peer))]
        start, finish = ("a", "b") if edge["ring_a"]["ring_id"] == ring_id else ("b", "a")
        next_port[ring_id] = edge[f"ring_{start}"]["port"]
        previous_port[peer] = edge[f"ring_{finish}"]["port"]
        next_edge[k] = {"edge_id": edge["id"], "layout_traversal": f"{start}_to_{finish}",
                        "straight_lane_end_map": {lane[start]["bus_end"]: lane[finish]["bus_end"]
                                                  for lane in edge["waveguides"]}}
    sim_ports = {}
    for ring in rings:
        ring_id = ring["id"]
        n, p = next_port[ring_id], previous_port[ring_id]
        outward, = ring["ports"].keys() - {n, p}
        sim_ports[ring_id] = {"O": outward, "N": n, "P": p}
    actual_input_order = [rank[source["ring"]["ring_id"]] for source in inputs]
    actual_output_order = list(dict.fromkeys(rank[output["ring_id"]] for output in outputs))
    input_by_k = {rank[source["ring"]["ring_id"]]: source["chip_port"] for source in inputs}
    output_by_k = {k: [output["chip_port"] for output in outputs if rank[output["ring_id"]] == k]
                   for k in actual_output_order}
    spec_inputs, spec_outputs = [0, 1, 5], [2, 3, 4]
    return {
        "reference": "ring numbering k = 0..5 around the hexagon",
        "index_reference": "k=0 at the middle input ring; k increases counter-clockwise viewed from +z",
        "ring_id_to_k": rank,
        "sim_port_to_layout_port": sim_ports,
        "edge_k_to_next": next_edge,
        "input_k_in_chip_order": actual_input_order,
        "output_k_in_chip_order": actual_output_order,
        "spec_input_k_order": spec_inputs,
        "spec_output_k_order": spec_outputs,
        "input_ring_set_matches": set(actual_input_order) == set(spec_inputs),
        "output_ring_set_matches": set(actual_output_order) == set(spec_outputs),
        "input_order_matches": actual_input_order == spec_inputs,
        "output_order_matches": actual_output_order == spec_outputs,
        "input_chip_ports_in_spec_order": [input_by_k.get(k) for k in spec_inputs],
        "output_chip_ports_in_spec_order": [name for k in spec_outputs for name in output_by_k.get(k, ())],
        "same_numbered_edge_lanes_match": all(
            mapping["straight_lane_end_map"] == {"end1": "end1", "end2": "end2"} for mapping in next_edge.values()),
    }


def build_netlist(design):
    graph = OpticalGraph.from_layout(design)
    edges, inputs = [], []
    for key, mzi in design.mzis.items():
        if mzi.kind == "edge":
            edges.append(_edge(graph, key, mzi))
        elif mzi.kind == "input":
            inputs.append(_input(graph, key, mzi))
        else:
            raise ValueError(f"{key}: unknown MZI kind {mzi.kind}")
    inputs.sort(key=lambda source: source["chip_port"])
    outputs, terminations = [], []
    for end, bus in graph.bus_ends.items():
        route = graph.peers[end]
        role = graph.role(route)
        if role == "output_facing":
            name = graph.facet(route, "output")
            group, _, lane = name.rpartition("_")
            if lane != f"O{bus.bus_end[-1]}":
                raise ValueError(f"{name}: facet lane disagrees with the physical ring end")
            outputs.append({"id": name, "chip_port": name, "output_pair": group, "lane": lane,
                            **bus.json(), "path_length_um": _um(graph.length(route))})
        elif role == "boundary_termination":
            terminations.append({"id": route.piece, **bus.json(), "type": "zero_tip_taper",
                                 "length_um": _um(graph.length(route))})
    outputs.sort(key=lambda output: output["chip_port"])
    rings = _ring_records(graph, edges, inputs, outputs, terminations)
    counts = {
        "rings": len(rings), "ring_ports": len(graph.bus_ends) // 2, "ring_bus_ends": len(graph.bus_ends),
        "edge_mzis": len(edges), "input_mzis": len(inputs), "total_mzis": len(edges) + len(inputs),
        "input_waveguides": len(inputs),
        "output_ring_ports": len({output["output_pair"] for output in outputs}), "output_waveguides": len(outputs),
        "boundary_terminations": len(terminations), "input_spare_terminations": len(inputs),
        "total_terminations": len(terminations) + len(inputs),
        "ring_heaters": len(rings), "mzi_arm_heaters": len(design.mzis), "relative_phase_heaters": len(design.phase_heaters),
        "total_heaters": len(rings) + len(design.mzis) + len(design.phase_heaters),
    }
    lengths_by_arm = {arm: [path["path_lengths_um"][arm] for edge in edges for path in edge["paths"]]
                      for arm in ("upper_long", "lower_short")}
    document = {
        "schema_version": 1,
        "layout_revision": LAYOUT_REVISION,
        "n_layers": design.n_layers,
        "pitch_um": _um(design.component.info["pitch_um"]),
        "counts": counts,
        "pulley_convention": {"view": "from +z, +x right and +y up",
                              "end1": {"launches": "CW", "emits_ring_mode": "CCW"},
                              "end2": {"launches": "CCW", "emits_ring_mode": "CW"},
                              "geometry_check": {"status": "pass", "pulleys_checked": len(graph.bus_ends) // 2}},
        "edge_path_ranges_um": {arm: {"min": min(lengths), "max": max(lengths)} for arm, lengths in lengths_by_arm.items()},
        "rings": rings,
        "edges": edges,
        "inputs": inputs,
        "outputs": outputs,
        "terminations": terminations,
    }
    if design.n_layers == 1:
        document["simulation_n1"] = _simulation_mapping(rings, edges, inputs, outputs)
    return document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT, help="JSON output directory")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for layers in (1, 3):
        model = build_netlist(build_honeycomb(layers))
        target = args.out / f"netlist_n{layers}.json"
        target.write_text(json.dumps(model, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"{target}: {model['counts']['rings']} rings, {model['counts']['edge_mzis']} edge MZIs")


if __name__ == "__main__":
    main()
