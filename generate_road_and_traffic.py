from __future__ import annotations

import argparse
import csv
import heapq
import os
import random
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from collections import defaultdict
from pathlib import Path


DEFAULT_SEED = 20260709
ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Edge:
    edge_id: str
    from_node: str
    to_node: str
    lanes: int
    length: float
    speed: float
    shape: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class FlowTarget:
    segment_id: str
    source_image: str
    period_start: float
    period_end: float
    vehicle_count: int


@dataclass(frozen=True)
class MovementFlowTarget:
    segment_id: str
    junction_id: str
    source_file: str
    period_start: float
    period_end: float
    approach: str
    turn: str
    vehicle_count: int


@dataclass(frozen=True)
class VehicleRoute:
    vehicle_id: str
    depart: float
    route: tuple[str, ...]
    distance: float
    segment_id: str = ""
    source_image: str = ""
    period_start: float = 0.0
    period_end: float = 0.0
    origin_edge: str = ""
    target_edge: str = ""
    exit_edge: str = ""


SCENARIO_TITLES = {
    "morning": "早高峰",
    "common": "平峰",
    "night": "晚高峰",
}

APPROACH_BLOCKS = (
    ("东进口", 3),
    ("西进口", 6),
    ("北进口", 9),
    ("南进口", 12),
)

TURN_LABELS = {
    "l": "左转",
    "s": "直行",
    "r": "右转",
    "t": "掉头",
    "L": "左转",
    "R": "右转",
}

STAT_JUNCTIONS_BY_SEGMENT = {
    "7": ("10216079796", "11094579900"),
    "8": ("7445137593",),
    "10": ("8889955586",),
}


def parse_float(value: str | None, default: float) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def parse_shape(shape_text: str | None) -> tuple[tuple[float, float], ...]:
    points: list[tuple[float, float]] = []
    for item in (shape_text or "").split():
        try:
            x_text, y_text = item.split(",", 1)
            points.append((float(x_text), float(y_text)))
        except ValueError:
            continue
    return tuple(points)


def parse_net(net_path: Path) -> tuple[dict[str, Edge], dict[str, list[str]]]:
    root = ET.parse(net_path).getroot()
    edges: dict[str, Edge] = {}

    for edge in root.findall("edge"):
        edge_id = edge.attrib.get("id", "")
        if not edge_id or edge_id.startswith(":"):
            continue
        lanes = edge.findall("lane")
        if not lanes:
            continue
        first_lane = lanes[0]
        edges[edge_id] = Edge(
            edge_id=edge_id,
            from_node=edge.attrib.get("from", ""),
            to_node=edge.attrib.get("to", ""),
            lanes=len(lanes),
            length=parse_float(first_lane.attrib.get("length"), 0.0),
            speed=parse_float(first_lane.attrib.get("speed"), 13.89),
            shape=parse_shape(first_lane.attrib.get("shape")),
        )

    graph: dict[str, list[str]] = {edge_id: [] for edge_id in edges}
    for connection in root.findall("connection"):
        from_edge = connection.attrib.get("from", "")
        to_edge = connection.attrib.get("to", "")
        if from_edge in edges and to_edge in edges and to_edge not in graph[from_edge]:
            graph[from_edge].append(to_edge)

    return edges, graph


def write_road_edges_csv(path: Path, edges: dict[str, Edge], graph: dict[str, list[str]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "edge_id",
                "from_junction",
                "to_junction",
                "lanes",
                "length_m",
                "speed_mps",
                "speed_kmh",
                "outgoing_edges",
            ]
        )
        for edge in sorted(edges.values(), key=lambda item: item.edge_id):
            writer.writerow(
                [
                    edge.edge_id,
                    edge.from_node,
                    edge.to_node,
                    edge.lanes,
                    f"{edge.length:.2f}",
                    f"{edge.speed:.2f}",
                    f"{edge.speed * 3.6:.1f}",
                    len(graph.get(edge.edge_id, [])),
                ]
            )


def shortest_path(
    edges: dict[str, Edge],
    graph: dict[str, list[str]],
    start: str,
    goal: str,
    max_edges: int,
    forbidden_pairs: set[tuple[str, str]] | None = None,
) -> list[str] | None:
    forbidden = forbidden_pairs or set()
    queue: list[tuple[float, str, list[str]]] = [(0.0, start, [start])]
    best: dict[str, float] = {start: 0.0}

    while queue:
        cost, current, path = heapq.heappop(queue)
        if current == goal:
            return path
        if len(path) >= max_edges:
            continue
        if cost > best.get(current, float("inf")):
            continue
        for next_edge in graph.get(current, []):
            if (current, next_edge) in forbidden:
                continue
            next_cost = cost + max(edges[next_edge].length, 1.0)
            if next_cost >= best.get(next_edge, float("inf")):
                continue
            best[next_edge] = next_cost
            heapq.heappush(queue, (next_cost, next_edge, path + [next_edge]))
    return None


def route_length(edges: dict[str, Edge], route: list[str]) -> float:
    return sum(edges[edge_id].length for edge_id in route)


def build_reverse_graph(graph: dict[str, list[str]]) -> dict[str, list[str]]:
    reverse: dict[str, list[str]] = {edge_id: [] for edge_id in graph}
    for from_edge, to_edges in graph.items():
        for to_edge in to_edges:
            reverse.setdefault(to_edge, []).append(from_edge)
    return reverse


def edge_midpoint(edge: Edge) -> tuple[float, float]:
    if not edge.shape:
        return (0.0, 0.0)
    mid_index = len(edge.shape) // 2
    return edge.shape[mid_index]


def network_bounds(edges: dict[str, Edge]) -> tuple[float, float, float, float]:
    xs: list[float] = []
    ys: list[float] = []
    for edge in edges.values():
        for x, y in edge.shape:
            xs.append(x)
            ys.append(y)
    if not xs or not ys:
        return (0.0, 0.0, 0.0, 0.0)
    return (min(xs), min(ys), max(xs), max(ys))


def is_near_boundary(point: tuple[float, float], bounds: tuple[float, float, float, float]) -> bool:
    min_x, min_y, max_x, max_y = bounds
    width = max(max_x - min_x, 1.0)
    height = max(max_y - min_y, 1.0)
    margin = max(width, height) * 0.025
    margin = max(35.0, min(margin, 360.0))
    x, y = point
    return x <= min_x + margin or x >= max_x - margin or y <= min_y + margin or y >= max_y - margin


def find_boundary_edges(
    edges: dict[str, Edge],
    graph: dict[str, list[str]],
) -> tuple[list[str], list[str]]:
    reverse = build_reverse_graph(graph)
    node_neighbors: dict[str, set[str]] = defaultdict(set)
    for edge in edges.values():
        if edge.from_node and edge.to_node:
            node_neighbors[edge.from_node].add(edge.to_node)
            node_neighbors[edge.to_node].add(edge.from_node)

    origins: set[str] = set()
    exits: set[str] = set()

    for edge_id, edge in edges.items():
        if edge.length < 20.0 or not edge.shape:
            continue
        starts_at_terminal_node = len(node_neighbors.get(edge.from_node, set())) == 1
        ends_at_terminal_node = len(node_neighbors.get(edge.to_node, set())) == 1
        if graph.get(edge_id) and starts_at_terminal_node:
            origins.add(edge_id)
        if reverse.get(edge_id) and ends_at_terminal_node:
            exits.add(edge_id)

    if not origins:
        raise RuntimeError("No origin edges start from one-adjacent-edge terminal nodes.")
    if not exits:
        raise RuntimeError("No exit edges end at one-adjacent-edge terminal nodes.")

    return sorted(origins), sorted(exits)


def load_segment_mapping(path: Path) -> dict[str, list[str]]:
    mapping: dict[str, list[str]] = defaultdict(list)
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            segment_id = str(row.get("segment_id", "")).strip()
            edge_id = str(row.get("edge_id", "")).strip()
            if segment_id and edge_id and edge_id not in mapping[segment_id]:
                mapping[segment_id].append(edge_id)
    return dict(mapping)


def load_avoid_edges(path: Path) -> set[str]:
    if not path.exists():
        return set()

    avoid_edges: set[str] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames:
            for row in reader:
                edge_id = str(row.get("edge_id", "")).strip()
                if edge_id:
                    avoid_edges.add(edge_id)
        else:
            file.seek(0)
            for line in file:
                edge_id = line.strip().split(",", 1)[0]
                if edge_id and not edge_id.startswith("#"):
                    avoid_edges.add(edge_id)
    return avoid_edges


def load_preferred_edges(path: Path) -> list[tuple[str, int]]:
    if not path.exists():
        return []

    preferred_edges: list[tuple[str, int]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            edge_id = str(row.get("edge_id", "")).strip()
            if not edge_id:
                continue
            try:
                weight = int(float(row.get("weight", "2")))
            except ValueError:
                weight = 2
            preferred_edges.append((edge_id, max(1, weight)))
    return preferred_edges


def load_flow_targets(path: Path) -> list[FlowTarget]:
    targets: list[FlowTarget] = []
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            count = int(round(float(row["vehicle_count"])))
            if count <= 0:
                continue
            targets.append(
                FlowTarget(
                    segment_id=str(row["segment_id"]).strip(),
                    source_image=str(row.get("source_image", "")).strip(),
                    period_start=float(row["period_start_s"]),
                    period_end=float(row["period_end_s"]),
                    vehicle_count=count,
                )
            )
    return sorted(targets, key=lambda item: (item.period_start, item.segment_id))


def normalize_turn_label(value: object) -> str:
    text = str(value or "").strip()
    for label in ("左转", "直行", "右转", "掉头"):
        if label in text:
            return label
    return text


def parse_count(value: object) -> int:
    if value is None or value == "":
        return 0
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return 0


def parse_movement_flow_spec(spec: str) -> tuple[str, str, Path]:
    parts = spec.split(":", 2)
    if len(parts) != 3:
        raise ValueError("Movement flow spec must be segment_id:junction_id:xlsx_path")
    segment_id, junction_id, xlsx_path = (part.strip().strip('"') for part in parts)
    if not segment_id or not junction_id or not xlsx_path:
        raise ValueError("Movement flow spec must include segment_id, junction_id and xlsx_path")
    path = Path(xlsx_path)
    if path.is_dir():
        matches = sorted(path.glob("*.xlsx"))
        if not matches:
            raise FileNotFoundError(f"No .xlsx file found in {path}")
        path = matches[0]
    return segment_id, junction_id, path


def find_flow_sheet(workbook) -> object:
    for worksheet in workbook.worksheets:
        if "流量" in str(worksheet.title):
            return worksheet
    return workbook.worksheets[0]


def load_movement_flow_targets(
    path: Path,
    segment_id: str,
    junction_id: str,
    scenario: str,
    interval_seconds: float = 900.0,
) -> list[MovementFlowTarget]:
    try:
        import openpyxl  # type: ignore
    except ImportError as exc:
        raise RuntimeError("Reading Excel flow files requires openpyxl.") from exc

    scenario_title = SCENARIO_TITLES.get(scenario)
    if not scenario_title:
        raise ValueError(f"Unknown movement flow scenario: {scenario}")

    workbook = openpyxl.load_workbook(path, data_only=True)
    worksheet = find_flow_sheet(workbook)
    section_row: int | None = None
    for row_index in range(1, worksheet.max_row + 1):
        value = worksheet.cell(row_index, 1).value
        if isinstance(value, str) and value.startswith(scenario_title) and "流量数据" in value:
            section_row = row_index
            break

    if section_row is None:
        raise RuntimeError(f"Cannot find {scenario_title} flow section in {path}")

    turn_row = section_row + 2
    data_start_row = section_row + 3
    targets: list[MovementFlowTarget] = []
    period_index = 0

    for row_index in range(data_start_row, worksheet.max_row + 1):
        first_cell = worksheet.cell(row_index, 1).value
        if isinstance(first_cell, str) and "配置参数" in first_cell:
            break
        if first_cell is None and worksheet.cell(row_index, 2).value is None:
            break

        period_start = period_index * interval_seconds
        period_end = period_start + interval_seconds
        for approach, start_col in APPROACH_BLOCKS:
            for offset in range(3):
                col = start_col + offset
                turn = normalize_turn_label(worksheet.cell(turn_row, col).value)
                count = parse_count(worksheet.cell(row_index, col).value)
                if count <= 0 or not turn:
                    continue
                targets.append(
                    MovementFlowTarget(
                        segment_id=segment_id,
                        junction_id=junction_id,
                        source_file=path.name,
                        period_start=period_start,
                        period_end=period_end,
                        approach=approach,
                        turn=turn,
                        vehicle_count=count,
                    )
                )
        period_index += 1

    return targets


def incoming_approach_label(edge: Edge) -> str:
    if len(edge.shape) < 2:
        return "未知进口"
    x1, y1 = edge.shape[-2]
    x2, y2 = edge.shape[-1]
    dx = x1 - x2
    dy = y1 - y2
    if abs(dx) >= abs(dy):
        return "东进口" if dx > 0 else "西进口"
    return "北进口" if dy > 0 else "南进口"


def load_movement_templates(
    net_path: Path,
    edges: dict[str, Edge],
    junction_ids: set[str],
) -> dict[tuple[str, str, str], tuple[str, str]]:
    root = ET.parse(net_path).getroot()
    templates: dict[tuple[str, str, str], tuple[str, str]] = {}
    for connection in root.findall("connection"):
        junction_id = connection.get("tl", "")
        if junction_id not in junction_ids:
            continue
        from_edge = connection.get("from", "")
        to_edge = connection.get("to", "")
        if from_edge not in edges or to_edge not in edges:
            continue
        key = (
            junction_id,
            incoming_approach_label(edges[from_edge]),
            TURN_LABELS.get(connection.get("dir", ""), connection.get("dir", "")),
        )
        templates.setdefault(key, (from_edge, to_edge))
    return templates


def shortest_boundary_paths(
    edges: dict[str, Edge],
    graph: dict[str, list[str]],
    starts: list[str],
    goal: str,
    forbidden_pairs: set[tuple[str, str]],
    max_edges: int = 220,
    limit: int = 10,
) -> list[list[str]]:
    paths: list[list[str]] = []
    for start in starts:
        path = shortest_path(
            edges,
            graph,
            start,
            goal,
            max_edges=max_edges,
            forbidden_pairs=forbidden_pairs,
        )
        if path:
            paths.append(path)
    paths.sort(key=lambda path: (route_length(edges, path), len(path), path[0]))
    return paths[:limit]


def shortest_paths_to_boundary(
    edges: dict[str, Edge],
    graph: dict[str, list[str]],
    start: str,
    exits: list[str],
    forbidden_pairs: set[tuple[str, str]],
    max_edges: int = 220,
    limit: int = 10,
) -> list[list[str]]:
    paths: list[list[str]] = []
    for exit_edge in exits:
        path = shortest_path(
            edges,
            graph,
            start,
            exit_edge,
            max_edges=max_edges,
            forbidden_pairs=forbidden_pairs,
        )
        if path:
            paths.append(path)
    paths.sort(key=lambda path: (route_length(edges, path), len(path), path[-1]))
    return paths[:limit]


def build_boundary_movement_routes(
    edges: dict[str, Edge],
    graph: dict[str, list[str]],
    origins: list[str],
    exits: list[str],
    from_edge: str,
    to_edge: str,
    forbidden_pairs: set[tuple[str, str]],
) -> list[tuple[str, ...]]:
    upstream_paths = shortest_boundary_paths(edges, graph, origins, from_edge, forbidden_pairs)
    downstream_paths = shortest_paths_to_boundary(edges, graph, to_edge, exits, forbidden_pairs)
    if not downstream_paths:
        downstream_paths = shortest_paths_to_boundary(edges, graph, to_edge, exits, set())
    routes: list[tuple[str, ...]] = []
    seen: set[tuple[str, ...]] = set()
    for upstream_path in upstream_paths:
        for downstream_path in downstream_paths:
            route = tuple(upstream_path + [to_edge] + downstream_path[1:])
            if route in seen:
                continue
            seen.add(route)
            routes.append(route)

    routes.sort(key=lambda route: (route_length(edges, list(route)), len(route), route[0], route[-1]))
    return routes[:24]


def boundary_side(edge: Edge, bounds: tuple[float, float, float, float], use_end: bool = False) -> str:
    if not edge.shape:
        return "unknown"
    x, y = edge.shape[-1] if use_end else edge.shape[0]
    min_x, min_y, max_x, max_y = bounds
    distances = {
        "west": abs(x - min_x),
        "east": abs(max_x - x),
        "south": abs(y - min_y),
        "north": abs(max_y - y),
    }
    return min(distances, key=distances.get)


def edge_capacity_weight(edge: Edge) -> float:
    return max(edge.lanes, 1) * max(edge.speed, 1.0) * max(edge.length, 20.0) ** 0.5


def weighted_choice(items: list[str], weights: dict[str, float], rng: random.Random) -> str:
    total = sum(max(weights.get(item, 0.0), 0.0) for item in items)
    if total <= 0:
        return rng.choice(items)
    threshold = rng.random() * total
    current = 0.0
    for item in items:
        current += max(weights.get(item, 0.0), 0.0)
        if current >= threshold:
            return item
    return items[-1]


def od_side_weight(origin_side: str, exit_side: str) -> float:
    if origin_side == "unknown" or exit_side == "unknown":
        return 1.0
    opposites = {("west", "east"), ("east", "west"), ("south", "north"), ("north", "south")}
    if (origin_side, exit_side) in opposites:
        return 3.0
    if origin_side == exit_side:
        return 0.35
    return 1.45


def allocate_counts_by_profile(
    total_count: int,
    begin: float,
    end: float,
    interval_seconds: float,
    profile_routes: list[VehicleRoute] | None,
) -> list[tuple[float, float, int]]:
    if total_count <= 0:
        return []

    interval_count = max(1, int(round((end - begin) / interval_seconds)))
    periods = [(begin + index * interval_seconds, begin + (index + 1) * interval_seconds) for index in range(interval_count)]
    weights = [1.0 for _ in periods]

    if profile_routes:
        weights = [0.0 for _ in periods]
        for route in profile_routes:
            if route.depart < begin or route.depart >= end:
                continue
            index = int((route.depart - begin) // interval_seconds)
            if 0 <= index < len(weights):
                weights[index] += 1.0
        if sum(weights) <= 0:
            weights = [1.0 for _ in periods]

    weight_sum = sum(weights)
    raw_counts = [total_count * weight / weight_sum for weight in weights]
    counts = [int(value) for value in raw_counts]
    remainder = total_count - sum(counts)
    fractions = sorted(
        ((raw_counts[index] - counts[index], index) for index in range(len(counts))),
        reverse=True,
    )
    for _, index in fractions[:remainder]:
        counts[index] += 1

    return [(period_start, period_end, count) for (period_start, period_end), count in zip(periods, counts) if count > 0]


def build_whole_map_route_templates(
    edges: dict[str, Edge],
    graph: dict[str, list[str]],
    forbidden_pairs: set[tuple[str, str]],
    seed: int,
    target_count: int,
) -> list[tuple[str, ...]]:
    rng = random.Random(seed)
    origins, exits = find_boundary_edges(edges, graph)
    bounds = network_bounds(edges)
    origin_weights = {edge_id: edge_capacity_weight(edges[edge_id]) for edge_id in origins}
    exit_base_weights = {edge_id: edge_capacity_weight(edges[edge_id]) for edge_id in exits}
    origin_sides = {edge_id: boundary_side(edges[edge_id], bounds, use_end=False) for edge_id in origins}
    exit_sides = {edge_id: boundary_side(edges[edge_id], bounds, use_end=True) for edge_id in exits}

    template_target = max(160, min(520, target_count // 9))
    templates: list[tuple[str, ...]] = []
    seen: set[tuple[str, ...]] = set()
    attempts = 0
    max_attempts = max(3000, template_target * 90)

    while len(templates) < template_target and attempts < max_attempts:
        attempts += 1
        start = weighted_choice(origins, origin_weights, rng)
        start_side = origin_sides.get(start, "unknown")
        exit_weights = {
            exit_edge: exit_base_weights[exit_edge] * od_side_weight(start_side, exit_sides.get(exit_edge, "unknown"))
            for exit_edge in exits
            if exit_edge != start
        }
        if not exit_weights:
            continue
        goal_candidates = list(exit_weights)
        rng.shuffle(goal_candidates)
        goal = weighted_choice(goal_candidates, exit_weights, rng)
        path = shortest_path(
            edges,
            graph,
            start,
            goal,
            max_edges=280,
            forbidden_pairs=forbidden_pairs,
        )
        if not path or len(path) < 10:
            continue
        distance = route_length(edges, path)
        if distance < 1200.0:
            continue
        route = tuple(path)
        if route in seen:
            continue
        seen.add(route)
        templates.append(route)

    if not templates:
        raise RuntimeError("No valid whole-map traffic route templates were generated.")

    templates.sort(key=lambda route: (route[0], route[-1], len(route), route_length(edges, list(route))))
    return templates


def movement_junctions_from_targets(movement_targets: list[MovementFlowTarget]) -> set[str]:
    return {
        junction_id
        for target in movement_targets
        for junction_id in STAT_JUNCTIONS_BY_SEGMENT.get(target.segment_id, (target.junction_id,))
    } | {target.junction_id for target in movement_targets}


def generate_background_routes(
    edges: dict[str, Edge],
    graph: dict[str, list[str]],
    vehicle_count: int,
    begin: float,
    end: float,
    seed: int,
    forbidden_pairs: set[tuple[str, str]],
    start_index: int,
    profile_routes: list[VehicleRoute] | None = None,
) -> list[VehicleRoute]:
    if vehicle_count <= 0:
        return []

    rng = random.Random(seed)
    templates = build_whole_map_route_templates(edges, graph, forbidden_pairs, seed, vehicle_count)
    interval_allocations = allocate_counts_by_profile(vehicle_count, begin, end, 900.0, profile_routes)

    routes: list[VehicleRoute] = []
    vehicle_index = 0
    for period_start, period_end, period_count in interval_allocations:
        interval = max(period_end - period_start, 1.0)
        for index in range(period_count):
            route = rng.choice(templates)
            depart = period_start + interval * (index + rng.random()) / period_count
            routes.append(
                VehicleRoute(
                    vehicle_id=f"net_{start_index + vehicle_index:05d}",
                    depart=depart,
                    route=route,
                    distance=route_length(edges, list(route)),
                    segment_id="network",
                    source_image="whole_map_capacity_od",
                    period_start=period_start,
                    period_end=period_end,
                    origin_edge=route[0],
                    target_edge="",
                    exit_edge=route[-1],
                )
            )
            vehicle_index += 1

    return sorted(routes, key=lambda item: (item.depart, item.vehicle_id))


def generate_movement_matched_routes(
    net_path: Path,
    edges: dict[str, Edge],
    graph: dict[str, list[str]],
    movement_targets: list[MovementFlowTarget],
    seed: int,
) -> list[VehicleRoute]:
    rng = random.Random(seed)
    monitored_junctions = movement_junctions_from_targets(movement_targets)
    templates = load_movement_templates(
        net_path,
        edges,
        monitored_junctions | {target.junction_id for target in movement_targets},
    )
    movement_pairs = set(templates.values())
    origins, exits = find_boundary_edges(edges, graph)
    route_templates_by_movement: dict[tuple[str, str], list[tuple[str, ...]]] = {}
    routes: list[VehicleRoute] = []
    vehicle_index = 0

    for target in sorted(
        movement_targets,
        key=lambda item: (
            item.period_start,
            item.segment_id,
            item.junction_id,
            item.approach,
            item.turn,
        ),
    ):
        key = (target.junction_id, target.approach, target.turn)
        if key not in templates:
            raise RuntimeError(
                "No SUMO connection matches "
                f"segment {target.segment_id}, junction {target.junction_id}, "
                f"{target.approach}, {target.turn}."
            )
        from_edge, to_edge = templates[key]
        forbidden_pairs = movement_pairs - {(from_edge, to_edge)}
        movement_pair = (from_edge, to_edge)
        if movement_pair not in route_templates_by_movement:
            movement_routes = build_boundary_movement_routes(
                edges,
                graph,
                origins,
                exits,
                from_edge,
                to_edge,
                forbidden_pairs,
            )
            if not movement_routes:
                raise RuntimeError(
                    "No boundary-start route matches "
                    f"segment {target.segment_id}, junction {target.junction_id}, "
                    f"{target.approach}, {target.turn}."
                )
            route_templates_by_movement[movement_pair] = movement_routes
        interval = max(target.period_end - target.period_start, 1.0)
        for index in range(target.vehicle_count):
            route = rng.choice(route_templates_by_movement[movement_pair])
            depart = target.period_start + interval * (index + rng.random()) / target.vehicle_count
            routes.append(
                VehicleRoute(
                    vehicle_id=f"veh_{vehicle_index:05d}",
                    depart=depart,
                    route=route,
                    distance=route_length(edges, list(route)),
                    segment_id=target.segment_id,
                    source_image=target.source_file,
                    period_start=target.period_start,
                    period_end=target.period_end,
                    origin_edge=route[0],
                    target_edge=from_edge,
                    exit_edge=route[-1],
                )
            )
            vehicle_index += 1

    return sorted(routes, key=lambda item: (item.depart, item.vehicle_id))


def downstream_terminal_path(
    edges: dict[str, Edge],
    graph: dict[str, list[str]],
    start_edge: str,
    max_edges: int = 18,
    forbidden_pairs: set[tuple[str, str]] | None = None,
) -> list[str]:
    forbidden = forbidden_pairs or set()
    path = [start_edge]
    seen = {start_edge}
    current = start_edge
    for _ in range(max_edges - 1):
        next_edges = []
        for edge_id in graph.get(current, []):
            if (
                edge_id not in seen
                and edge_id in edges
                and edge_id not in next_edges
                and (current, edge_id) not in forbidden
            ):
                next_edges.append(edge_id)
        if not next_edges:
            break
        current = max(next_edges, key=lambda edge_id: edges[edge_id].length)
        path.append(current)
        seen.add(current)
    return path


def upstream_terminal_path(
    edges: dict[str, Edge],
    graph: dict[str, list[str]],
    start_edge: str,
    max_edges: int = 18,
    forbidden_pairs: set[tuple[str, str]] | None = None,
) -> list[str]:
    reverse = build_reverse_graph(graph)
    forbidden = forbidden_pairs or set()
    path = [start_edge]
    seen = {start_edge}
    current = start_edge
    for _ in range(max_edges - 1):
        previous_edges = []
        for edge_id in reverse.get(current, []):
            if (
                edge_id not in seen
                and edge_id in edges
                and edge_id not in previous_edges
                and (edge_id, current) not in forbidden
            ):
                previous_edges.append(edge_id)
        if not previous_edges:
            break
        current = max(previous_edges, key=lambda edge_id: edges[edge_id].length)
        path.append(current)
        seen.add(current)
    return list(reversed(path))


def find_route_templates(
    edges: dict[str, Edge],
    graph: dict[str, list[str]],
    origins: list[str],
    exits: list[str],
    target_edges: list[str],
    seed: int,
    avoid_edges: set[str] | None = None,
    preferred_edges: list[tuple[str, int]] | None = None,
    max_edges: int = 160,
) -> list[tuple[str, str, str, tuple[str, ...], float]]:
    rng = random.Random(seed)
    templates: list[tuple[str, str, str, tuple[str, ...], float]] = []
    valid_targets = [edge_id for edge_id in target_edges if edge_id in edges]
    avoid = set(avoid_edges or set()) - set(valid_targets)
    templates_per_target = max(8, min(24, 72 // max(len(valid_targets), 1)))

    for target_edge in valid_targets:
        target_templates: list[tuple[str, str, str, tuple[str, ...], float]] = []
        exit_paths: list[tuple[str, list[str]]] = []
        for preferred_edge, weight in preferred_edges or []:
            if preferred_edge == target_edge or preferred_edge not in edges or preferred_edge in avoid:
                continue
            path = shortest_path(edges, graph, target_edge, preferred_edge, max_edges=max_edges)
            if not path or len(path) < 2:
                continue
            terminal_path = downstream_terminal_path(edges, graph, preferred_edge)
            preferred_path = path + terminal_path[1:]
            if any(edge_id in avoid for edge_id in preferred_path):
                continue
            for _ in range(weight):
                exit_paths.append((preferred_path[-1], preferred_path))

        shuffled_exits = list(exits)
        rng.shuffle(shuffled_exits)
        for exit_edge in shuffled_exits:
            if exit_edge == target_edge:
                continue
            path = shortest_path(edges, graph, target_edge, exit_edge, max_edges=max_edges)
            if path and len(path) >= 2:
                if any(edge_id in avoid for edge_id in path):
                    continue
                exit_paths.append((exit_edge, path))
            if len(exit_paths) >= 18:
                break
        if not exit_paths:
            terminal_path = downstream_terminal_path(edges, graph, target_edge)
            exit_paths.append((terminal_path[-1], terminal_path))

        shuffled_origins = list(origins)
        rng.shuffle(shuffled_origins)
        for origin_edge in shuffled_origins:
            if origin_edge == target_edge:
                path_to_target = [target_edge]
            else:
                path_to_target = shortest_path(edges, graph, origin_edge, target_edge, max_edges=max_edges)
                if not path_to_target or len(path_to_target) < 2:
                    continue
            exit_edge, path_to_exit = rng.choice(exit_paths)
            route = tuple(path_to_target + path_to_exit[1:])
            if any(edge_id in avoid for edge_id in route):
                continue
            distance = route_length(edges, list(route))
            if distance < 120.0:
                continue
            target_templates.append((origin_edge, target_edge, exit_edge, route, distance))
            if len(target_templates) >= templates_per_target:
                break
        templates.extend(target_templates)

    return templates


def generate_flow_matched_routes(
    edges: dict[str, Edge],
    graph: dict[str, list[str]],
    flow_targets: list[FlowTarget],
    segment_mapping: dict[str, list[str]],
    seed: int,
    avoid_edges: set[str] | None = None,
    preferred_edges: list[tuple[str, int]] | None = None,
) -> list[VehicleRoute]:
    rng = random.Random(seed)
    origins, exits = find_boundary_edges(edges, graph)
    if not origins:
        raise RuntimeError("No boundary origin edges were found.")
    if not exits:
        raise RuntimeError("No boundary exit edges were found.")

    templates_by_segment: dict[str, list[tuple[str, str, str, tuple[str, ...], float]]] = {}
    for segment_id in sorted({target.segment_id for target in flow_targets}):
        target_edges = segment_mapping.get(segment_id, [])
        templates = find_route_templates(
            edges,
            graph,
            origins,
            exits,
            target_edges,
            seed + int(segment_id) if segment_id.isdigit() else seed,
            avoid_edges,
            preferred_edges,
        )
        if not templates:
            raise RuntimeError(f"No valid boundary-start routes pass segment {segment_id}.")
        templates_by_segment[segment_id] = templates

    routes: list[VehicleRoute] = []
    vehicle_index = 0
    for target in flow_targets:
        templates = templates_by_segment[target.segment_id]
        interval = max(target.period_end - target.period_start, 1.0)
        for index in range(target.vehicle_count):
            origin_edge, target_edge, exit_edge, route, distance = rng.choice(templates)
            depart = target.period_start + interval * (index + rng.random()) / target.vehicle_count
            routes.append(
                VehicleRoute(
                    vehicle_id=f"veh_{vehicle_index:05d}",
                    depart=depart,
                    route=route,
                    distance=distance,
                    segment_id=target.segment_id,
                    source_image=target.source_image,
                    period_start=target.period_start,
                    period_end=target.period_end,
                    origin_edge=origin_edge,
                    target_edge=target_edge,
                    exit_edge=exit_edge,
                )
            )
            vehicle_index += 1

    return sorted(routes, key=lambda item: (item.depart, item.vehicle_id))


def generate_routes(
    edges: dict[str, Edge],
    graph: dict[str, list[str]],
    vehicle_count: int,
    begin: float,
    end: float,
    seed: int,
) -> list[VehicleRoute]:
    rng = random.Random(seed)
    candidates = [
        edge.edge_id
        for edge in edges.values()
        if edge.length >= 20.0 and graph.get(edge.edge_id)
    ]
    if len(candidates) < 2:
        raise RuntimeError("Not enough connected edges to generate routes.")

    routes: list[VehicleRoute] = []
    seen: set[tuple[str, ...]] = set()
    attempts = 0
    max_attempts = vehicle_count * 200

    while len(routes) < vehicle_count and attempts < max_attempts:
        attempts += 1
        start = rng.choice(candidates)
        goal = rng.choice(candidates)
        if start == goal:
            continue
        path = shortest_path(edges, graph, start, goal, max_edges=42)
        if not path or len(path) < 4:
            continue
        distance = route_length(edges, path)
        if distance < 500.0:
            continue
        key = tuple(path)
        if key in seen and rng.random() < 0.7:
            continue
        seen.add(key)
        depart = begin + (end - begin) * len(routes) / max(vehicle_count, 1)
        depart += rng.uniform(0, max(1.0, (end - begin) / max(vehicle_count, 1) * 0.45))
        routes.append(
            VehicleRoute(
                vehicle_id=f"veh_{len(routes):04d}",
                depart=depart,
                route=tuple(path),
                distance=distance,
                origin_edge=path[0],
                target_edge=goal,
                exit_edge=path[-1],
            )
        )

    if not routes:
        raise RuntimeError("No valid routes were generated from the current network.")
    return routes


def write_route_file(path: Path, routes: list[VehicleRoute]) -> None:
    root = ET.Element("routes")
    ET.SubElement(
        root,
        "vType",
        {
            "id": "car",
            "vClass": "passenger",
            "accel": "2.60",
            "decel": "4.50",
            "sigma": "0.50",
            "length": "5.00",
            "minGap": "2.50",
            "maxSpeed": "16.67",
            "color": "0,128,255",
        },
    )
    for route_item in sorted(routes, key=lambda item: (item.depart, item.vehicle_id)):
        vehicle = ET.SubElement(
            root,
            "vehicle",
            {
                "id": route_item.vehicle_id,
                "type": "car",
                "depart": f"{route_item.depart:.2f}",
                "departLane": "best",
                "departSpeed": "max",
            },
        )
        ET.SubElement(vehicle, "route", {"edges": " ".join(route_item.route)})

    tree = ET.ElementTree(root)
    ET.indent(tree, space="    ")
    tree.write(path, encoding="utf-8", xml_declaration=True)


def write_route_summary_csv(path: Path, routes: list[VehicleRoute]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "vehicle_id",
                "depart_s",
                "segment_id",
                "source_image",
                "period_start_s",
                "period_end_s",
                "origin_edge",
                "target_edge",
                "exit_edge",
                "edge_count",
                "distance_m",
                "route_edges",
            ]
        )
        for route_item in sorted(routes, key=lambda item: (item.depart, item.vehicle_id)):
            writer.writerow(
                [
                    route_item.vehicle_id,
                    f"{route_item.depart:.2f}",
                    route_item.segment_id,
                    route_item.source_image,
                    f"{route_item.period_start:.0f}",
                    f"{route_item.period_end:.0f}",
                    route_item.origin_edge,
                    route_item.target_edge,
                    route_item.exit_edge,
                    len(route_item.route),
                    f"{route_item.distance:.2f}",
                    " ".join(route_item.route),
                ]
            )


def write_flow_match_summary_csv(path: Path, targets: list[FlowTarget], routes: list[VehicleRoute]) -> None:
    actual: dict[tuple[str, float, float], int] = defaultdict(int)
    for route_item in routes:
        if route_item.segment_id:
            actual[(route_item.segment_id, route_item.period_start, route_item.period_end)] += 1

    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "segment_id",
                "source_image",
                "period_start_s",
                "period_end_s",
                "target_vehicle_count",
                "generated_vehicle_count",
                "difference",
            ]
        )
        for target in targets:
            generated = actual.get((target.segment_id, target.period_start, target.period_end), 0)
            writer.writerow(
                [
                    target.segment_id,
                    target.source_image,
                    f"{target.period_start:.0f}",
                    f"{target.period_end:.0f}",
                    target.vehicle_count,
                    generated,
                    generated - target.vehicle_count,
                ]
            )


def write_sumocfg(path: Path, net_file: str, route_file: str, begin: float, end: float) -> None:
    root = ET.Element(
        "sumoConfiguration",
        {
            "xmlns:xsi": "http://www.w3.org/2001/XMLSchema-instance",
            "xsi:noNamespaceSchemaLocation": "http://sumo.dlr.de/xsd/sumoConfiguration.xsd",
        },
    )
    input_node = ET.SubElement(root, "input")
    ET.SubElement(input_node, "net-file", {"value": net_file})
    ET.SubElement(input_node, "route-files", {"value": route_file})
    time_node = ET.SubElement(root, "time")
    ET.SubElement(time_node, "begin", {"value": f"{begin:.0f}"})
    ET.SubElement(time_node, "end", {"value": f"{end:.0f}"})
    processing = ET.SubElement(root, "processing")
    ET.SubElement(processing, "ignore-route-errors", {"value": "true"})

    tree = ET.ElementTree(root)
    ET.indent(tree, space="    ")
    tree.write(path, encoding="utf-8", xml_declaration=True)


def main() -> None:
    os.chdir(ROOT)

    parser = argparse.ArgumentParser(description="Generate road edge and traffic route files for the current SUMO net.")
    parser.add_argument("--net", type=Path, default=Path("moren/map.net.xml"))
    parser.add_argument("--edges-csv", type=Path)
    parser.add_argument("--routes", type=Path, default=Path("moren/traffic.rou.xml"))
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--sumocfg", type=Path, default=Path("moren/map.sumocfg"))
    parser.add_argument("--flow-csv", type=Path)
    parser.add_argument(
        "--movement-flow",
        action="append",
        default=[],
        help="Excel movement flow spec: segment_id:junction_id:xlsx_path",
    )
    parser.add_argument(
        "--movement-scenario",
        choices=sorted(SCENARIO_TITLES),
        default="morning",
        help="Scenario section to read from movement-flow Excel files.",
    )
    parser.add_argument(
        "--background-ratio",
        type=float,
        default=0.75,
        help="Whole-map network vehicles as a ratio of target movement vehicles.",
    )
    parser.add_argument(
        "--background-vehicles",
        type=int,
        help="Explicit whole-map background vehicle count. Overrides --background-ratio.",
    )
    parser.add_argument(
        "--no-background",
        action="store_true",
        help="Disable whole-map background traffic when using movement-flow Excel files.",
    )
    parser.add_argument("--segment-map", type=Path, default=Path("segment_mapping.csv"))
    parser.add_argument("--avoid-edges", type=Path, default=Path("route_avoid_edges.csv"))
    parser.add_argument("--preferred-edges", type=Path, default=Path("route_preferred_edges.csv"))
    parser.add_argument("--flow-summary", type=Path)
    parser.add_argument("--ignore-flow", action="store_true")
    parser.add_argument("--vehicles", type=int, default=800)
    parser.add_argument("--begin", type=float, default=0.0)
    parser.add_argument("--end", type=float, default=3600.0)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    edges, graph = parse_net(args.net)
    begin = args.begin
    end = args.end
    flow_targets: list[FlowTarget] = []
    if args.movement_flow:
        movement_targets: list[MovementFlowTarget] = []
        for spec in args.movement_flow:
            segment_id, junction_id, flow_path = parse_movement_flow_spec(spec)
            movement_targets.extend(
                load_movement_flow_targets(
                    flow_path,
                    segment_id,
                    junction_id,
                    args.movement_scenario,
                )
            )
        begin = min(target.period_start for target in movement_targets)
        end = max(target.period_end for target in movement_targets)
        routes = generate_movement_matched_routes(args.net, edges, graph, movement_targets, args.seed)
        if not args.no_background:
            background_count = (
                args.background_vehicles
                if args.background_vehicles is not None
                else int(round(len(routes) * max(args.background_ratio, 0.0)))
            )
            if background_count > 0:
                monitored_pairs = set(
                    load_movement_templates(
                        args.net,
                        edges,
                        movement_junctions_from_targets(movement_targets),
                    ).values()
                )
                routes.extend(
                    generate_background_routes(
                        edges,
                        graph,
                        background_count,
                        begin,
                        end,
                        args.seed + 1009,
                        monitored_pairs,
                        len(routes),
                        profile_routes=routes,
                    )
                )
                routes = sorted(routes, key=lambda item: (item.depart, item.vehicle_id))
    elif not args.ignore_flow and args.flow_csv and args.flow_csv.exists():
        flow_targets = load_flow_targets(args.flow_csv)
        segment_mapping = load_segment_mapping(args.segment_map)
        avoid_edges = load_avoid_edges(args.avoid_edges)
        preferred_edges = load_preferred_edges(args.preferred_edges)
        routes = generate_flow_matched_routes(
            edges,
            graph,
            flow_targets,
            segment_mapping,
            args.seed,
            avoid_edges,
            preferred_edges,
        )
        begin = min(target.period_start for target in flow_targets)
        end = max(target.period_end for target in flow_targets)
    else:
        routes = generate_routes(edges, graph, args.vehicles, args.begin, args.end, args.seed)

    if args.edges_csv:
        write_road_edges_csv(args.edges_csv, edges, graph)
    write_route_file(args.routes, routes)
    if args.summary:
        write_route_summary_csv(args.summary, routes)
    if flow_targets and args.flow_summary:
        write_flow_match_summary_csv(args.flow_summary, flow_targets, routes)
    write_sumocfg(args.sumocfg, args.net.name, args.routes.name, begin, end)

    print(f"Generated {len(routes)} vehicles.")


if __name__ == "__main__":
    main()
