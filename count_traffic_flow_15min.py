from __future__ import annotations

import argparse
import math
import os
import shutil
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_SUMO_HOME = Path("H:/SUMO")
DEFAULT_INTERVAL_SECONDS = 15 * 60

TARGET_JUNCTIONS = {
    "7": ("10216079796", "11094579900"),
    "8": ("7445137593",),
    "10": ("8889955586",),
}

SCENARIOS = (
    {
        "name": "morning",
        "label": "早高峰",
        "folder": ROOT / "morning",
        "config": ROOT / "morning" / "map_morning.sumocfg",
        "net": ROOT / "morning" / "map_morning.net.xml",
        "routes": ROOT / "morning" / "traffic_morning.rou.xml",
        "log": ROOT / "morning" / "traffic_flow_15min.log",
    },
    {
        "name": "common",
        "label": "平峰",
        "folder": ROOT / "common",
        "config": ROOT / "common" / "map_average.sumocfg",
        "net": ROOT / "common" / "map_average.net.xml",
        "routes": ROOT / "common" / "traffic_average.rou.xml",
        "log": ROOT / "common" / "traffic_flow_15min.log",
    },
    {
        "name": "night",
        "label": "晚高峰",
        "folder": ROOT / "night",
        "config": ROOT / "night" / "map_night.sumocfg",
        "net": ROOT / "night" / "map_night.net.xml",
        "routes": ROOT / "night" / "traffic_night.rou.xml",
        "log": ROOT / "night" / "traffic_flow_15min.log",
    },
)

TURN_LABELS = {
    "s": "直行",
    "r": "右转",
    "l": "左转",
    "t": "掉头",
    "L": "左转",
    "R": "右转",
}


@dataclass(frozen=True, order=True)
class Movement:
    segment_id: str
    junction_id: str
    approach: str
    turn: str
    from_edge: str
    to_edge: str


def parse_seconds(value: str | None, default: int) -> int:
    if value is None:
        return default
    try:
        return int(float(value))
    except ValueError:
        return default


def format_hhmm(seconds: int) -> str:
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    return f"{hours:02d}:{minutes:02d}"


def find_sumo_binary(explicit: str | None = None) -> str:
    if explicit:
        return explicit

    found = shutil.which("sumo.exe") or shutil.which("sumo")
    if found:
        return found

    sumo_home = Path(os.environ.get("SUMO_HOME", str(DEFAULT_SUMO_HOME)))
    for name in ("sumo.exe", "sumo"):
        for candidate in (sumo_home / "bin" / name, sumo_home / name):
            if candidate.exists():
                return str(candidate)

    raise RuntimeError("Cannot find sumo.exe. Set SUMO_HOME or pass --sumo-bin.")


def import_traci():
    sumo_home = Path(os.environ.get("SUMO_HOME", str(DEFAULT_SUMO_HOME)))
    tools = sumo_home / "tools"
    if tools.exists():
        sys.path.insert(0, str(tools))
    import traci  # type: ignore

    return traci


def load_config_time(config_path: Path) -> tuple[int, int]:
    root = ET.parse(config_path).getroot()
    begin = 0
    end = 7200
    time_node = root.find("time")
    if time_node is not None:
        begin_node = time_node.find("begin")
        end_node = time_node.find("end")
        begin = parse_seconds(begin_node.get("value") if begin_node is not None else None, 0)
        end = parse_seconds(end_node.get("value") if end_node is not None else None, 7200)
    return begin, end


def lane_shapes(root: ET.Element) -> dict[str, list[tuple[float, float]]]:
    shapes: dict[str, list[tuple[float, float]]] = {}
    for edge in root.findall("edge"):
        if edge.get("function"):
            continue
        for lane in edge.findall("lane"):
            if lane.get("index") != "0":
                continue
            points: list[tuple[float, float]] = []
            for item in lane.get("shape", "").split():
                try:
                    x_text, y_text = item.split(",", 1)
                    points.append((float(x_text), float(y_text)))
                except ValueError:
                    continue
            if len(points) >= 2:
                shapes[edge.get("id", "")] = points
    return shapes


def approach_label(edge_id: str, shapes: dict[str, list[tuple[float, float]]]) -> str:
    points = shapes.get(edge_id)
    if not points:
        return "未知进口"

    x1, y1 = points[0]
    x2, y2 = points[-1]
    angle = (math.degrees(math.atan2(y2 - y1, x2 - x1)) + 360) % 360

    if 45 <= angle < 135:
        return "南进口"
    if 135 <= angle < 225:
        return "东进口"
    if 225 <= angle < 315:
        return "北进口"
    return "西进口"


def load_movements(net_path: Path) -> tuple[list[Movement], dict[tuple[str, str], Movement]]:
    root = ET.parse(net_path).getroot()
    shapes = lane_shapes(root)
    junction_to_segment = {
        junction_id: segment_id
        for segment_id, junctions in TARGET_JUNCTIONS.items()
        for junction_id in junctions
    }

    by_pair: dict[tuple[str, str], Movement] = {}
    for connection in root.findall("connection"):
        junction_id = connection.get("tl", "")
        segment_id = junction_to_segment.get(junction_id)
        if not segment_id:
            continue

        from_edge = connection.get("from", "")
        to_edge = connection.get("to", "")
        key = (from_edge, to_edge)
        if key in by_pair:
            continue

        movement = Movement(
            segment_id=segment_id,
            junction_id=junction_id,
            approach=approach_label(from_edge, shapes),
            turn=TURN_LABELS.get(connection.get("dir", ""), connection.get("dir", "未知")),
            from_edge=from_edge,
            to_edge=to_edge,
        )
        by_pair[key] = movement

    return sorted(set(by_pair.values())), by_pair


def count_from_routes(
    route_path: Path,
    movements_by_pair: dict[tuple[str, str], Movement],
    interval_seconds: int,
    begin: int,
    end: int,
) -> Counter[tuple[int, Movement]]:
    counts: Counter[tuple[int, Movement]] = Counter()
    root = ET.parse(route_path).getroot()
    for vehicle in root.findall("vehicle"):
        depart = parse_seconds(vehicle.get("depart"), 0)
        if depart < begin or depart >= end:
            continue
        route = vehicle.find("route")
        if route is None:
            continue
        edges = route.get("edges", "").split()
        period = begin + ((depart - begin) // interval_seconds) * interval_seconds
        for from_edge, to_edge in zip(edges, edges[1:]):
            movement = movements_by_pair.get((from_edge, to_edge))
            if movement:
                counts[(period, movement)] += 1
    return counts


def count_from_simulation(
    config_path: Path,
    movements_by_pair: dict[tuple[str, str], Movement],
    interval_seconds: int,
    begin: int,
    end: int,
    sumo_bin: str,
) -> Counter[tuple[int, Movement]]:
    traci = import_traci()
    counts: Counter[tuple[int, Movement]] = Counter()
    route_indices: dict[str, int] = {}

    traci.start(
        [
            sumo_bin,
            "-c",
            str(config_path),
            "--step-length",
            "1",
            "--xml-validation",
            "never",
            "--no-step-log",
            "true",
            "--no-warnings",
            "true",
        ]
    )
    try:
        while traci.simulation.getMinExpectedNumber() > 0:
            traci.simulationStep()
            current_time = int(traci.simulation.getTime())
            if current_time >= end:
                break
            for vehicle_id in traci.vehicle.getIDList():
                route = traci.vehicle.getRoute(vehicle_id)
                index = traci.vehicle.getRouteIndex(vehicle_id)
                if index < 0:
                    continue

                previous = route_indices.get(vehicle_id)
                route_indices[vehicle_id] = index
                if previous is None or index <= previous:
                    continue

                if current_time < begin:
                    continue
                period = begin + ((current_time - begin) // interval_seconds) * interval_seconds
                for route_index in range(previous, min(index, len(route) - 1)):
                    movement = movements_by_pair.get((route[route_index], route[route_index + 1]))
                    if movement:
                        counts[(period, movement)] += 1
    finally:
        traci.close(False)

    return counts


def write_log(
    log_path: Path,
    scenario_label: str,
    mode: str,
    interval_seconds: int,
    begin: int,
    end: int,
    movements: list[Movement],
    counts: Counter[tuple[int, Movement]],
) -> None:
    periods = list(range(begin, end, interval_seconds))
    totals_by_segment: Counter[str] = Counter()
    for (_, movement), count in counts.items():
        totals_by_segment[movement.segment_id] += count

    with log_path.open("w", encoding="utf-8", newline="") as file:
        file.write(f"# {scenario_label} 15分钟路口方向车流量统计\n")
        file.write(f"# 统计方式: {'仿真实际通过时刻' if mode == 'sim' else '车辆发车时刻'}\n")
        file.write("# 一辆车经过多个目标路口会分别计数。\n")
        file.write("# 路段7包含路口10216079796和11094579900；路段8包含7445137593；路段10包含8889955586。\n")
        for segment_id in sorted(TARGET_JUNCTIONS, key=int):
            file.write(f"# 路段{segment_id}合计: {totals_by_segment[segment_id]}\n")
        file.write(
            "period_start_s\tperiod_end_s\ttime_range\tsegment_id\tjunction_id\t"
            "approach\tturn\tfrom_edge\tto_edge\tcount\n"
        )

        for period in periods:
            period_end = min(period + interval_seconds, end)
            time_range = f"{format_hhmm(period)}-{format_hhmm(period_end)}"
            for movement in movements:
                file.write(
                    f"{period}\t{period_end}\t{time_range}\t{movement.segment_id}\t"
                    f"{movement.junction_id}\t{movement.approach}\t{movement.turn}\t"
                    f"{movement.from_edge}\t{movement.to_edge}\t{counts[(period, movement)]}\n"
                )


def selected_scenarios(names: set[str]) -> list[dict[str, object]]:
    if not names:
        return list(SCENARIOS)
    selected = [scenario for scenario in SCENARIOS if str(scenario["name"]) in names]
    missing = names - {str(scenario["name"]) for scenario in selected}
    if missing:
        raise SystemExit(f"Unknown scenario: {', '.join(sorted(missing))}")
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description="Count traffic flow through route 7, 8, and 10 intersections every 15 minutes.")
    parser.add_argument("--mode", choices=("sim", "route"), default="route", help="sim counts actual crossing time; route counts vehicle depart time.")
    parser.add_argument("--interval", type=int, default=DEFAULT_INTERVAL_SECONDS, help="Counting interval in seconds.")
    parser.add_argument("--sumo-bin", help="Path to sumo.exe.")
    parser.add_argument("--scenario", action="append", choices=("morning", "common", "night"), help="Limit to one scenario; can be repeated.")
    args = parser.parse_args()

    sumo_bin = find_sumo_binary(args.sumo_bin) if args.mode == "sim" else ""

    for scenario in selected_scenarios(set(args.scenario or [])):
        config_path = Path(scenario["config"])
        net_path = Path(scenario["net"])
        route_path = Path(scenario["routes"])
        log_path = Path(scenario["log"])

        begin, end = load_config_time(config_path)
        movements, movements_by_pair = load_movements(net_path)
        if args.mode == "sim":
            counts = count_from_simulation(config_path, movements_by_pair, args.interval, begin, end, sumo_bin)
        else:
            counts = count_from_routes(route_path, movements_by_pair, args.interval, begin, end)
        write_log(log_path, str(scenario["label"]), args.mode, args.interval, begin, end, movements, counts)
        print(f"Wrote {log_path.relative_to(ROOT)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
