from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from generate_road_and_traffic import (
    DEFAULT_SEED,
    generate_flow_matched_routes,
    generate_routes,
    load_flow_targets,
    load_avoid_edges,
    load_preferred_edges,
    load_segment_mapping,
    parse_net,
    write_flow_match_summary_csv,
    write_road_edges_csv,
    write_route_file,
    write_route_summary_csv,
    write_sumocfg,
)


def find_sumo_binary(prefer_gui: bool, explicit: str | None = None) -> str | None:
    if explicit:
        return explicit

    names = ["sumo-gui.exe", "sumo.exe"] if prefer_gui else ["sumo.exe", "sumo-gui.exe"]
    for name in names:
        found = shutil.which(name)
        if found:
            return found

    candidates: list[Path] = []
    sumo_home = os.environ.get("SUMO_HOME")
    if sumo_home:
        candidates.extend(Path(sumo_home) / "bin" / name for name in names)

    for base in (
        Path("H:/SUMO"),
        Path("C:/Program Files/Eclipse SUMO"),
        Path("C:/Program Files (x86)/Eclipse SUMO"),
        Path("D:/Program Files/Eclipse SUMO"),
    ):
        candidates.extend(base / "bin" / name for name in names)

    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return None


def build_files(
    net: Path,
    edges_csv: Path | None,
    routes_xml: Path,
    routes_csv: Path | None,
    sumocfg: Path,
    flow_csv: Path | None,
    segment_map: Path,
    avoid_edges_csv: Path,
    preferred_edges_csv: Path,
    flow_summary: Path | None,
    vehicles: int,
    begin: float,
    end: float,
    seed: int,
) -> None:
    edges, graph = parse_net(net)
    flow_targets = []
    if flow_csv and flow_csv.exists():
        flow_targets = load_flow_targets(flow_csv)
        segment_mapping = load_segment_mapping(segment_map)
        avoid_edges = load_avoid_edges(avoid_edges_csv)
        preferred_edges = load_preferred_edges(preferred_edges_csv)
        routes = generate_flow_matched_routes(
            edges,
            graph,
            flow_targets,
            segment_mapping,
            seed,
            avoid_edges,
            preferred_edges,
        )
        begin = min(target.period_start for target in flow_targets)
        end = max(target.period_end for target in flow_targets)
    else:
        routes = generate_routes(edges, graph, vehicles, begin, end, seed)

    if edges_csv:
        write_road_edges_csv(edges_csv, edges, graph)
    write_route_file(routes_xml, routes)
    if routes_csv:
        write_route_summary_csv(routes_csv, routes)
    if flow_targets and flow_summary:
        write_flow_match_summary_csv(flow_summary, flow_targets, routes)
    write_sumocfg(sumocfg, net.name, routes_xml.name, begin, end)


def run_sumo(sumo_bin: str, config: Path, step_length: float, delay: float) -> int:
    command = [sumo_bin, "-c", str(config), "--step-length", str(step_length), "--xml-validation", "never"]
    if "sumo-gui" in Path(sumo_bin).name.lower() and delay > 0:
        command.extend(["--delay", str(delay)])
    env = os.environ.copy()
    sumo_path = Path(sumo_bin).resolve()
    if sumo_path.parent.name.lower() == "bin" and "SUMO_HOME" not in env:
        env["SUMO_HOME"] = str(sumo_path.parent.parent)
    return subprocess.call(command, env=env)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate traffic files and run the SUMO simulation.")
    parser.add_argument("--net", type=Path, default=Path("moren/map.net.xml"))
    parser.add_argument("--edges-csv", type=Path)
    parser.add_argument("--routes", type=Path, default=Path("moren/traffic.rou.xml"))
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--sumocfg", type=Path, default=Path("moren/map.sumocfg"))
    parser.add_argument("--flow-csv", type=Path)
    parser.add_argument("--segment-map", type=Path, default=Path("segment_mapping.csv"))
    parser.add_argument("--avoid-edges", type=Path, default=Path("route_avoid_edges.csv"))
    parser.add_argument("--preferred-edges", type=Path, default=Path("route_preferred_edges.csv"))
    parser.add_argument("--flow-summary", type=Path)
    parser.add_argument("--ignore-flow", action="store_true", help="Generate random vehicles instead of using flow data.")
    parser.add_argument("--vehicles", type=int, default=800)
    parser.add_argument("--begin", type=float, default=0.0)
    parser.add_argument("--end", type=float, default=3600.0)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--step-length", type=float, default=1.0)
    parser.add_argument("--delay", type=float, default=20.0, help="GUI delay in milliseconds between simulation steps.")
    parser.add_argument("--nogui", action="store_true", help="Use sumo.exe instead of sumo-gui.exe.")
    parser.add_argument("--generate-only", action="store_true", help="Only generate files; do not start SUMO.")
    parser.add_argument("--skip-generate", action="store_true", help="Run existing map.sumocfg without regenerating traffic.")
    parser.add_argument("--sumo-bin", help="Path to sumo-gui.exe or sumo.exe.")
    args = parser.parse_args()

    workspace = Path(__file__).resolve().parent
    os.chdir(workspace)

    if not args.net.exists():
        print(f"Missing net file: {args.net.resolve()}", file=sys.stderr)
        return 1

    if not args.skip_generate:
        build_files(
            args.net,
            args.edges_csv,
            args.routes,
            args.summary,
            args.sumocfg,
            None if args.ignore_flow else args.flow_csv,
            args.segment_map,
            args.avoid_edges,
            args.preferred_edges,
            args.flow_summary,
            args.vehicles,
            args.begin,
            args.end,
            args.seed,
        )

    if args.generate_only:
        print("Generated.")
        return 0

    sumo_bin = find_sumo_binary(prefer_gui=not args.nogui, explicit=args.sumo_bin)
    if not sumo_bin:
        print("SUMO not found.", file=sys.stderr)
        return 1

    return run_sumo(sumo_bin, args.sumocfg, args.step_length, args.delay)


if __name__ == "__main__":
    raise SystemExit(main())
