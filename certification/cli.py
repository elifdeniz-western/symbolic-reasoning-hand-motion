"""Explicit-input certificate generation, exact replay and nominal angle reports."""
import argparse
import json
from pathlib import Path
from . import api
from .json_files import load, save, sha
from .records import proof_record, replay, source_hashes


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    a = sub.add_parser('angles', help='Compute nominal angles without Z3 or certification')
    a.add_argument('--pose', type=Path, required=True)
    a.add_argument('--output', type=Path)
    a = sub.add_parser('make-rom-input', help='Freeze a custom pose into an exact-input ROM task')
    a.add_argument('--pose', type=Path, required=True)
    a.add_argument('--joint', required=True)
    a.add_argument('--movement', choices=['fe','aa'], default='fe')
    a.add_argument('--radius-mm', default='0.5')
    a.add_argument('--edge-tolerance-mm', default='1')
    a.add_argument('--rom', nargs=2, metavar=('LOWER','UPPER'))
    a.add_argument('--output', type=Path, required=True)
    a = sub.add_parser('make-extension-input', help='Prepare a whole-hand or paired task from pose JSON files')
    a.add_argument('--kind', choices=['whole-hand','activation','co-movement'], required=True)
    a.add_argument('--pose',type=Path,required=True,help='Whole-hand pose or target pose')
    a.add_argument('--neutral',type=Path,help='Required for paired scores')
    a.add_argument('--finger',choices=list('TIMRL'),help='Finger whose score is evaluated')
    a.add_argument('--threshold',type=float,default=5.0)
    a.add_argument('--upper-bound',type=int,default=3)
    a.add_argument('--radius-mm',default='0.5')
    a.add_argument('--edge-tolerance-mm',default='1')
    a.add_argument('--output',type=Path,required=True)
    for name in ['certify-rom','certify-extensions']:
        a = sub.add_parser(name, help='Compute bounded-budget certificates from explicit JSON inputs')
        a.add_argument('--input', type=Path, required=True, help='One task or a list of tasks')
        a.add_argument('--id', help='Select one case_id or task id')
        a.add_argument('--limit', type=int, help='First N selected tasks; partial runs are not full-cohort results')
        a.add_argument('--max-nodes', type=int, default=31)
        a.add_argument('--bits', type=int, default=80)
        a.add_argument('--strategy', choices=['balanced','focused'], default='balanced')
        a.add_argument('--output-dir', type=Path, required=True, help='New directory; existing directories are rejected')
    a = sub.add_parser('replay', help='Verify source hashes, recompute enclosures and check tree coverage')
    a.add_argument('--input', type=Path, required=True, help='A certificate JSON created by this CLI')
    return p


def report_angles(args):
    """Calculate and optionally save a nominal report, without certification."""
    from handmotion import calculate_angles, load_pose

    pose = load_pose(args.pose)
    result = {"handedness": pose["handedness"], "angles": calculate_angles(pose)}
    if args.output:
        save(args.output, result)
    print(json.dumps(result, indent=2, allow_nan=False))


def prepare_rom(args):
    """Convert a pose and explicit settings into a reusable exact-input task."""
    result = api.make_rom_input(
        load(args.pose), args.joint, args.movement,
        args.radius_mm, args.edge_tolerance_mm, args.rom,
    )
    save(args.output, result)
    print(args.output)


def prepare_extension(args):
    """Prepare either a shared-pose bound or a neutral-to-target score task."""
    pose = load(args.pose)
    if args.kind == "whole-hand":
        result = api.make_whole_hand_input(
            pose, args.radius_mm, args.edge_tolerance_mm, args.upper_bound,
        )
    else:
        if not args.neutral or not args.finger:
            raise ValueError("Paired inputs require --neutral and --finger")
        kind = (
            "TARGET_ACTIVATION" if args.kind == "activation"
            else "OFF_TARGET_COMOVEMENT"
        )
        result = api.make_paired_input(
            load(args.neutral), pose, args.finger, kind,
            args.radius_mm, args.edge_tolerance_mm, args.threshold,
        )
    save(args.output, result)
    print(args.output)


def select_tasks(args):
    """Return the selected tasks and the size of the original input collection."""
    inputs = load(args.input)
    tasks = inputs if isinstance(inputs, list) else [inputs]
    total = len(tasks)
    if args.id:
        tasks = [task for task in tasks if task.get("case_id", task.get("id")) == args.id]
    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("--limit must be positive")
        tasks = tasks[:args.limit]
    if not tasks:
        raise ValueError("No matching tasks")
    return tasks, total


def run_certificates(args):
    """Run a bounded batch and keep every input, result and coverage record."""
    api.guard(args.max_nodes, args.bits)
    kind = "ROM" if args.command == "certify-rom" else "EXTENSION"
    tasks, total = select_tasks(args)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    protocol = {
        "input_sha256": sha(args.input),
        "input_cases": total,
        "selected_cases": len(tasks),
        "max_nodes": args.max_nodes,
        "bits": args.bits,
        "strategy": args.strategy,
        "source_sha256": source_hashes(),
        "kind": kind,
    }
    save(args.output_dir / "protocol.json", protocol)

    rows = []
    for index, task in enumerate(tasks, 1):
        name = f"case_{index:04d}.json"
        record = proof_record(task, kind, args.max_nodes, args.bits, args.strategy)
        save(args.output_dir / name, record)
        row = {
            "case_id": task.get("case_id", task.get("id", str(index))),
            "file": name,
            "status": record["result"]["status"],
            "nodes": record["result"]["nodes_visited"],
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    save(args.output_dir / "summary.json", {
        "attempted": len(rows),
        "certified": sum(row["status"] == "CERTIFIED" for row in rows),
        "cases": rows,
    })


def main():
    argument_parser = parser()
    args = argument_parser.parse_args()
    try:
        api.guard(1, 80)
        if args.command == "angles":
            report_angles(args)
        elif args.command == "make-rom-input":
            prepare_rom(args)
        elif args.command == "make-extension-input":
            prepare_extension(args)
        elif args.command == "replay":
            print(json.dumps(replay(load(args.input)), indent=2))
        else:
            run_certificates(args)
    except (ValueError, KeyError, FileNotFoundError, FileExistsError, AssertionError) as error:
        argument_parser.exit(2, f"Error: {error}\n")


if __name__ == '__main__':
    main()
