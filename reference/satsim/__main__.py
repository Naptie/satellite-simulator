"""CLI entry points:
    python -m satsim generate [-c config.yaml] [--duration-days N] [--start EPOCH] [--seed S]
    python -m satsim inject   [-c config.yaml] --load Satellite_SimData_XXX.csv
"""
import argparse
import json
import os
import sys
import time


def _resolve(cfg, p):
    if p is None or os.path.isabs(p):
        return p
    return os.path.join(cfg["_cfg_dir"], p)


def cmd_generate(args, cfg):
    import pandas as pd  # noqa: F401  (ensures consistent import order w/ notebook)
    from . import gen

    if args.duration_days is not None:
        cfg["run"]["duration_days"] = args.duration_days
    if args.start is not None:
        cfg["run"]["start_epoch"] = args.start
    if args.seed is not None:
        cfg["run"]["seed"] = args.seed
    if args.dt is not None:
        cfg["run"]["dt"] = args.dt

    t0 = time.time()
    df, out_csv = gen.generate(cfg)
    dt = time.time() - t0
    labels = [c for c in df.columns if c.startswith(('GPS_', 'OBC_', 'CIM_', 'BMM_', 'IMU', 'Reaction', 'Magnetic', 'Magnetometer', 'ADS_', 'ADCS_', 'PV_'))]
    print(f"Generated {out_csv}")
    print(f"  rows={len(df)}  cols={df.shape[1]}  wall={dt:.1f}s  dt={cfg['run']['dt']}s  days={cfg['run']['duration_days']}")
    if len(df):
        print(f"  sim window: {df['YYYY-mm-ddTHH:MM:SS (Satellite)'].iloc[0]} .. {df['YYYY-mm-ddTHH:MM:SS (Satellite)'].iloc[-1]}")
    else:
        print("  WARNING: 0 rows - duration too short (fractional days are truncated)")
    return 0


def cmd_inject(args, cfg):
    from . import faults

    fixes = dict(cfg["faults"]["fixes"])
    if args.no_fixes:
        fixes = {k: False for k in fixes}
    load = args.load or cfg["faults"]["load_filename"]
    if not load:
        print("ERROR: no --load CSV given and faults.load_filename unset in config", file=sys.stderr)
        return 2
    load = _resolve(cfg, load)
    outdir = _resolve(cfg, cfg["output"]["dir"])
    os.makedirs(outdir, exist_ok=True)
    out_csv = os.path.join(outdir, cfg["faults"]["output_prefix"] + os.path.basename(load))

    t0 = time.time()
    satstate, stats = faults.inject(load, out_csv, cfg["faults"], fixes, dt=cfg["run"]["dt"])
    wall = time.time() - t0

    print(f"Wrote {out_csv}")
    print(f"  rows={stats['datasize']}  cols={satstate.shape[1]}  wall={wall:.1f}s")
    print(f"  injections offered={stats['n_sequences_offered']} applied={stats['n_applied']} skipped(past end)={stats['n_skipped']}")
    print(f"  label columns: {len(faults.ERROR_LABELS)}")
    counts = {k: int((satstate[k] == True).sum() if satstate[k].dtype == bool else satstate[k].astype(str).eq('True').sum())
              for k in faults.ERROR_LABELS}
    nz = {k: v for k, v in counts.items() if v > 0}
    print(f"  faults with non-zero rows: {len(nz)}/{len(counts)}")
    for k, v in sorted(nz.items(), key=lambda x: -x[1]):
        print(f"    {k:38s} {v}")
    zero = [k for k, v in counts.items() if v == 0]
    if zero:
        print(f"  ZERO-count faults: {zero}")
    with open(out_csv + '.inject_stats.json', 'w') as f:
        json.dump({"stats": {k: v for k, v in stats.items() if k != 'by_type'},
                   "row_counts": counts, "fixes": fixes}, f, indent=1)
    return 0


def cmd_thin(args, cfg):
    import pandas as pd
    from .emulate_missing import emulate_missing
    df = pd.read_csv(_resolve(cfg, args.load), low_memory=False)
    out = emulate_missing(df, args.fraction, seed=args.seed)
    outpath = args.out or _resolve(cfg, args.load).replace(".csv", f"_{int(round(args.fraction * 100))}percent_missing.csv")
    out.to_csv(outpath, index=False)
    tel_nan = out[[c for c in out.columns if out[c].dtype != bool]].isna().mean().mean()
    print(f"Wrote {outpath}: {out.shape[0]} rows, overall NaN fraction {out.isna().mean().mean():.4f} (telemetry approx {tel_nan:.4f}, target {args.fraction})")
    return 0


def cmd_batch(args, cfg):
    from . import gen
    if args.duration_days is not None:
        cfg["run"]["duration_days"] = args.duration_days
    outs = []
    for i, start in enumerate(args.starts):
        cfg["run"]["start_epoch"] = start
        if cfg["run"].get("seed") is not None:
            cfg["run"]["seed"] = (cfg["run"].get("seed") or 0) + i  # vary seed per epoch if seeded
        df, out_csv = gen.generate(cfg)
        print(f"[batch {i + 1}/{len(args.starts)}] {start} -> {out_csv} ({len(df)} rows)")
        outs.append(out_csv)
    print(f"batch complete: {len(outs)} CSVs")
    return 0


def main(argv=None):
    from .config import load_config
    ap = argparse.ArgumentParser(prog="satsim", description="LUMELITE-4 telemetry simulator + fault injector")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("-c", "--config", default=None, help="config.yaml path")
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", parents=[common], help="run telemetry generation")
    g.add_argument("--duration-days", type=float, default=None)
    g.add_argument("--start", default=None, help="naive epoch, e.g. 2024-04-22T00:00:00")
    g.add_argument("--dt", type=int, default=None, help="sample step seconds")
    g.add_argument("--seed", type=int, default=None)

    i = sub.add_parser("inject", parents=[common], help="inject faults into a generated CSV")
    i.add_argument("--load", default=None, help="generated CSV path")
    i.add_argument("--no-fixes", action="store_true", help="reproduce notebook bug semantics")

    t = sub.add_parser("thin", parents=[common], help="emulate missing telemetry data")
    t.add_argument("--load", required=True)
    t.add_argument("--fraction", type=float, required=True, help="target NaN fraction of telemetry cells, e.g. 0.1")
    t.add_argument("--out", default=None, help="output CSV (default: <load stem>_<pct>percent_missing.csv)")
    t.add_argument("--seed", type=int, default=None)

    b = sub.add_parser("batch", parents=[common], help="multiple start epochs -> multiple CSVs")
    b.add_argument("--starts", nargs="+", required=True, help="list of naive epochs, e.g. 2024-04-22T00:00:00 ...")
    b.add_argument("--duration-days", type=float, default=None)

    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.cmd == "generate":
        return cmd_generate(args, cfg)
    if args.cmd == "inject":
        return cmd_inject(args, cfg)
    if args.cmd == "thin":
        return cmd_thin(args, cfg)
    return cmd_batch(args, cfg)


if __name__ == "__main__":
    sys.exit(main())
