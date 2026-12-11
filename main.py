#!/usr/bin/env python3
"""Entry point for the Modular 6-DOF Tethered Sensor Design Studio & Simulator."""

import argparse
import copy
import os
import matplotlib.pyplot as plt

from aerodynamics import resolve_rig_positions
from config import DEFAULT_CONFIG
from dynamics import run_selected_scenarios
from exporter import export_outer_shape_csv, export_simulation_csvs
from geometry import build_parametric_geometry, load_geometry_from_cad, load_geometry_from_ork
from plots import (
    print_console_report,
    show_3d_viewer_window,
    show_dynamic_modes_window,
    show_static_stability_window,
    show_time_histories_window,
)
from studio import DesignStudioGUI


def main():
    parser = argparse.ArgumentParser(description="Modular 6-DOF Tethered Sensor Design Studio")
    parser.add_argument("--ork", type=str, default=None, help="Path to OpenRocket (.ork) file")
    parser.add_argument("--step", type=str, default=None, help="Path to .step/.stp/.stl CAD file")
    parser.add_argument("--demo", action="store_true", help="Use built-in parametric sensor")
    parser.add_argument("--tow-mode", type=str, choices=["4point", "bridle", "side", "single"], default=None)
    parser.add_argument("--cg", type=float, default=None, help="CG from nose tip (m)")
    parser.add_argument("--tow-ahead", type=float, default=None, help="Shortcut: sets apex & side lugs at x_cg - tow_ahead (m)")
    parser.add_argument("--x-apex", type=float, default=None, help="Absolute apex / 1-Pt x from nose (m)")
    parser.add_argument("--x-top-fwd", type=float, default=None, help="Absolute Top-1 lug x from nose (m)")
    parser.add_argument("--x-top-aft", type=float, default=None, help="Absolute Top-2 lug x from nose (m, can be < cg)")
    parser.add_argument("--x-side", type=float, default=None, help="Absolute side lugs x from nose (m)")
    parser.add_argument("--n-fins", type=int, default=None, help="Fin count (4 or 6)")
    parser.add_argument("--c-r", type=float, default=None, help="Fin root chord (m)")
    parser.add_argument("--c-t", type=float, default=None, help="Fin tip chord (m)")
    parser.add_argument("--s-fin", type=float, default=None, help="Fin semispan (m, max 0.040)")
    parser.add_argument("--x-le", type=float, default=None, help="Fin root LE from nose (m)")
    parser.add_argument("--sweep", type=float, default=None, help="Fin LE sweep angle (deg)")
    parser.add_argument("--v-tunnel", type=float, default=None, help="Wind-tunnel speed in km/h (default 70.0)")
    parser.add_argument("--turn-radius", type=float, default=None, help="Turn & loop radius in meters (default 40.0)")
    parser.add_argument("--turn-exit", type=float, default=None, help="Turn roll-out duration (s)")
    parser.add_argument("--cli-sim", type=str, default=None, help="Skip studio & run comma-separated sims: loop,exit,flight,tunnel")
    parser.add_argument("--cli-plots", type=str, default="", help="With --cli-sim, open comma-separated plots: static,modes,time,3d")
    parser.add_argument("--export-csv", type=str, default=None, help="Export outer shape & simulation CSVs using this filename prefix")
    args = parser.parse_args()

    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if args.tow_mode is not None: cfg["tow_mode"] = args.tow_mode
    if args.cg is not None: cfg["x_cg"] = args.cg
    if args.n_fins is not None: cfg["override_n_fins"] = args.n_fins
    if args.c_r is not None: cfg["override_c_r"] = args.c_r
    if args.c_t is not None: cfg["override_c_t"] = args.c_t
    if args.s_fin is not None: cfg["override_s"] = args.s_fin
    if args.x_le is not None: cfg["override_x_le_root"] = args.x_le
    if args.sweep is not None: cfg["override_sweep_deg"] = args.sweep
    if args.v_tunnel is not None: cfg["V_tunnel_kmph"] = args.v_tunnel
    if args.turn_radius is not None:
        cfg["turn_radius_m"] = args.turn_radius
        cfg["loop_turn_radius_m"] = args.turn_radius
    if args.turn_exit is not None: cfg["turn_exit_s"] = args.turn_exit
    if args.export_csv is not None: cfg["export_prefix"] = args.export_csv

    input_path = args.ork or args.step
    if input_path is None and not args.demo and os.path.exists("babydragon.ork"):
        input_path = "babydragon.ork"

    if input_path and not args.demo:
        if input_path.lower().endswith(".ork"):
            print(f"[ORK] Loading {input_path} ...")
            geom = load_geometry_from_ork(input_path, cfg)
        else:
            print(f"[CAD] Loading {input_path} ...")
            geom = load_geometry_from_cad(input_path, cfg)
    else:
        print("[DEMO] Using built-in parametric sensor.")
        geom = build_parametric_geometry(cfg)

    if cfg["x_cg"] is None:
        cfg["x_cg"] = geom.ork_cg_override if geom.ork_cg_override is not None else 0.45 * geom.L

    if args.tow_ahead is not None:
        cfg["x_apex_m"] = cfg["x_cg"] - args.tow_ahead
        cfg["x_side_lug_m"] = cfg["x_cg"] - args.tow_ahead
    if args.x_apex is not None: cfg["x_apex_m"] = args.x_apex
    if args.x_top_fwd is not None: cfg["x_top_fwd_m"] = args.x_top_fwd
    if args.x_top_aft is not None: cfg["x_top_aft_m"] = args.x_top_aft
    if args.x_side is not None: cfg["x_side_lug_m"] = args.x_side
    resolve_rig_positions(geom, cfg)

    if args.cli_sim:
        scens = [s.strip() for s in args.cli_sim.split(",") if s.strip()]
        p_set = set(p.strip().lower() for p in args.cli_plots.split(",") if p.strip())
        res = run_selected_scenarios(
            geom, cfg, scens,
            compute_modes=("modes" in p_set or not p_set),
            run_transients=("time" in p_set or "3d" in p_set or args.export_csv is not None or not p_set),
        )
        print_console_report(res, cfg)
        if args.export_csv:
            sf = export_outer_shape_csv(geom, cfg, f"{args.export_csv}_outer_shape.csv")
            tfs = export_simulation_csvs(res, args.export_csv)
            print("[CSV] Exported:", [sf] + tfs)
        if "static" in p_set: show_static_stability_window(res, cfg)
        if "modes" in p_set: show_dynamic_modes_window(res)
        if "time" in p_set: show_time_histories_window(res, cfg)
        if "3d" in p_set: show_3d_viewer_window(res, cfg)
        if p_set:
            plt.show()
    else:
        _gui = DesignStudioGUI(geom, cfg)
        plt.show()


if __name__ == "__main__":
    main()