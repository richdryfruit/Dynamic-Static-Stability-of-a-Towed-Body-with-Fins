"""Interactive Design Studio: Exact multi-vertex OpenRocket fin dragging, lugs & Full Loop."""

import copy
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import RadioButtons, CheckButtons, Button, Slider

from aerodynamics import build_bridle_rig, compute_aero_breakdown, resolve_rig_positions
from config import LABEL_TO_MODE, MODE_LABELS
from dynamics import run_selected_scenarios
from exporter import export_outer_shape_csv, export_simulation_csvs
from geometry import ExtractedGeometry, rebuild_geometry_with_fins
from optimizer import optimize_design
from plots import (
    print_console_report,
    show_3d_viewer_window,
    show_dynamic_modes_window,
    show_static_stability_window,
    show_time_histories_window,
)


class DesignStudioGUI:
    def __init__(self, base_geom: ExtractedGeometry, cfg: Dict):
        self.base_geom = base_geom
        self.orig_geom = copy.deepcopy(base_geom)
        self.cfg = resolve_rig_positions(base_geom, copy.deepcopy(cfg))
        self.orig_cfg = copy.deepcopy(self.cfg)
        self.n_fins = base_geom.n_fins
        self.fin_outer_pts = base_geom.fin_outer_pts.copy()
        self.last_results: Optional[Dict] = None
        self.drag_target: Optional[Tuple[str, object]] = None
        self._lock = False
        self._build_window()

    def _current_geom(self, rebuild_mesh: bool = False) -> ExtractedGeometry:
        return rebuild_geometry_with_fins(
            self.base_geom, self.n_fins,
            self.base_geom.c_r, self.base_geom.c_t, self.base_geom.s,
            self.base_geom.x_le_root, self.base_geom.sweep_deg,
            rebuild_mesh=rebuild_mesh, outer_pts_xr=self.fin_outer_pts,
        )

    def _build_window(self):
        self.fig = plt.figure("Tethered Sensor Design Studio (Exact .ork Fin Shape)", figsize=(14.8, 8.6))
        self.ax = self.fig.add_axes([0.05, 0.30, 0.55, 0.63])

        L_mm, R_mm = self.base_geom.L * 1000.0, self.base_geom.R * 1000.0
        s_cap_mm = self.cfg["max_fin_span_m"] * 1000.0

        self.ax.set_xlim(-15.0, L_mm + 25.0)
        self.ax.set_ylim(-(R_mm + s_cap_mm + 16.0), R_mm + 205.0)
        self.ax.set_aspect("equal", adjustable="box")
        self.ax.set_xlabel("Axial Coordinate x from Nose Tip (mm)", fontweight="bold")
        self.ax.set_ylabel("Radial / Vertical (mm)", fontweight="bold")
        self.ax.set_title("Exact .ork Fin Polygon (Drag Any Fin Vertex or Bridle Lug on Grid)", fontsize=10, fontweight="bold")
        self.ax.minorticks_on()
        self.ax.grid(True, which="major", alpha=0.45)
        self.ax.grid(True, which="minor", alpha=0.18, ls=":")

        xs_mm, rs_mm = self.base_geom.xs_prof * 1000.0, self.base_geom.rs_prof * 1000.0
        self.ax.fill_between(xs_mm, -rs_mm, rs_mm, color="#d9e2ec", edgecolor="#334e68", lw=1.4, zorder=2)
        self.ax.axhline(0.0, color="#627d98", ls="-.", lw=0.8)
        self.ax.axvline(self.cfg["x_cg"] * 1000.0, color="#0050b3", ls=":", lw=1.1, alpha=0.7)
        self.ax.axhline(R_mm + s_cap_mm, color="#c92a2a", ls="--", lw=1.0)
        self.ax.text(4.0, R_mm + s_cap_mm + 3.0, f"Max Semispan Cap ({s_cap_mm:.0f} mm)", color="#c92a2a", fontsize=8)

        self.cg_dot, = self.ax.plot([self.cfg["x_cg"] * 1000.0], [0.0], "o", color="#0050b3", ms=9, zorder=7, label="CG")
        self.cp_dot, = self.ax.plot([0.0], [0.0], "o", color="#e03131", ms=9, zorder=7, label="Exact CP")

        init_poly_mm = self.base_geom.fin_poly_xr * 1000.0
        self.fin_poly = plt.Polygon(init_poly_mm, closed=True, facecolor="#4dabf7", alpha=0.55, edgecolor="#1864ab", lw=2.0, zorder=4)
        self.fin_ghost = plt.Polygon(init_poly_mm, closed=True, facecolor="#a5d8ff", alpha=0.25, edgecolor="#74c0fc", ls="--", zorder=3)
        self.ax.add_patch(self.fin_poly)
        self.ax.add_patch(self.fin_ghost)
        self.fin_handles, = self.ax.plot([], [], "o", color="#ffec99", markeredgecolor="#d9480f", markeredgewidth=2.0, ms=8.5, zorder=8, label="Fin Pts")

        self.apex_dot, = self.ax.plot([], [], "^", color="#2b8a3e", markeredgecolor="black", ms=10, zorder=9, label="Apex")
        self.top1_dot, = self.ax.plot([], [], "s", color="#2f9e44", markeredgecolor="black", ms=8.5, zorder=9, label="Top-1 Lug")
        self.top2_dot, = self.ax.plot([], [], "s", color="#f08c00", markeredgecolor="black", ms=8.5, zorder=9, label="Top-2 Lug")
        self.side_dot, = self.ax.plot([], [], "D", color="#ae3ec9", markeredgecolor="black", ms=8.5, zorder=9, label="Side Lugs")
        self.bridle_lines = [self.ax.plot([], [], lw=1.8, zorder=6)[0] for _ in range(4)]
        self.main_stub, = self.ax.plot([], [], lw=2.2, color="black", zorder=6)
        self.ax.legend(loc="upper right", fontsize=7.3, ncol=2)

        ax_info = self.fig.add_axes([0.05, 0.03, 0.55, 0.21], facecolor="#f8f9fa")
        ax_info.set_xticks([])
        ax_info.set_yticks([])
        self.info_txt = ax_info.text(0.015, 0.93, "", va="top", ha="left", family="monospace", fontsize=8.1)

        ax_m = self.fig.add_axes([0.62, 0.74, 0.175, 0.19], facecolor="#f1f5f9")
        ax_m.set_title("Towline Mode", fontsize=9, fontweight="bold", pad=4)
        m_list = list(MODE_LABELS.values())
        self.radio_mode = RadioButtons(ax_m, m_list, active=m_list.index(MODE_LABELS[self.cfg["tow_mode"]]))

        ax_nf = self.fig.add_axes([0.62, 0.61, 0.175, 0.10], facecolor="#f1f5f9")
        ax_nf.set_title("Fin Count", fontsize=9, fontweight="bold", pad=4)
        self.radio_nf = RadioButtons(ax_nf, ["4 Fins (45° X)", "6 Fins (30° clk)"], active=1 if self.n_fins == 6 else 0)

        ax_sc = self.fig.add_axes([0.81, 0.72, 0.175, 0.21], facecolor="#fff9db")
        ax_sc.set_title("1. Scenarios to Run", fontsize=9, fontweight="bold", pad=4)
        self.chk_scen = CheckButtons(
            ax_sc,
            [
                f"Full Loop ({self.cfg['loop_straight_len_m']:.0f}m+{self.cfg['loop_turn_radius_m']:.0f}mR)",
                f"Turn->Str ({self.cfg['turn_radius_m']:.0f}mR)",
                f"Straight {self.cfg['V_flight_kmph']:.0f} km/h",
                f"Tunnel {self.cfg['V_tunnel_kmph']:.0f} km/h",
            ],
            [True, False, False, False],
        )

        ax_pl = self.fig.add_axes([0.81, 0.50, 0.175, 0.19], facecolor="#e7f5ff")
        ax_pl.set_title("2. Graphs / Views", fontsize=9, fontweight="bold", pad=4)
        self.chk_plots = CheckButtons(
            ax_pl,
            ["Static Stability", "Dynamic Modes", "Time Histories", "3D CAD Viewer"],
            [True, True, True, False],
        )

        def mk_sl(y_p, lbl, vmin, vmax, vini, vst, col="#1c7ed6"):
            return Slider(self.fig.add_axes([0.71, y_p, 0.25, 0.024]), lbl, vmin, vmax, valinit=vini, valstep=vst, color=col)

        self.sl_apex = mk_sl(0.425, "Apex/1Pt x(mm) ", 0.0, L_mm, self.cfg["x_apex_m"] * 1000.0, 0.5, "#2b8a3e")
        self.sl_top1 = mk_sl(0.382, "Top-1 Lug x(mm)", 0.0, L_mm, self.cfg["x_top_fwd_m"] * 1000.0, 0.5, "#2f9e44")
        self.sl_top2 = mk_sl(0.339, "Top-2 Lug x(mm)", 0.0, L_mm, self.cfg["x_top_aft_m"] * 1000.0, 0.5, "#f08c00")
        self.sl_side = mk_sl(0.296, "Side Lugs x(mm)", 0.0, L_mm, self.cfg["x_side_lug_m"] * 1000.0, 0.5, "#ae3ec9")
        self.sl_h = mk_sl(0.253, "Apex Height(mm)", 20.0, 220.0, self.cfg["bridle_height_m"] * 1000.0, 1.0, "#1c7ed6")

        self.btn_run = Button(self.fig.add_axes([0.62, 0.175, 0.365, 0.055]), "RUN SELECTED SIMS & OPEN CHECKED GRAPHS", color="#b2f2bb", hovercolor="#8ce99a")
        self.btn_opt = Button(self.fig.add_axes([0.62, 0.11, 0.365, 0.05]), "Auto-Optimize Fins & Towpoint (6-DOF)", color="#fff3bf", hovercolor="#ffec99")
        self.btn_csv = Button(self.fig.add_axes([0.62, 0.045, 0.18, 0.05]), "Export CSV (Shape+Sim)", color="#d0ebff", hovercolor="#a5d8ff")
        self.btn_rst = Button(self.fig.add_axes([0.81, 0.045, 0.175, 0.05]), "Reset Defaults", color="#e9ecef", hovercolor="#dee2e6")

        self.radio_mode.on_clicked(self._on_mode)
        self.radio_nf.on_clicked(self._on_nfins)
        for sl in (self.sl_apex, self.sl_top1, self.sl_top2, self.sl_side, self.sl_h):
            sl.on_changed(self._on_slider)
        self.btn_run.on_clicked(self._on_run)
        self.btn_opt.on_clicked(self._on_opt)
        self.btn_csv.on_clicked(self._on_export_csv)
        self.btn_rst.on_clicked(self._on_reset)

        c1 = self.fig.canvas.mpl_connect("button_press_event", self._on_press)
        c2 = self.fig.canvas.mpl_connect("motion_notify_event", self._on_motion)
        c3 = self.fig.canvas.mpl_connect("button_release_event", self._on_release)
        self.fig._ui_refs = (
            self.radio_mode, self.radio_nf, self.chk_scen, self.chk_plots,
            self.sl_apex, self.sl_top1, self.sl_top2, self.sl_side, self.sl_h,
            self.btn_run, self.btn_opt, self.btn_csv, self.btn_rst, c1, c2, c3,
        )
        self._redraw(f"Loaded exact {self.base_geom.fin_type} fin ({len(self.fin_outer_pts)} outer pts, {len(self.base_geom.fin_poly_xr)} polygon verts).")

    def _selected_scenario_keys(self) -> List[str]:
        states = self.chk_scen.get_status()
        chosen = [k for k, on in zip(["loop", "exit", "flight", "tunnel"], states) if on]
        return chosen if chosen else ["loop"]

    def _active_lug_handles_mm(self) -> Dict[str, Tuple[float, float]]:
        mode = self.cfg["tow_mode"]
        h_mm = (self.base_geom.R + self.cfg["bridle_height_m"]) * 1000.0
        handles: Dict[str, Tuple[float, float]] = {}
        if mode == "single":
            xa = self.cfg["x_apex_m"]
            handles["apex"] = (xa * 1000.0, self.base_geom.r_at_x(xa) * 1000.0)
        else:
            handles["apex"] = (self.cfg["x_apex_m"] * 1000.0, h_mm)
            if mode in ("bridle", "4point"):
                x1, x2 = self.cfg["x_top_fwd_m"], self.cfg["x_top_aft_m"]
                handles["top1"] = (x1 * 1000.0, self.base_geom.r_at_x(x1) * 1000.0)
                handles["top2"] = (x2 * 1000.0, self.base_geom.r_at_x(x2) * 1000.0)
            if mode in ("side", "4point"):
                handles["side"] = (self.cfg["x_side_lug_m"] * 1000.0, 0.0)
        return handles

    def _redraw(self, note: str = ""):
        g_live = self._current_geom(rebuild_mesh=False)
        rig = build_bridle_rig(g_live, self.cfg)
        a_flt = compute_aero_breakdown(g_live, self.cfg["x_cg"], self.cfg["V_flight_kmph"] / 3.6, self.cfg)

        poly_mm = g_live.fin_poly_xr * 1000.0
        self.fin_poly.set_xy(poly_mm)
        ghost = poly_mm.copy()
        ghost[:, 1] *= -1.0
        self.fin_ghost.set_xy(ghost)
        outer_mm = self.fin_outer_pts * 1000.0
        self.fin_handles.set_data(outer_mm[:, 0], outer_mm[:, 1])
        self.cp_dot.set_data([a_flt["X_CP"] * 1000.0], [0.0])

        x_cg = self.cfg["x_cg"]
        apex_x = (x_cg - rig["r_J_nom_b"][0]) * 1000.0
        apex_y = -rig["r_J_nom_b"][2] * 1000.0
        mode = rig["mode"]

        leg_cols = {"Top-1": "#2f9e44", "Top-2": "#f08c00", "Port-Side": "#ae3ec9", "Stbd-Side": "#ae3ec9"}
        if mode != "single":
            for k, (name, rb) in enumerate(rig["lugs"]):
                lx, ly = (x_cg - rb[0]) * 1000.0, -rb[2] * 1000.0
                self.bridle_lines[k].set_color(leg_cols.get(name, "#2b8a3e"))
                self.bridle_lines[k].set_data([apex_x, lx], [apex_y, ly])
            for k in range(len(rig["lugs"]), 4):
                self.bridle_lines[k].set_data([], [])
            self.apex_dot.set_data([apex_x], [apex_y])
            self.main_stub.set_data([apex_x, apex_x], [apex_y, apex_y + 40.0])
        else:
            for ln in self.bridle_lines:
                ln.set_data([], [])
            sx = self.cfg["x_apex_m"] * 1000.0
            sy = self.base_geom.r_at_x(self.cfg["x_apex_m"]) * 1000.0
            self.apex_dot.set_data([sx], [sy])
            self.main_stub.set_data([sx, sx], [sy, sy + 72.0])

        handles = self._active_lug_handles_mm()
        self.top1_dot.set_data([handles["top1"][0]], [handles["top1"][1]]) if "top1" in handles else self.top1_dot.set_data([], [])
        self.top2_dot.set_data([handles["top2"][0]], [handles["top2"][1]]) if "top2" in handles else self.top2_dot.set_data([], [])
        self.side_dot.set_data([handles["side"][0]], [handles["side"][1]]) if "side" in handles else self.side_dot.set_data([], [])

        def rel_str(x_m: float) -> str:
            d = (x_cg - x_m) * 1000.0
            return f"{x_m*1000:.1f}mm ({d:+.1f})"

        legs_txt = " | ".join(f"{n}:{L_k*1000:.1f}mm" for (n, _), L_k in zip(rig["lugs"], rig["leg_lengths"]))
        self.info_txt.set_text(
            f"EXACT FIN | N={self.n_fins} ({g_live.fin_type}, A={a_flt['S_fin_one']*1e4:.1f}cm², MAC={a_flt['mac']*1000:.1f}mm, s_exp={a_flt['s_exp']*1000:.1f}mm)\n"
            f"STATIC    | X_CP={a_flt['X_CP']*1000:.1f}mm (X_fin={a_flt['X_fins']*1000:.1f}mm) | SM_aero={a_flt['SM_aero_cal']:.2f} cal | CNa_fin={a_flt['CN_alpha_fins']:.2f}, CNa_bt={a_flt['CN_alpha_bt']:.2f}\n"
            f"LUGS      | Apex={rel_str(rig['x_apex_m'])} | Top-1={rel_str(rig['x_top_fwd_m'])} | Top-2={rel_str(rig['x_top_aft_m'])} | Side={rel_str(rig['x_side_lug_m'])}\n"
            f"CUTS      | {rig['mode']:<6} | L_main={rig['L_main']*1000:.1f}mm | {legs_txt}\n"
            f"STATUS    | {note}"
        )
        self.fig.canvas.draw_idle()

    def _on_press(self, ev):
        if ev.inaxes != self.ax or ev.button != 1:
            return
        click = np.array([ev.x, ev.y])
        best_dist, best_target = 15.0, None
        for key, (hx, hy) in self._active_lug_handles_mm().items():
            px = self.ax.transData.transform([hx, hy])
            d = float(np.hypot(px[0] - click[0], px[1] - click[1]))
            if d < best_dist:
                best_dist, best_target = d, ("lug", key)
        fin_px = self.ax.transData.transform(self.fin_outer_pts * 1000.0)
        fin_d = np.hypot(fin_px[:, 0] - click[0], fin_px[:, 1] - click[1])
        fi = int(np.argmin(fin_d))
        if fin_d[fi] < best_dist:
            best_target = ("fin", fi)
        self.drag_target = best_target

    def _on_motion(self, ev):
        if self.drag_target is None or ev.inaxes != self.ax or ev.xdata is None or ev.ydata is None:
            return
        kind, ident = self.drag_target
        xm, ym = float(ev.xdata) * 1e-3, float(ev.ydata) * 1e-3
        L, R, s_cap = self.base_geom.L, self.base_geom.R, self.cfg["max_fin_span_m"]

        if kind == "fin":
            fi = int(ident)
            last_i = len(self.fin_outer_pts) - 1
            x_min = max(self.base_geom.L_nose + 0.01, self.cfg["x_cg"] + 0.01)
            if fi == 0:
                xm = float(np.clip(xm, x_min, self.fin_outer_pts[last_i, 0] - 0.010))
                self.fin_outer_pts[0] = [xm, self.base_geom.r_at_x(xm)]
            elif fi == last_i:
                xm = float(np.clip(xm, self.fin_outer_pts[0, 0] + 0.010, L))
                self.fin_outer_pts[last_i] = [xm, self.base_geom.r_at_x(xm)]
            else:
                xm = float(np.clip(xm, x_min, L))
                rm = float(np.clip(ym, self.base_geom.r_at_x(xm) + 0.005, R + s_cap))
                self.fin_outer_pts[fi] = [xm, rm]
            self._redraw(f"Dragging fin vertex #{fi} to ({xm*1000:.1f} mm, {self.fin_outer_pts[fi,1]*1000:.1f} mm)...")
        else:
            x_clamped = float(np.clip(xm, 0.0, L))
            self._lock = True
            if ident == "apex":
                self.cfg["x_apex_m"] = x_clamped
                self.sl_apex.set_val(round(x_clamped * 2000.0) / 2.0)
                if self.cfg["tow_mode"] != "single":
                    h_new = float(np.clip(ym - R, 0.020, 0.220))
                    self.cfg["bridle_height_m"] = h_new
                    self.sl_h.set_val(round(h_new * 1000.0))
            elif ident == "top1":
                self.cfg["x_top_fwd_m"] = x_clamped
                self.sl_top1.set_val(round(x_clamped * 2000.0) / 2.0)
            elif ident == "top2":
                self.cfg["x_top_aft_m"] = x_clamped
                self.sl_top2.set_val(round(x_clamped * 2000.0) / 2.0)
            elif ident == "side":
                self.cfg["x_side_lug_m"] = x_clamped
                self.sl_side.set_val(round(x_clamped * 2000.0) / 2.0)
            self._lock = False
            self._redraw(f"Dragging {ident} to x = {x_clamped*1000:.1f} mm...")

    def _on_release(self, _ev):
        if self.drag_target is not None:
            self.drag_target = None
            self._redraw("Position updated. Click [RUN SELECTED] or [Export CSV].")

    def _on_mode(self, lbl: str):
        self.cfg["tow_mode"] = LABEL_TO_MODE[lbl]
        self._redraw(f"Rigging -> {lbl}.")

    def _on_nfins(self, lbl: str):
        self.n_fins = 6 if lbl.startswith("6") else 4
        self._redraw(f"Fin count -> {self.n_fins}.")

    def _on_slider(self, _val):
        if self._lock:
            return
        self.cfg["x_apex_m"] = self.sl_apex.val * 1e-3
        self.cfg["x_top_fwd_m"] = self.sl_top1.val * 1e-3
        self.cfg["x_top_aft_m"] = self.sl_top2.val * 1e-3
        self.cfg["x_side_lug_m"] = self.sl_side.val * 1e-3
        self.cfg["bridle_height_m"] = self.sl_h.val * 1e-3
        self._redraw("Bridle sliders updated.")

    def _on_run(self, _ev):
        scens = self._selected_scenario_keys()
        p_static, p_modes, p_time, p_3d = self.chk_plots.get_status()
        need_trans = bool(p_time or p_3d)
        self._redraw(f"Running {scens} (modes={p_modes}, 6-DOF={need_trans})...")
        plt.pause(0.01)

        g_new = self._current_geom(rebuild_mesh=p_3d)
        res = run_selected_scenarios(g_new, self.cfg, scens, compute_modes=p_modes, run_transients=need_trans)
        self.last_results = res
        print_console_report(res, self.cfg)

        if p_static:
            show_static_stability_window(res, self.cfg)
        if p_modes:
            show_dynamic_modes_window(res)
        if p_time:
            show_time_histories_window(res, self.cfg)
        if p_3d:
            show_3d_viewer_window(res, self.cfg)

        self._redraw(f"Done! Opened checked plots for {scens}.")

    def _on_opt(self, _ev):
        target = self._selected_scenario_keys()[0]
        opt_target = "exit" if target == "loop" else target
        self._redraw(f"Running 6-DOF optimizer on '{opt_target}' (2-4 s)...")
        plt.pause(0.01)
        g_cur = self._current_geom(rebuild_mesh=False)
        rec = optimize_design(g_cur, self.cfg, target_scenario=opt_target)
        self.last_results = rec["results"]
        print_console_report(rec["results"], rec["cfg"])

        if rec["improved"]:
            p = rec["params"]
            self.cfg = copy.deepcopy(rec["cfg"])
            self.n_fins = p["n_fins"]
            self.fin_outer_pts = rec["results"]["geom"].fin_outer_pts.copy()
            self._lock = True
            self.sl_apex.set_val(round(self.cfg["x_apex_m"] * 2000.0) / 2.0)
            self.sl_side.set_val(round(self.cfg["x_side_lug_m"] * 2000.0) / 2.0)
            self._lock = False
            self.radio_mode.set_active(list(MODE_LABELS.keys()).index(self.cfg["tow_mode"]))
            self.radio_nf.set_active(1 if self.n_fins == 6 else 0)
            self._redraw(f"APPLIED OPTIMAL: {p['n_fins']} fins ({p['c_r']*1000:.0f}/{p['c_t']*1000:.0f}mm), {p['tow_mode']} @ Apex={p['x_apex_m']*1000:.1f}mm")
        else:
            self._redraw("Current design already beats searched candidates (see console).")

    def _on_export_csv(self, _ev):
        g_cur = self._current_geom(rebuild_mesh=False)
        prefix = self.cfg["export_prefix"]
        shape_file = export_outer_shape_csv(g_cur, self.cfg, f"{prefix}_outer_shape.csv")
        sim_files = export_simulation_csvs(self.last_results, prefix)
        all_files = [shape_file] + sim_files
        print("[CSV] Exported files:")
        for fp in all_files:
            print(f"  * {fp}")
        self._redraw(f"Saved {len(all_files)} CSV(s): {shape_file}")

    def _on_reset(self, _ev):
        self.cfg = copy.deepcopy(self.orig_cfg)
        self.n_fins = self.orig_geom.n_fins
        self.fin_outer_pts = self.orig_geom.fin_outer_pts.copy()
        self._lock = True
        self.sl_apex.set_val(self.cfg["x_apex_m"] * 1000.0)
        self.sl_top1.set_val(self.cfg["x_top_fwd_m"] * 1000.0)
        self.sl_top2.set_val(self.cfg["x_top_aft_m"] * 1000.0)
        self.sl_side.set_val(self.cfg["x_side_lug_m"] * 1000.0)
        self.sl_h.set_val(self.cfg["bridle_height_m"] * 1000.0)
        self._lock = False
        self.radio_mode.set_active(list(MODE_LABELS.keys()).index(self.cfg["tow_mode"]))
        self.radio_nf.set_active(1 if self.n_fins == 6 else 0)
        self._redraw("Reset to exact original .ork fin shape & defaults.")