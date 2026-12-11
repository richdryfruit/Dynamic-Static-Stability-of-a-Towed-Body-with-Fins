"""On-demand visual plots: opens only the specific windows requested by the user."""

from typing import Dict

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import RadioButtons, Button, Slider
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from config import MODE_LABELS
from dynamics import quat_to_dcm


def print_console_report(res_pack: Dict, cfg: Dict):
    geom, rig = res_pack["geom"], res_pack["rig"]
    print("\n" + "=" * 96)
    print(f"REPORT | {MODE_LABELS[rig['mode']]} | {geom.n_fins} Fins ({geom.fin_type}, c_r={geom.c_r*1000:.1f}, c_t={geom.c_t*1000:.1f}, s={geom.s*1000:.1f} mm)")
    print("=" * 96)

    for sc_key, sc in res_pack["scenarios"].items():
        a, st, modes, tr = sc["aero"], sc["static"], sc["modes"], sc["trans"]
        print(f"\n--- {sc['label']} ---")
        print(f"  [STATIC]  X_CP={a['X_CP']*1000:.1f} mm | Aero SM={a['SM_aero_cal']:.2f} cal (CG±{cfg['delta_cg']*1000:.0f}mm: {a['SM_aero_aft_cg']:.2f}–{a['SM_aero_fwd_cg']:.2f} cal)")
        print(f"            Tethered SM_pitch={st['SM_pitch_eff_cal']:.2f} cal | SM_yaw={st['SM_yaw_eff_cal']:.2f} cal | Trim θ={st['theta_trim_deg']:+.1f}°, Trail γ={st['trail_trim_deg']:.1f}°")
        print(f"            Stiffness (N·m/rad): Pitch={st['K_pitch_tot']:.2f} (Aero {st['K_pitch_aero']:.2f} + Teth {st['K_pitch_tether']:.2f}) | "
              f"Yaw={st['K_yaw_tot']:.2f} | Roll={st['K_roll_tot']:.2f}")
        if modes:
            print("  [MODES]   Physical Rigid-Body Eigenmodes (scaled eigenvector participation):")
            for m in modes:
                if m["is_elastic"]:
                    continue
                p_str = ", ".join(f"{k}:{v:.0f}%" for k, v in m["part"].items() if v >= 10.0)
                print(f"            * {m['name']:<16} | ω_n={m['wn_rads']:5.2f} rad/s ({m['wn_hz']:4.2f} Hz) | ζ={m['zeta']:+.3f} | t_half={m['t_half']:5.2f}s | [{p_str}]")
        if tr is not None:
            print(f"  [6-DOF]   Duration={tr['t'][-1]:.1f}s | Max |Swing|={tr['max_swing']:.1f}° (Min Inboard={tr['min_swing_inboard']:+.1f}°) | Max |Pitch|={tr['max_pitch']:.1f}° | "
                  f"Max |Yaw|={tr['max_yaw']:.1f}° | Max |β|={tr['max_beta']:.1f}° | Max Twist={tr['max_twist']:.1f}° | Peak T={tr['peak_T_main']:.1f} N")
            for k, name in enumerate(tr["lug_names"]):
                print(f"            - {name:<10}: Peak={tr['peak_tensions'][k]:5.1f} N | Slack={tr['slack_pcts'][k]:4.1f}%")
    print("=" * 96 + "\n")


def show_static_stability_window(res_pack: Dict, cfg: Dict):
    sc = next(iter(res_pack["scenarios"].values()))
    a, st = sc["aero"], sc["static"]
    geom = res_pack["geom"]

    fig = plt.figure("Static Stability Analysis", figsize=(12.2, 4.6))
    fig.clf()
    ax1, ax2 = fig.subplots(1, 2)
    fig.suptitle(f"Accurate Static Stability — {sc['label']} ({MODE_LABELS[res_pack['rig']['mode']]})", fontweight="bold")

    d_cal = cfg["delta_cg"] / geom.D
    ax1.plot(a["alphas_deg"], a["sm_alpha"], lw=2.2, color="#1971c2", label="Aero SM(α) [body + fin stall]")
    ax1.fill_between(a["alphas_deg"], a["sm_alpha"] - d_cal, a["sm_alpha"] + d_cal, color="#1971c2", alpha=0.16, label=f"CG ±{cfg['delta_cg']*1000:.0f} mm Band")
    ax1.axhspan(1.0, 3.0, color="#2f9e44", alpha=0.12, label="Target Aero SM (1–3 cal)")
    ax1.set_xlabel("Angle of Attack α (deg)")
    ax1.set_ylabel("Aerodynamic Static Margin (calibers)")
    ax1.set_title(f"Nonlinear SM(α) | X_CP(0°)={a['X_CP']*1000:.1f} mm, η_N={a['eta_N']:.3f}")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    axes_lbl = ["Pitch (K_θ)", "Yaw (K_ψ)", "Roll (K_φ)"]
    aero_k = [st["K_pitch_aero"], st["K_yaw_aero"], st["K_roll_aero"]]
    teth_k = [st["K_pitch_tether"], st["K_yaw_tether"], st["K_roll_tether"]]
    idx = np.arange(3)
    ax2.bar(idx - 0.18, aero_k, 0.35, color="#339af0", label="Aerodynamic Stiffness (N·m/rad)")
    ax2.bar(idx + 0.18, teth_k, 0.35, color="#40c057", label="Bridle / Tether Stiffness (N·m/rad)")
    ax2.axhline(0.0, color="black", lw=1.0)
    ax2.set_xticks(idx, axes_lbl)
    ax2.set_ylabel("Restoring Stiffness (N·m/rad)")
    ax2.set_title(f"Trim θ={st['theta_trim_deg']:+.1f}° | SM_pitch={st['SM_pitch_eff_cal']:.2f}, SM_yaw={st['SM_yaw_eff_cal']:.2f}")
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.canvas.draw_idle()
    fig.show()


def show_dynamic_modes_window(res_pack: Dict):
    fig = plt.figure("Dynamic Stability (Linearized Modes)", figsize=(12.2, 4.8))
    fig.clf()
    ax1, ax2 = fig.subplots(1, 2)
    fig.suptitle(f"Dynamic Stability — {MODE_LABELS[res_pack['rig']['mode']]} ({res_pack['geom'].n_fins} Fins)", fontweight="bold")

    colors = ["#1f77b4", "#d62728", "#2ca02c", "#f08c00"]
    markers = ["o", "s", "^", "D"]
    bar_labels, bar_zetas, bar_cols = [], [], []

    for ci, (sc_key, sc) in enumerate(res_pack["scenarios"].items()):
        phys = [m for m in sc["modes"] if not m["is_elastic"]]
        re = [m["lambda"].real for m in phys]
        im = [m["lambda"].imag for m in phys]
        ax1.scatter(re, im, marker=markers[ci % 4], s=75, color=colors[ci % 4], label=sc["label"])
        ax1.scatter(re, [-v for v in im], marker=markers[ci % 4], s=75, color=colors[ci % 4])
        for m in phys:
            if m["wd_rads"] > 0.1:
                bar_labels.append(f"{sc_key}:{m['name'].split()[0]}\n({m['wn_hz']:.2f}Hz)")
                bar_zetas.append(m["zeta"])
                bar_cols.append(colors[ci % 4])

    ax1.axvline(0.0, color="black", lw=1.2, ls="--")
    ax1.set_xlabel("Real Part Re(λ) [1/s]  (< 0 = Stable)")
    ax1.set_ylabel("Imaginary Part Im(λ) [rad/s]")
    ax1.set_title("Rigid-Body Pole Map")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    if bar_labels:
        x_b = np.arange(len(bar_labels))
        ax2.bar(x_b, bar_zetas, color=bar_cols, alpha=0.85)
        ax2.axhline(0.10, color="green", ls="--", lw=1.0, label="ζ = 0.10 Reference")
        ax2.set_xticks(x_b, bar_labels, fontsize=8)
        ax2.set_ylabel("Damping Ratio ζ")
        ax2.set_title("Oscillatory Mode Damping Ratios")
        ax2.grid(True, axis="y", alpha=0.3)
        ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.canvas.draw_idle()
    fig.show()


def show_loop_track_window(res_pack: Dict, cfg: Dict):
    if "loop" not in res_pack["scenarios"] or res_pack["scenarios"]["loop"]["trans"] is None:
        return
    tr = res_pack["scenarios"]["loop"]["trans"]
    R_l = cfg["loop_turn_radius_m"]
    L_l = cfg["loop_straight_len_m"]

    fig = plt.figure(f"Full Racetrack Loop Ground Track ({L_l:.0f} m x {2*R_l:.0f} m)", figsize=(11.5, 4.4))
    fig.clf()
    ax = fig.add_subplot(111)
    ax.plot(tr["ac_x"], tr["ac_y"], color="black", lw=1.6, ls="--", label=f"Aircraft Path ({L_l:.0f}m Str + {R_l:.0f}mR Semicircles)")
    sc_pts = ax.scatter(tr["sens_wx"], tr["sens_wy"], c=np.abs(tr["swing_deg"]), cmap="plasma", s=14, label="Towed Sensor Path")
    cbar = fig.colorbar(sc_pts, ax=ax, pad=0.02)
    cbar.set_label("|Swing Angle| (deg)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("Ground Track X (m)")
    ax.set_ylabel("Ground Track Y (m)")
    ax.set_title(
        f"Full Mission Loop: {L_l:.0f} m Straight ({cfg['loop_straight_speed_mps']:.0f} m/s) + {R_l:.0f} m Radius Semicircle ({cfg['loop_turn_speed_mps']:.0f} m/s) x2",
        fontweight="bold",
    )
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.canvas.draw_idle()
    fig.show()


def show_time_histories_window(res_pack: Dict, cfg: Dict):
    fig = plt.figure("6-DOF Time Histories", figsize=(13.0, 8.5))
    fig.clf()
    ax = fig.subplots(3, 2, sharex=False)
    fig.suptitle(f"6-DOF Nonlinear Time Histories — {MODE_LABELS[res_pack['rig']['mode']]} ({res_pack['geom'].n_fins} Fins)", fontweight="bold")

    colors = ["#1f77b4", "#d62728", "#2ca02c", "#f08c00"]
    leg_colors = ["#2ca02c", "#9467bd", "#ff7f0e", "#17becf"]

    first_tr = None
    for ci, (sc_key, sc) in enumerate(res_pack["scenarios"].items()):
        tr = sc["trans"]
        if tr is None:
            continue
        if first_tr is None:
            first_tr = (sc_key, tr)
        col, lbl = colors[ci % 4], sc["label"]
        ax[0, 0].plot(tr["t"], tr["swing_deg"], lw=1.6, color=col, label=lbl)
        ax[0, 1].plot(tr["t"], tr["theta_deg"], lw=1.5, color=col, label=lbl)
        ax[1, 0].plot(tr["t"], tr["psi_err_deg"], lw=1.5, color=col, label=f"ψ ({sc_key})")
        ax[1, 0].plot(tr["t"], tr["beta_deg"], lw=1.1, ls="--", color=col, alpha=0.7, label=f"β ({sc_key})")
        ax[1, 1].plot(tr["t"], tr["phi_twist_deg"], lw=1.6, color=col, label=lbl)
        ax[2, 0].plot(tr["t"], tr["T_main_N"], lw=1.6, color=col, label=lbl)

        if sc_key == "exit":
            ax[0, 0].axvspan(0.0, cfg["turn_exit_s"], color="orange", alpha=0.14)
        elif sc_key == "loop" and "turn_windows" in tr:
            turn_lbl = f"{cfg['loop_turn_radius_m']:.0f}mR Turn"
            for ti, (ta, tb) in enumerate(tr["turn_windows"]):
                for r_i in range(3):
                    for c_i in range(2):
                        ax[r_i, c_i].axvspan(ta, tb, color="orange", alpha=0.13, label=(turn_lbl if (r_i == 0 and c_i == 0 and ti == 0) else None))

    if first_tr is not None:
        sc_name, tr0 = first_tr
        if len(tr0["lug_names"]) >= 2:
            for k, name in enumerate(tr0["lug_names"]):
                ax[2, 1].plot(tr0["t"], tr0["T_legs_N"][k], lw=1.3, color=leg_colors[k % 4], label=f"{name} T{k+1}")
            ax[2, 1].set_ylabel(f"Bridle Leg Tensions [{sc_name}] (N)")
        else:
            ax[2, 1].plot(tr0["t"], tr0["rates_dps"][0], lw=1.5, label="Roll Rate p (deg/s)")
            ax[2, 1].set_ylabel("Roll Rate p (deg/s)")

    for r, c, yl in [
        (0, 0, "Lateral Swing Angle (deg)"), (0, 1, "Pitch Angle θ (deg)"),
        (1, 0, "Yaw ψ & Sideslip β (deg)"), (1, 1, "Bridle Roll Twist φ - φ_swing (deg)"),
        (2, 0, "Main 2.98 mm Towline Tension (N)"),
    ]:
        ax[r, c].set_ylabel(yl)
        ax[r, c].grid(True, alpha=0.3)
        ax[r, c].legend(fontsize=7.5)
    ax[2, 0].set_xlabel("Time (s)")
    ax[2, 1].set_xlabel("Time (s)")
    ax[2, 1].grid(True, alpha=0.3)
    ax[2, 1].legend(fontsize=7.5, ncol=2)

    fig.tight_layout()
    fig.canvas.draw_idle()
    fig.show()

    if "loop" in res_pack["scenarios"]:
        show_loop_track_window(res_pack, cfg)


def show_3d_viewer_window(res_pack: Dict, cfg: Dict):
    datasets = {
        sc["label"]: {"res": sc["trans"], "is_turn_like": (sc_key in ("exit", "loop"))}
        for sc_key, sc in res_pack["scenarios"].items()
        if sc["trans"] is not None
    }
    if not datasets:
        return

    geom, rig = res_pack["geom"], res_pack["rig"]
    x_cg, scale_vis = cfg["x_cg"], 1.8
    v_body = np.column_stack([
        (x_cg - geom.vertices[:, 0]) * scale_vis,
        geom.vertices[:, 1] * scale_vis,
        geom.vertices[:, 2] * scale_vis,
    ])
    lugs_vis = [pos_b * scale_vis for _, pos_b in rig["lugs"]]

    fig = plt.figure("3D CAD Swing & Wind Viewer", figsize=(10.6, 7.0))
    fig.clf()
    ax = fig.add_axes([0.04, 0.14, 0.67, 0.78], projection="3d")

    L_t = cfg["L_tow_m"]
    y_lim = L_t * 1.02
    ax.set_xlim(-0.6, L_t * 0.95)
    ax.set_ylim(-y_lim, y_lim)
    ax.set_zlim(L_t * 1.15, -0.35)
    ax.set_xlabel("X Wind (+X) [m]")
    ax.set_ylabel("Y Lateral (+Y Outboard) [m]")
    ax.set_zlabel("Z Down (+Z) [m]")

    WX, WY, WZ = np.meshgrid(np.linspace(-0.45, L_t * 0.55, 3), np.linspace(-y_lim + 0.35, y_lim - 0.35, 3), np.linspace(0.15, L_t * 0.95, 3))
    ax.quiver(WX, WY, WZ, np.ones_like(WX), np.zeros_like(WY), np.zeros_like(WZ),
              length=0.42, normalize=True, color="#0077cc", alpha=0.35, arrow_length_ratio=0.30, label="Freestream Wind (+X)")
    ax.text(-0.45, 0.0, 0.05, "WIND -> (+X)", color="#005fa3", fontweight="bold", fontsize=9)

    tether_line, = ax.plot([], [], [], color="black", lw=2.0, label="2.98 mm Towline")
    leg_colors = ["#2ca02c", "#9467bd", "#e377c2", "#17becf"]
    leg_lines = [ax.plot([], [], [], color=leg_colors[k], lw=1.8)[0] for k in range(4)]
    rel_wind, = ax.plot([], [], [], color="#00a8e8", lw=2.4, label="Local Relative Wind")
    mesh_poly = Poly3DCollection([], alpha=0.88, facecolor="#2b7bba", edgecolor="#0f2c42", linewidths=0.25)
    ax.add_collection3d(mesh_poly)
    title_txt = ax.set_title("", fontsize=9.8, fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.5)

    keys = list(datasets.keys())
    st = {"key": keys[0], "fi": 0, "paused": False, "lock": False}

    def get_fidx():
        n = len(datasets[st["key"]]["res"]["t"])
        return list(range(0, n, max(1, n // 220)))

    st["fidx"] = get_fidx()

    def render(fi: int):
        res = datasets[st["key"]]["res"]
        fidx = st["fidx"]
        fi = int(np.clip(fi, 0, len(fidx) - 1))
        st["fi"] = fi
        idx = fidx[fi]
        p_i, v_air_i = res["pos"][:, idx], res["v_air_rel"][:, idx]
        R_ib = quat_to_dcm(res["quat"][:, idx])
        mesh_poly.set_verts(((v_body @ R_ib.T) + p_i)[geom.faces])

        phase_str = res["phases"][idx] if "phases" in res else ""
        in_turn = "Turn" in phase_str
        mesh_poly.set_facecolor("#ff7f0e" if in_turn else "#2b7bba")

        if len(lugs_vis) >= 2:
            p_J = p_i + scale_vis * (res["r_J"][:, idx] - p_i)
            tether_line.set_data([0.0, p_J[0]], [0.0, p_J[1]])
            tether_line.set_3d_properties([0.0, p_J[2]])
            for k in range(4):
                if k < len(lugs_vis):
                    p_l = p_i + R_ib @ lugs_vis[k]
                    leg_lines[k].set_data([p_J[0], p_l[0]], [p_J[1], p_l[1]])
                    leg_lines[k].set_3d_properties([p_J[2], p_l[2]])
                else:
                    leg_lines[k].set_data([], [])
                    leg_lines[k].set_3d_properties([])
        else:
            p_l = p_i + R_ib @ lugs_vis[0]
            tether_line.set_data([0.0, p_l[0]], [0.0, p_l[1]])
            tether_line.set_3d_properties([0.0, p_l[2]])

        u_air = v_air_i / max(1e-3, float(np.linalg.norm(v_air_i)))
        p_nose = p_i + R_ib @ np.array([x_cg * scale_vis, 0.0, 0.0])
        ws = p_nose - 0.55 * u_air
        rel_wind.set_data([ws[0], p_nose[0]], [ws[1], p_nose[1]])
        rel_wind.set_3d_properties([ws[2], p_nose[2]])
        title_txt.set_text(
            f"{st['key']} [{phase_str}] | t={res['t'][idx]:.2f}s | Swing={res['swing_deg'][idx]:+.1f}° | "
            f"Pitch={res['theta_deg'][idx]:+.1f}° | Twist={res['phi_twist_deg'][idx]:+.1f}°"
        )
        return [tether_line, *leg_lines, rel_wind, mesh_poly, title_txt]

    ax_rad = fig.add_axes([0.73, 0.58, 0.25, 0.24], facecolor="#f4f6f9")
    ax_rad.set_title("Simulated Scenarios", fontsize=9.5, fontweight="bold", pad=6)
    radio = RadioButtons(ax_rad, keys, active=0)
    btn_play = Button(fig.add_axes([0.73, 0.49, 0.25, 0.055]), "Pause / Play", color="#e8eef5")
    slider = Slider(fig.add_axes([0.12, 0.045, 0.56, 0.03]), "Frame ", 0, len(st["fidx"]) - 1, valinit=0, valstep=1)

    def on_pick(lbl):
        st["key"], st["fi"] = lbl, 0
        st["fidx"] = get_fidx()
        st["lock"] = True
        slider.valmax = len(st["fidx"]) - 1
        slider.ax.set_xlim(0, slider.valmax)
        slider.set_val(0)
        st["lock"] = False
        render(0)
        fig.canvas.draw_idle()

    radio.on_clicked(on_pick)
    btn_play.on_clicked(lambda _e: st.__setitem__("paused", not st["paused"]))
    slider.on_changed(lambda v: None if st["lock"] else (render(int(v)), fig.canvas.draw_idle()))

    def step(_f):
        if st["paused"]:
            return []
        fi = (st["fi"] + 1) % len(st["fidx"])
        art = render(fi)
        st["lock"] = True
        slider.set_val(fi)
        slider.valtext.set_text(f"{datasets[st['key']]['res']['t'][st['fidx'][fi]]:.2f} s")
        st["lock"] = False
        return art

    anim = FuncAnimation(fig, step, interval=45, blit=False, cache_frame_data=False)
    fig._ui_refs = (radio, btn_play, slider, anim)
    fig.show()