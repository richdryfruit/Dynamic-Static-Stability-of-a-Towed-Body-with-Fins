"""CSV exporter for the complete updated outer shape (body + fins + lugs) and simulation states."""

import csv
import math
from typing import Dict, List, Optional

from aerodynamics import build_bridle_rig, compute_aero_breakdown
from geometry import ExtractedGeometry


def export_outer_shape_csv(geom: ExtractedGeometry, cfg: Dict, filepath: str) -> str:
    """
    Export the full outer shape of the updated sensor to a clean CSV file:
      - body_profile   : outer radius r(x) from nose tip (0 mm) to tail (L)
      - fin_2d_outline : the 4 corner vertices of the updated fin planform (x_mm, r_mm)
      - fin_3d_panel   : exact 3D coordinates (x_mm, y_mm, z_mm) for all N clocked fins
      - bridle_rig     : exact 3D lug & apex coordinates + cable cut lengths
      - reference_pts  : CG and small-alpha aerodynamic CP
    """
    rig = build_bridle_rig(geom, cfg)
    aero = compute_aero_breakdown(geom, cfg["x_cg"], cfg["V_flight_kmph"] / 3.6, cfg)

    x_cg = cfg["x_cg"]
    dx_sw = geom.s * math.tan(math.radians(geom.sweep_deg))
    x0 = geom.x_le_root
    x1 = geom.x_le_root + geom.c_r
    x2 = geom.x_le_root + dx_sw + geom.c_t
    x3 = geom.x_le_root + dx_sw
    r0 = geom.r_at_x(x0)
    r1 = geom.r_at_x(x1)
    r_tip = geom.R + geom.s

    fin_2d = [
        ("Root_LE", x0, r0),
        ("Root_TE", x1, r1),
        ("Tip_TE", x2, r_tip),
        ("Tip_LE", x3, r_tip),
        ("Root_LE_close", x0, r0),
    ]

    base_rot = math.radians(30.0) if geom.n_fins == 6 else (math.radians(45.0) if geom.n_fins == 4 else 0.0)

    with open(filepath, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["section", "item_id", "x_from_nose_mm", "r_radial_mm", "y_mm", "z_mm", "notes"])

        # 1) Full axisymmetric outer body profile (nose -> cylinder -> boat-tail)
        for i, (xv, rv) in enumerate(zip(geom.xs_prof, geom.rs_prof)):
            w.writerow(["body_profile", f"pt_{i:02d}", f"{xv*1000:.4f}", f"{rv*1000:.4f}", f"{rv*1000:.4f}", "0.0000", "outer_skin_radius"])

        # 2) Updated 2D fin outline (ready to import as a CAD sketch / OpenRocket freeform tab)
        for lbl, xf, rf in fin_2d:
            w.writerow(["fin_2d_outline", lbl, f"{xf*1000:.4f}", f"{rf*1000:.4f}", f"{rf*1000:.4f}", "0.0000", f"n_fins={geom.n_fins}_s={geom.s*1000:.2f}mm"])

        # 3) Full 3D vertices of every fin around the body
        for k in range(geom.n_fins):
            ang = k * (2.0 * math.pi / geom.n_fins) + base_rot
            ca, sa = math.cos(ang), math.sin(ang)
            for lbl, xf, rf in fin_2d[:4]:
                w.writerow([
                    "fin_3d_panel", f"fin{k+1}_{lbl}",
                    f"{xf*1000:.4f}", f"{rf*1000:.4f}",
                    f"{rf*ca*1000:.4f}", f"{rf*sa*1000:.4f}",
                    f"azimuth_deg={math.degrees(ang):.1f}",
                ])

        # 4) Bridle lugs & apex in sensor coordinates (nose=0, +y starboard, +z down)
        for (name, rb), leg_len in zip(rig["lugs"], rig["leg_lengths"]):
            x_abs = x_cg - rb[0]
            y_abs, z_abs = rb[1], rb[2]
            w.writerow([
                "bridle_rig", name,
                f"{x_abs*1000:.4f}", f"{math.hypot(y_abs, z_abs)*1000:.4f}",
                f"{y_abs*1000:.4f}", f"{z_abs*1000:.4f}",
                f"mode={rig['mode']}_cut_length_mm={leg_len*1000:.2f}",
            ])
        rJ = rig["r_J_nom_b"]
        w.writerow([
            "bridle_rig", "Bridle_Apex",
            f"{(x_cg - rJ[0])*1000:.4f}", f"{abs(rJ[2])*1000:.4f}",
            f"{rJ[1]*1000:.4f}", f"{rJ[2]*1000:.4f}",
            f"L_main_mm={rig['L_main']*1000:.2f}",
        ])

        # 5) Reference mass/aero points
        w.writerow(["reference_pts", "CG", f"{x_cg*1000:.4f}", "0.0000", "0.0000", "0.0000", f"mass_kg={cfg['mass_kg']:.3f}"])
        w.writerow(["reference_pts", "Aero_CP_0deg", f"{aero['X_CP']*1000:.4f}", "0.0000", "0.0000", "0.0000", f"SM_aero_cal={aero['SM_aero_cal']:.3f}"])

    return filepath


def export_simulation_csvs(res_pack: Optional[Dict], prefix: str) -> List[str]:
    """Export time-history CSVs for every simulated scenario in res_pack."""
    saved: List[str] = []
    if not res_pack or "scenarios" not in res_pack:
        return saved

    for sc_key, sc in res_pack["scenarios"].items():
        tr = sc.get("trans")
        if tr is None:
            continue
        out_path = f"{prefix}_sim_{sc_key}.csv"
        lug_names = tr["lug_names"]
        header = [
            "t_s", "phase", "ac_x_m", "ac_y_m", "ac_heading_deg", "V_ac_mps", "omega_turn_dps",
            "pos_x_m", "pos_y_m", "pos_z_m",
            "swing_deg", "pitch_deg", "yaw_err_deg", "sideslip_beta_deg",
            "roll_deg", "bridle_twist_deg",
            "p_dps", "q_dps", "r_dps", "T_main_N",
        ] + [f"T_{nm}_N" for nm in lug_names]

        n_rows = len(tr["t"])
        phases = tr.get("phases", [sc_key] * n_rows)
        ac_x = tr.get("ac_x", [0.0] * n_rows)
        ac_y = tr.get("ac_y", [0.0] * n_rows)
        ac_psi = tr.get("ac_psi_deg", [0.0] * n_rows)
        v_ac = tr.get("v_ac", [0.0] * n_rows)
        om_z = tr.get("omega_z_dps", [0.0] * n_rows)

        with open(out_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            for i in range(n_rows):
                row = [
                    f"{tr['t'][i]:.4f}", phases[i],
                    f"{ac_x[i]:.3f}", f"{ac_y[i]:.3f}", f"{ac_psi[i]:.2f}",
                    f"{v_ac[i]:.3f}", f"{om_z[i]:.3f}",
                    f"{tr['pos'][0, i]:.5f}", f"{tr['pos'][1, i]:.5f}", f"{tr['pos'][2, i]:.5f}",
                    f"{tr['swing_deg'][i]:.3f}", f"{tr['theta_deg'][i]:.3f}",
                    f"{tr['psi_err_deg'][i]:.3f}", f"{tr['beta_deg'][i]:.3f}",
                    f"{tr['phi_deg'][i]:.3f}", f"{tr['phi_twist_deg'][i]:.3f}",
                    f"{tr['rates_dps'][0, i]:.3f}", f"{tr['rates_dps'][1, i]:.3f}", f"{tr['rates_dps'][2, i]:.3f}",
                    f"{tr['T_main_N'][i]:.3f}",
                ] + [f"{tr['T_legs_N'][k, i]:.3f}" for k in range(len(lug_names))]
                w.writerow(row)
        saved.append(out_path)
    return saved