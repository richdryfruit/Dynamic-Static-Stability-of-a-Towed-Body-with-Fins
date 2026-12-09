"""
Accurate Static Stability, Unrestricted Bridle Rigging & 3D Component Aerodynamics
==================================================================================
"""

import math
from typing import Dict, Tuple

import numpy as np

from geometry import ExtractedGeometry

FIN_INTERFERENCE_ETA = {3: 1.000, 4: 1.000, 5: 0.948, 6: 0.913, 7: 0.854, 8: 0.810}


def resolve_rig_positions(geom: ExtractedGeometry, cfg: Dict) -> Dict:
    """Ensure x_apex_m, x_top_fwd_m, x_top_aft_m, x_side_lug_m are populated in [0, L]."""
    x_cg = cfg["x_cg"]
    L = geom.L
    if cfg.get("x_apex_m") is None:
        cfg["x_apex_m"] = float(np.clip(x_cg - cfg["default_apex_ahead_m"], 0.0, L))
    if cfg.get("x_top_fwd_m") is None:
        cfg["x_top_fwd_m"] = float(np.clip(x_cg - cfg["default_top_fwd_ahead_m"], 0.0, L))
    if cfg.get("x_top_aft_m") is None:
        cfg["x_top_aft_m"] = float(np.clip(x_cg + cfg["default_top_aft_behind_m"], 0.0, L))
    if cfg.get("x_side_lug_m") is None:
        cfg["x_side_lug_m"] = float(np.clip(x_cg - cfg["default_side_ahead_m"], 0.0, L))
    return cfg


def build_bridle_rig(geom: ExtractedGeometry, cfg: Dict) -> Dict:
    """
    Build lug coordinates anywhere along [0, L] (ahead OR behind CG),
    tracking the local fuselage outer radius r(x) at each attachment station.
    """
    resolve_rig_positions(geom, cfg)
    mode = cfg["tow_mode"].lower()
    x_cg = cfg["x_cg"]
    L = geom.L
    h = cfg["bridle_height_m"]

    x_apex = float(np.clip(cfg["x_apex_m"], 0.0, L))
    x_tf = float(np.clip(cfg["x_top_fwd_m"], 0.0, L))
    x_ta = float(np.clip(cfg["x_top_aft_m"], 0.0, L))
    x_side = float(np.clip(cfg["x_side_lug_m"], 0.0, L))

    def surf_r(x_abs: float) -> float:
        if cfg["r_tow_radial_m"] is not None:
            return abs(cfg["r_tow_radial_m"])
        return max(0.003, geom.r_at_x(x_abs))

    r_tf = surf_r(x_tf)
    r_ta = surf_r(x_ta)
    r_side = surf_r(x_side)
    r_ap = surf_r(x_apex)

    # Body frame: +x forward from CG (x_cg - x_abs), +y starboard, +z down (top skin = -r)
    lug_top_fwd = ("Top-1", np.array([x_cg - x_tf, 0.0, -r_tf], dtype=float))
    lug_top_aft = ("Top-2", np.array([x_cg - x_ta, 0.0, -r_ta], dtype=float))
    lug_port = ("Port-Side", np.array([x_cg - x_side, -r_side, 0.0], dtype=float))
    lug_stbd = ("Stbd-Side", np.array([x_cg - x_side, +r_side, 0.0], dtype=float))
    lug_single = ("Top-Single", np.array([x_cg - x_apex, 0.0, -r_ap], dtype=float))

    r_J_nom_b = np.array([x_cg - x_apex, 0.0, -(geom.R + h)], dtype=float)
    L_main = max(0.20, cfg["L_tow_m"] - h)

    if mode == "bridle":
        lugs = [lug_top_fwd, lug_top_aft]
        r_top_eff = 0.5 * (r_tf + r_ta)
    elif mode == "side":
        lugs = [lug_port, lug_stbd]
        r_top_eff = 0.0
    elif mode == "4point":
        lugs = [lug_top_fwd, lug_top_aft, lug_port, lug_stbd]
        r_top_eff = 0.5 * (r_tf + r_ta)
    elif mode == "single":
        lugs = [lug_single]
        r_top_eff = r_ap
        L_main = cfg["L_tow_m"]
    else:
        raise ValueError(f"Unknown tow_mode '{mode}'.")

    leg_lengths = [float(np.linalg.norm(pos_b - r_J_nom_b)) for _, pos_b in lugs]
    return {
        "mode": mode,
        "R": geom.R,
        "r_J_nom_b": r_J_nom_b,
        "L_main": L_main,
        "lugs": lugs,
        "leg_lengths": leg_lengths,
        "r_top_eff": r_top_eff,
        "dx_eff": x_cg - x_apex,
        "x_apex_m": x_apex,
        "x_top_fwd_m": x_tf,
        "x_top_aft_m": x_ta,
        "x_side_lug_m": x_side,
    }


def compute_aero_breakdown(
    geom: ExtractedGeometry, x_cg: float, V_mps: float, cfg: Dict,
) -> Dict:
    R, D, S_ref = geom.R, geom.D, geom.S_ref
    N, c_r, c_t, s_over = geom.n_fins, geom.c_r, geom.c_t, geom.s
    x_f = geom.x_le_root
    r_tip = R + s_over

    CN_alpha_nose = 2.0
    X_nose = geom.X_nose_cp

    if geom.L_boattail > 1e-4 and geom.d_aft < D - 1e-4:
        CN_alpha_bt = -2.0 * (1.0 - (geom.d_aft / D) ** 2)
        X_bt = geom.X_bt_cp
    else:
        CN_alpha_bt, X_bt = 0.0, geom.L

    r_le = geom.r_at_x(x_f)
    r_te = geom.r_at_x(x_f + c_r)
    r_root_avg = 0.5 * (r_le + r_te)
    s_exp = max(0.005, r_tip - r_root_avg)
    x_m = s_over * math.tan(math.radians(geom.sweep_deg))
    l_f = math.hypot(s_exp, x_m + 0.5 * (c_t - c_r))

    K_FB = 1.0 + r_root_avg / (s_exp + r_root_avg)
    eta_N = FIN_INTERFERENCE_ETA.get(N, 0.80)
    CN_alpha_1fin_ref = eta_N * K_FB * (8.0 * (s_exp / D) ** 2) / (1.0 + math.sqrt(1.0 + (2.0 * l_f / (c_r + c_t)) ** 2))
    CN_alpha_fins = 0.5 * N * CN_alpha_1fin_ref

    X_fins = (
        x_f
        + (x_m / 3.0) * (c_r + 2.0 * c_t) / (c_r + c_t)
        + (1.0 / 6.0) * (c_r + c_t - (c_r * c_t) / (c_r + c_t))
    )
    y_mac = r_root_avg + s_exp * (c_r + 2.0 * c_t) / (3.0 * (c_r + c_t))
    S_fin_one = 0.5 * (c_r + c_t) * s_exp

    CN_alpha_tot = CN_alpha_nose + CN_alpha_bt + CN_alpha_fins
    X_CP_0 = (CN_alpha_nose * X_nose + CN_alpha_bt * X_bt + CN_alpha_fins * X_fins) / CN_alpha_tot
    SM_aero_0 = (X_CP_0 - x_cg) / D
    SM_aero_fwd_cg = (X_CP_0 - (x_cg - cfg["delta_cg"])) / D
    SM_aero_aft_cg = (X_CP_0 - (x_cg + cfg["delta_cg"])) / D

    n_strips = 10
    edges = np.linspace(0.0, geom.L, n_strips + 1)
    strip_x = 0.5 * (edges[:-1] + edges[1:])
    strip_dx = np.diff(edges)
    strip_dA = np.array([2.0 * geom.r_at_x(xi) * dxi for xi, dxi in zip(strip_x, strip_dx)], dtype=float)
    X_body_plan = float(np.sum(strip_x * strip_dA) / max(1e-9, np.sum(strip_dA)))

    alphas_deg = np.linspace(0.5, 20.0, 25)
    xcp_alpha = np.zeros_like(alphas_deg)
    sm_alpha = np.zeros_like(alphas_deg)
    a0_rad = math.radians(cfg["alpha_stall_deg"])
    a1_rad = math.radians(cfg["alpha_stall_deg"] + 10.0)

    for i, a_deg in enumerate(alphas_deg):
        a = math.radians(a_deg)
        sa, ca = math.sin(a), math.cos(a)
        cn_n = CN_alpha_nose * sa * ca
        cn_bt = CN_alpha_bt * sa * ca
        if a <= a0_rad:
            w_st = 1.0
        elif a >= a1_rad:
            w_st = 0.0
        else:
            xi = (a - a0_rad) / (a1_rad - a0_rad)
            w_st = 1.0 - (3.0 * xi**2 - 2.0 * xi**3)
        cn_f = w_st * (CN_alpha_fins * sa * ca) + (1.0 - w_st) * (0.5 * N * cfg["C_D_fin_stall"] * (S_fin_one / S_ref) * sa * sa)
        cn_visc = cfg["C_Dc_crossflow"] * (geom.S_planform_body / S_ref) * (sa ** 2)
        cn_sum = max(1e-6, cn_n + cn_bt + cn_f + cn_visc)
        xcp_i = (cn_n * X_nose + cn_bt * X_bt + cn_f * X_fins + cn_visc * X_body_plan) / cn_sum
        xcp_alpha[i] = xcp_i
        sm_alpha[i] = (xcp_i - x_cg) / D

    base_rot = math.radians(30.0) if N == 6 else (math.radians(45.0) if N == 4 else 0.0)
    fin_angles = [k * (2.0 * math.pi / N) + base_rot for k in range(N)]
    fin_r_ac = np.array([[x_cg - X_fins, y_mac * math.cos(g), y_mac * math.sin(g)] for g in fin_angles], dtype=float)
    fin_e_n = np.array([[0.0, -math.sin(g), math.cos(g)] for g in fin_angles], dtype=float)

    C_mq = -(
        2.0 * CN_alpha_fins * ((X_fins - x_cg) / D) ** 2
        + 2.0 * CN_alpha_nose * ((X_nose - x_cg) / D) ** 2
        + 2.0 * abs(CN_alpha_bt) * ((X_bt - x_cg) / D) ** 2
    )
    C_lp = -N * CN_alpha_1fin_ref * (y_mac / D) ** 2

    q_bar = 0.5 * cfg["rho_air"] * V_mps**2
    D_sensor = q_bar * S_ref * cfg["C_D0_body"]
    D_cable_tot = q_bar * cfg["C_D_cable"] * (cfg["L_tow_m"] * cfg["d_tether"])
    D_cable_half = 0.5 * D_cable_tot
    W = cfg["mass_kg"] * cfg["g"]

    return {
        "V_mps": V_mps, "q_bar": q_bar, "D_sensor": D_sensor,
        "D_cable_tot": D_cable_tot, "D_cable_half": D_cable_half,
        "T_eq_est": math.hypot(W, D_sensor + D_cable_half),
        "CN_alpha_nose": CN_alpha_nose, "X_nose": X_nose,
        "CN_alpha_bt": CN_alpha_bt, "X_bt": X_bt,
        "CN_alpha_fins": CN_alpha_fins, "CN_alpha_1fin": CN_alpha_1fin_ref,
        "X_fins": X_fins, "K_FB": K_FB, "eta_N": eta_N, "s_exp": s_exp,
        "y_mac": y_mac, "S_fin_one": S_fin_one,
        "CN_alpha_tot": CN_alpha_tot, "X_CP": X_CP_0,
        "SM_aero_cal": SM_aero_0, "SM_aero_fwd_cg": SM_aero_fwd_cg, "SM_aero_aft_cg": SM_aero_aft_cg,
        "C_m_alpha": -CN_alpha_tot * SM_aero_0, "C_mq": C_mq, "C_lp": C_lp,
        "alphas_deg": alphas_deg, "xcp_alpha": xcp_alpha, "sm_alpha": sm_alpha,
        "strip_x_b": x_cg - strip_x, "strip_dA": strip_dA,
        "fin_r_ac": fin_r_ac, "fin_e_n": fin_e_n,
        "x_nose_b": x_cg - X_nose, "x_bt_b": x_cg - X_bt,
    }


def compute_3d_aero_forces_moments(
    geom: ExtractedGeometry, aero: Dict, v_rel_b: np.ndarray,
    omega_in_b: np.ndarray, fin_cant_rad: float, cfg: Dict,
) -> Tuple[np.ndarray, np.ndarray]:
    V_mag = float(np.linalg.norm(v_rel_b))
    if V_mag < 1e-3:
        return np.zeros(3), np.zeros(3)

    rho = cfg["rho_air"]
    S_ref, D = geom.S_ref, geom.D
    F_b = np.zeros(3)
    M_b = np.zeros(3)

    u_cg, v_cg, w_cg = v_rel_b
    alpha_tot = math.atan2(math.hypot(v_cg, w_cg), max(1e-3, abs(u_cg)))
    q_cg = 0.5 * rho * V_mag**2
    F_b[0] -= q_cg * S_ref * cfg["C_D0_body"] * math.cos(alpha_tot)

    for cn_a, xb in ((aero["CN_alpha_nose"], aero["x_nose_b"]), (aero["CN_alpha_bt"], aero["x_bt_b"])):
        if abs(cn_a) < 1e-6:
            continue
        r_seg = np.array([xb, 0.0, 0.0])
        v_loc = v_rel_b + np.cross(omega_in_b, r_seg)
        v_m = float(np.linalg.norm(v_loc))
        v_cr = math.hypot(v_loc[1], v_loc[2])
        if v_m > 1e-3 and v_cr > 1e-6:
            a_loc = math.atan2(v_cr, max(1e-3, abs(v_loc[0])))
            fn = 0.5 * rho * (v_m**2) * S_ref * cn_a * math.sin(a_loc) * math.cos(a_loc)
            f_seg = np.array([0.0, -fn * (v_loc[1] / v_cr), -fn * (v_loc[2] / v_cr)])
            F_b += f_seg
            M_b += np.cross(r_seg, f_seg)

    xb_s = aero["strip_x_b"]
    vy_s = v_cg + omega_in_b[2] * xb_s
    vz_s = w_cg - omega_in_b[1] * xb_s
    vperp = np.hypot(vy_s, vz_s)
    k_cf = -0.5 * rho * cfg["C_Dc_crossflow"] * aero["strip_dA"] * vperp
    fy_s = k_cf * vy_s
    fz_s = k_cf * vz_s
    F_b[1] += float(np.sum(fy_s))
    F_b[2] += float(np.sum(fz_s))
    M_b[1] += float(np.sum(-xb_s * fz_s))
    M_b[2] += float(np.sum(xb_s * fy_s))

    r_ac = aero["fin_r_ac"]
    e_n = aero["fin_e_n"]
    v_fin = v_rel_b[None, :] + np.cross(omega_in_b, r_ac)
    u_k = v_fin[:, 0]
    vn_k = np.sum(v_fin * e_n, axis=1)
    q_k = 0.5 * rho * (u_k**2 + vn_k**2)
    alpha_k = np.arctan2(vn_k, np.maximum(1e-3, np.abs(u_k))) + fin_cant_rad

    a0 = math.radians(cfg["alpha_stall_deg"])
    a1 = math.radians(cfg["alpha_stall_deg"] + 10.0)
    xi = np.clip((np.abs(alpha_k) - a0) / max(1e-4, a1 - a0), 0.0, 1.0)
    w_st = 1.0 - (3.0 * xi**2 - 2.0 * xi**3)

    sa_k, ca_k = np.sin(alpha_k), np.cos(alpha_k)
    cn_att = aero["CN_alpha_1fin"] * sa_k * ca_k
    cn_post = cfg["C_D_fin_stall"] * (aero["S_fin_one"] / S_ref) * sa_k * np.abs(sa_k)
    FN_k = q_k * S_ref * (w_st * cn_att + (1.0 - w_st) * cn_post)

    F_fins = -FN_k[:, None] * e_n
    F_b += np.sum(F_fins, axis=0)
    M_b += np.sum(np.cross(r_ac, F_fins), axis=0)

    alpha_cg = math.atan2(w_cg, max(1e-3, abs(u_cg)))
    beta_cg = math.atan2(v_cg, max(1e-3, abs(u_cg)))
    M_b[0] += q_cg * S_ref * D * (cfg["C_l_beta_body"] * beta_cg + cfg["C_l_alpha_beta"] * alpha_cg * beta_cg)
    return F_b, M_b