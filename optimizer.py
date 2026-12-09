"""On-demand 2-stage physics design optimizer (compatible with unrestricted lug coords)."""

import copy
import math
from typing import Dict

from aerodynamics import build_bridle_rig, compute_aero_breakdown
from dynamics import run_selected_scenarios
from geometry import ExtractedGeometry, rebuild_geometry_with_fins


def optimize_design(base_geom: ExtractedGeometry, cur_cfg: Dict, target_scenario: str = "exit") -> Dict:
    x_cg = cur_cfg["x_cg"]
    L = base_geom.L
    s_cap = cur_cfg["max_fin_span_m"]
    avail_aft = max(0.060, L - x_cg - 0.035)
    V_flt = cur_cfg["V_flight_kmph"] / 3.6
    I_yy = cur_cfg["Iyy"]

    candidates = []
    cr_grid = sorted(set(round(min(avail_aft, v), 4) for v in (0.080, 0.100, 0.120, 0.135)))
    taper_grid = (0.75, 0.88, 1.00)
    nfins_grid = (4, 6)
    bias_grid = (0.0010, 0.0020, 0.0030, 0.0040)
    modes = tuple(dict.fromkeys([cur_cfg["tow_mode"], "4point"]))

    for mode in modes:
        for nf in nfins_grid:
            for c_r in cr_grid:
                x_le = L - c_r
                for tap in taper_grid:
                    c_t = round(c_r * tap, 4)
                    sweep_deg = round(math.degrees(math.atan2(max(0.0, c_r - c_t), s_cap)), 1)
                    g_try = rebuild_geometry_with_fins(base_geom, nf, c_r, c_t, s_cap, x_le, sweep_deg, rebuild_mesh=False)
                    a_flt = compute_aero_breakdown(g_try, x_cg, V_flt, cur_cfg)
                    sm = a_flt["SM_aero_cal"]
                    M_q = abs(a_flt["C_mq"]) * a_flt["q_bar"] * g_try.S_ref * (g_try.D**2) / (2.0 * V_flt)

                    for bias in bias_grid:
                        c_try = copy.deepcopy(cur_cfg)
                        c_try["tow_mode"] = mode
                        c_try["x_apex_m"] = x_cg - bias
                        c_try["x_side_lug_m"] = x_cg - bias
                        rig_try = build_bridle_rig(g_try, c_try)

                        K_th = abs(a_flt["C_m_alpha"]) * a_flt["q_bar"] * g_try.S_ref * g_try.D + c_try["mass_kg"] * c_try["g"] * rig_try["r_top_eff"]
                        zeta_est = M_q / max(1e-6, 2.0 * math.sqrt(I_yy * K_th))
                        trim_deg = math.degrees(math.atan2(c_try["mass_kg"] * c_try["g"] * bias, max(1e-3, K_th)))

                        sm_pen = 0.0 if 1.4 <= sm <= 2.4 else (3.5 * (1.4 - sm) ** 2 if sm < 1.4 else 1.5 * (sm - 2.4) ** 2)
                        score = -6.0 * zeta_est - 0.12 * abs(a_flt["C_mq"]) + sm_pen + 0.08 * abs(trim_deg) - (0.15 if mode == "4point" else 0.0)
                        candidates.append((score, c_try, {
                            "n_fins": nf, "c_r": c_r, "c_t": c_t, "s": s_cap,
                            "x_le_root": x_le, "sweep_deg": sweep_deg,
                            "tow_mode": mode, "x_apex_m": x_cg - bias,
                        }))

    candidates.sort(key=lambda item: item[0])
    shortlist, seen = [], set()
    for _, c_try, p in candidates:
        sig = (p["tow_mode"], p["n_fins"], round(p["c_r"], 3), round(p["c_t"], 3))
        if sig not in seen:
            seen.add(sig)
            shortlist.append((c_try, p))
        if len(shortlist) >= 3:
            break

    def score_6dof(res_pack: Dict) -> float:
        sc = res_pack["scenarios"][target_scenario]
        tr = sc["trans"]
        z_phys = [m["zeta"] for m in sc["modes"] if (not m["is_elastic"]) and m["wd_rads"] > 0.1]
        z_min = min(z_phys) if z_phys else 0.0
        sm = sc["aero"]["SM_aero_cal"]
        sm_pen = 20.0 * max(0.0, 1.2 - sm) ** 2 + 5.0 * max(0.0, sm - 2.6) ** 2
        return (
            1.4 * tr["max_yaw"]
            + 1.8 * tr["max_twist"]
            + 0.6 * abs(sc["static"]["theta_trim_deg"])
            + 0.4 * max(tr["slack_pcts"])
            + sm_pen
            - 25.0 * z_min
        )

    cur_res = run_selected_scenarios(base_geom, cur_cfg, [target_scenario], compute_modes=True, run_transients=True)
    best_cost = score_6dof(cur_res)
    best = {"improved": False, "params": None, "cfg": copy.deepcopy(cur_cfg), "results": cur_res}

    for c_try, p in shortlist:
        g_m = rebuild_geometry_with_fins(base_geom, p["n_fins"], p["c_r"], p["c_t"], p["s"], p["x_le_root"], p["sweep_deg"], rebuild_mesh=True)
        res_try = run_selected_scenarios(g_m, c_try, [target_scenario], compute_modes=True, run_transients=True)
        cost = score_6dof(res_try)
        if cost < best_cost:
            best_cost = cost
            best = {"improved": True, "params": p, "cfg": c_try, "results": res_try}

    return best