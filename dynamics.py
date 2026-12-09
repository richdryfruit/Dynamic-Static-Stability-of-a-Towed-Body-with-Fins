"""
Fast 6-DOF Coupled Tethered Dynamics, Exact Anchor Kinematics & Full Racetrack Loop
===================================================================================
"""

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eig
from scipy.optimize import root

from aerodynamics import build_bridle_rig, compute_3d_aero_forces_moments, compute_aero_breakdown
from geometry import ExtractedGeometry

_GL_S = np.array([0.04691008, 0.23076534, 0.50000000, 0.76923466, 0.95308992])
_GL_W = np.array([0.11846344, 0.23931434, 0.28444444, 0.23931434, 0.11846344])


def quat_to_dcm(q: np.ndarray) -> np.ndarray:
    qw, qx, qy, qz = q / np.linalg.norm(q)
    return np.array([
        [1 - 2*(qy*qy + qz*qz), 2*(qx*qy - qw*qz),     2*(qx*qz + qw*qy)],
        [2*(qx*qy + qw*qz),     1 - 2*(qx*qx + qz*qz), 2*(qy*qz - qw*qx)],
        [2*(qx*qz - qw*qy),     2*(qy*qz + qw*qx),     1 - 2*(qx*qx + qy*qy)],
    ])


def euler_to_quat(phi: float, theta: float, psi: float) -> np.ndarray:
    c1, s1 = math.cos(psi * 0.5), math.sin(psi * 0.5)
    c2, s2 = math.cos(theta * 0.5), math.sin(theta * 0.5)
    c3, s3 = math.cos(phi * 0.5), math.sin(phi * 0.5)
    return np.array([
        c1*c2*c3 + s1*s2*s3,
        c1*c2*s3 - s1*s2*c3,
        c1*s2*c3 + s1*c2*s3,
        s1*c2*c3 - c1*s2*s3,
    ])


def quat_to_euler(q: np.ndarray) -> Tuple[float, float, float]:
    qw, qx, qy, qz = q / np.linalg.norm(q)
    phi = math.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
    theta = math.asin(np.clip(2.0 * (qw * qy - qz * qx), -1.0, 1.0))
    psi = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    return phi, theta, psi


def _cosine_blend(t: float, t0: float, t1: float, v0: float, v1: float) -> Tuple[float, float]:
    """Smooth C1 transition from v0 to v1 over [t0, t1]; returns (value, dvalue/dt)."""
    if t <= t0:
        return v0, 0.0
    if t >= t1:
        return v1, 0.0
    dt = max(1e-6, t1 - t0)
    s = (t - t0) / dt
    val = v0 + 0.5 * (v1 - v0) * (1.0 - math.cos(math.pi * s))
    dv = 0.5 * (v1 - v0) * (math.pi / dt) * math.sin(math.pi * s)
    return val, dv


class RacetrackLoopSchedule:
    """
    Exact stadium / racetrack flight path:
      1) 300 m straight  (V_straight -> smooth decel to V_turn before turn)
      2) 20 m radius semicircle turn (diameter 40 m, exact 180 deg turn)
      3) 300 m straight  (accel to V_straight -> cruise -> smooth decel to V_turn)
      4) 20 m radius semicircle turn (diameter 40 m, exact 180 deg turn)
      5) Short post-turn straight coast so you can watch the final exit swing
    """
    def __init__(self, cfg: Dict):
        self.L_s = cfg["loop_straight_len_m"]
        self.R = cfg["loop_turn_radius_m"]
        self.V_s = cfg["loop_straight_speed_mps"]
        self.V_t = cfg["loop_turn_speed_mps"]
        self.t_r = cfg["loop_turn_ramp_s"]
        self.t_spd = cfg["loop_speed_ramp_s"]
        self.t_post = cfg["loop_post_straight_s"]

        self.omega_max = self.V_t / self.R
        # Integrated heading over (ramp_up + hold + ramp_down) = omega_max * (t_hold + t_r) = pi
        self.t_hold = max(0.05, (math.pi / self.omega_max) - self.t_r)
        self.T_turn = self.t_hold + 2.0 * self.t_r

        # Exact straight leg durations so distance traveled on each straight equals L_s (300 m)
        self.T_str1 = (self.L_s / self.V_s) + ((self.V_s - self.V_t) / (2.0 * self.V_s)) * self.t_spd
        self.T_str2 = (self.L_s / self.V_s) + ((self.V_s - self.V_t) / self.V_s) * self.t_spd

        self.t1 = self.T_str1
        self.t2 = self.t1 + self.T_turn
        self.t3 = self.t2 + self.T_str2
        self.t4 = self.t3 + self.T_turn
        self.t_total = self.t4 + self.t_post

    def eval(self, t: float) -> Tuple[float, float, float, float, str]:
        """Return (v_ac, v_dot_ac, omega_z, omega_dot_z, phase_name)."""
        if t < self.t1:
            v, dv = _cosine_blend(t, self.t1 - self.t_spd, self.t1, self.V_s, self.V_t)
            return v, dv, 0.0, 0.0, "Straight_1"

        if t < self.t2:
            tau = t - self.t1
            if tau < self.t_r:
                om, dom = _cosine_blend(tau, 0.0, self.t_r, 0.0, self.omega_max)
            elif tau < self.t_r + self.t_hold:
                om, dom = self.omega_max, 0.0
            else:
                om, dom = _cosine_blend(tau, self.t_r + self.t_hold, self.T_turn, self.omega_max, 0.0)
            return self.V_t, 0.0, om, dom, "Turn_1"

        if t < self.t3:
            tau = t - self.t2
            if tau < self.t_spd:
                v, dv = _cosine_blend(tau, 0.0, self.t_spd, self.V_t, self.V_s)
            elif tau > self.T_str2 - self.t_spd:
                v, dv = _cosine_blend(tau, self.T_str2 - self.t_spd, self.T_str2, self.V_s, self.V_t)
            else:
                v, dv = self.V_s, 0.0
            return v, dv, 0.0, 0.0, "Straight_2"

        if t < self.t4:
            tau = t - self.t3
            if tau < self.t_r:
                om, dom = _cosine_blend(tau, 0.0, self.t_r, 0.0, self.omega_max)
            elif tau < self.t_r + self.t_hold:
                om, dom = self.omega_max, 0.0
            else:
                om, dom = _cosine_blend(tau, self.t_r + self.t_hold, self.T_turn, self.omega_max, 0.0)
            return self.V_t, 0.0, om, dom, "Turn_2"

        tau = t - self.t4
        v, dv = _cosine_blend(tau, 0.0, self.t_spd, self.V_t, self.V_s)
        return v, dv, 0.0, 0.0, "Post_Turn_Coast"


class TetheredSensorModel:
    def __init__(
        self, geom: ExtractedGeometry, aero: Dict, rig: Dict, I_diag: np.ndarray,
        V_mps: float, gust_mps: float, cfg: Dict,
        turn_radius_m: Optional[float] = None, turn_exit_s: float = 0.0,
        exit_speed_mps: Optional[float] = None,
        loop_schedule: Optional[RacetrackLoopSchedule] = None,
    ):
        self.geom, self.aero, self.rig, self.cfg = geom, aero, rig, cfg
        self.m = cfg["mass_kg"] + 0.5 * cfg["m_tether_kg"]
        self.I = np.asarray(I_diag, dtype=float)
        self.I_inv = 1.0 / self.I
        self.V_mps = V_mps
        self.exit_speed_mps = exit_speed_mps if exit_speed_mps is not None else V_mps
        self.gust_mps = gust_mps
        self.turn_radius_m = turn_radius_m
        self.turn_exit_s = turn_exit_s
        self.loop_schedule = loop_schedule

        self.lug_names = [name for name, _ in rig["lugs"]]
        self.r_lugs_b = [pos_b for _, pos_b in rig["lugs"]]
        self.leg_lengths = rig["leg_lengths"]
        self.r_J_nom_b = rig["r_J_nom_b"].copy()
        self._last_r_J_b = rig["r_J_nom_b"].copy()
        self.L_main = rig["L_main"]

        self.L_tow = cfg["L_tow_m"]
        self.k_t = cfg["k_tether"]
        self.c_t = cfg["c_tether"]
        self.c_rope_trans = cfg["c_rope_trans"]
        self.k_leg = cfg["k_bridle_leg"]
        self.c_leg = cfg["c_bridle_leg"]
        self.g_vec = np.array([0.0, 0.0, cfg["g"]])
        self.fin_cant_rad = math.radians(cfg["fin_cant_deg"])

    def path_kinematics(self, t: float) -> Tuple[float, float, float, float, str]:
        if self.loop_schedule is not None:
            return self.loop_schedule.eval(t)
        if self.turn_radius_m is None or self.turn_radius_m <= 0.0:
            return self.V_mps, 0.0, 0.0, 0.0, "Straight"
        omega_0 = self.V_mps / self.turn_radius_m
        if self.turn_exit_s <= 1e-4 or t <= 0.0:
            return self.V_mps, 0.0, omega_0, 0.0, "In_Turn"
        if t >= self.turn_exit_s:
            return self.exit_speed_mps, 0.0, 0.0, 0.0, "Straight_After_Exit"
        v, dv = _cosine_blend(t, 0.0, self.turn_exit_s, self.V_mps, self.exit_speed_mps)
        om, dom = _cosine_blend(t, 0.0, self.turn_exit_s, omega_0, 0.0)
        return v, dv, om, dom, "Roll_Out"

    def _distributed_cable_drag(
        self, r_end_i: np.ndarray, v_end_i: np.ndarray, v_ac: float, omega_z: float, gust_y: float
    ) -> np.ndarray:
        L_seg = float(np.linalg.norm(r_end_i))
        if L_seg < 1e-4:
            return np.zeros(3)
        u_line = r_end_i / L_seg
        F_eq = np.zeros(3)
        coeff = 0.5 * self.cfg["rho_air"] * self.cfg["C_D_cable"] * self.cfg["d_tether"] * L_seg
        for s_n, w_n in zip(_GL_S, _GL_W):
            p_s = s_n * r_end_i
            v_s = s_n * v_end_i
            v_wind = np.array([v_ac + omega_z * p_s[1], -omega_z * p_s[0] + gust_y, 0.0])
            v_rel = v_wind - v_s
            v_perp = v_rel - np.dot(v_rel, u_line) * u_line
            F_eq += (w_n * s_n * coeff * float(np.linalg.norm(v_perp))) * v_perp
        return F_eq

    def _solve_multi_leg_junction(
        self, r_lugs_i: List[np.ndarray], v_lugs_i: List[np.ndarray], r_J_seed: np.ndarray,
    ) -> Tuple[List[np.ndarray], float, List[float], np.ndarray]:
        r_J = r_J_seed.copy()
        eps_reg = 1e-2 * np.eye(3)
        r0_i = np.zeros(3)

        def seg_force_jac(r_end: np.ndarray, L0: float, k_s: float):
            d_vec = r_end - r_J
            dist = float(np.linalg.norm(d_vec))
            if dist <= L0 or dist < 1e-9:
                return np.zeros(3), np.zeros((3, 3)), 0.0, np.zeros(3)
            u = d_vec / dist
            T = k_s * (dist - L0)
            uuT = np.outer(u, u)
            K_mat = k_s * uuT + (T / dist) * (np.eye(3) - uuT)
            return T * u, -K_mat, T, u

        for _ in range(12):
            f0, J0, _, _ = seg_force_jac(r0_i, self.L_main, self.k_t)
            res = f0.copy()
            J_tot = J0 - eps_reg
            for r_k, L_k in zip(r_lugs_i, self.leg_lengths):
                fk, Jk, _, _ = seg_force_jac(r_k, L_k, self.k_leg)
                res += fk
                J_tot += Jk
            if np.dot(res, res) < 1e-14:
                break
            try:
                step = np.linalg.solve(J_tot, -res)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(J_tot, -res, rcond=None)[0]
            sn = float(np.linalg.norm(step))
            if sn > 0.04:
                step *= 0.04 / sn
            r_J += step

        _, J0, T_main, u0 = seg_force_jac(r0_i, self.L_main, self.k_t)
        J_tot = J0 - eps_reg
        rhs_v = np.zeros(3)
        leg_states = []
        for r_k, v_k, L_k in zip(r_lugs_i, v_lugs_i, self.leg_lengths):
            _, Jk, Tk, uk = seg_force_jac(r_k, L_k, self.k_leg)
            J_tot += Jk
            rhs_v += Jk @ v_k
            leg_states.append((v_k, Tk, uk))

        try:
            v_J = np.linalg.solve(J_tot, rhs_v)
        except np.linalg.LinAlgError:
            v_J = np.zeros(3)

        T_main_tot = max(0.0, T_main - self.c_t * float(np.dot(v_J, u0))) if T_main > 0.0 else 0.0
        F_lugs_i, T_legs_tot = [], []
        for v_k, Tk, uk in leg_states:
            if Tk > 0.0:
                Tk_tot = max(0.0, Tk + self.c_leg * float(np.dot(v_k - v_J, uk)))
                F_lugs_i.append(-Tk_tot * uk)
                T_legs_tot.append(Tk_tot)
            else:
                F_lugs_i.append(np.zeros(3))
                T_legs_tot.append(0.0)
        return F_lugs_i, T_main_tot, T_legs_tot, r_J

    def forces_and_moments(
        self, t: float, pos_i: np.ndarray, vel_i: np.ndarray, R_ib: np.ndarray, omega_b: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, Dict]:
        R_bi = R_ib.T
        cfg = self.cfg
        v_ac, v_dot_ac, omega_z, omega_dot_z, phase = self.path_kinematics(t)
        Omega_i = np.array([0.0, 0.0, omega_z])
        Omega_dot_i = np.array([0.0, 0.0, omega_dot_z])
        omega_in_b = omega_b + R_bi @ Omega_i

        gust_y = self.gust_mps if (self.gust_mps != 0.0 and cfg["gust_window_s"][0] <= t <= cfg["gust_window_s"][1]) else 0.0
        V_wind_i = np.array([v_ac + omega_z * pos_i[1], -omega_z * pos_i[0] + gust_y, 0.0])

        F_grav_i = self.m * self.g_vec

        # Exact anchor acceleration in path frame: a_anchor = [-v_dot_ac, -v_ac * omega_z, 0]
        # Zero singularity when omega_z crosses 0, and exact during turn entry, hold, and exit
        if omega_z != 0.0 or omega_dot_z != 0.0 or v_dot_ac != 0.0:
            a_anchor = np.array([-v_dot_ac, -v_ac * omega_z, 0.0])
            a_rel_nonin = (
                2.0 * np.cross(Omega_i, vel_i)
                + np.cross(Omega_dot_i, pos_i)
                + np.cross(Omega_i, np.cross(Omega_i, pos_i))
            )
            F_nonin_i = -self.m * (a_anchor + a_rel_nonin)
        else:
            F_nonin_i = np.zeros(3)

        n_legs = len(self.r_lugs_b)
        r_lugs_i = [pos_i + R_ib @ rb for rb in self.r_lugs_b]
        v_lugs_i = [vel_i + R_ib @ np.cross(omega_b, rb) for rb in self.r_lugs_b]

        if n_legs >= 2:
            r_J_seed = pos_i + R_ib @ self._last_r_J_b
            F_lugs_i, T_main, T_legs, r_J = self._solve_multi_leg_junction(r_lugs_i, v_lugs_i, r_J_seed)
            self._last_r_J_b = R_bi @ (r_J - pos_i)
            v_avg = sum(v_lugs_i) / n_legs
            F_cable_drag_i = self._distributed_cable_drag(r_J, v_avg, v_ac, omega_z, gust_y)
            F_rope_damp_i = -self.c_rope_trans * v_avg

            F_tether_tot_i = np.zeros(3)
            M_tether_b = np.zeros(3)
            for rb, Fk in zip(self.r_lugs_b, F_lugs_i):
                Fk_net = Fk + (F_cable_drag_i + F_rope_damp_i) / n_legs
                F_tether_tot_i += Fk_net
                M_tether_b += np.cross(rb, R_bi @ Fk_net)
        else:
            r_att_i, v_att_i, rb = r_lugs_i[0], v_lugs_i[0], self.r_lugs_b[0]
            dist = float(np.linalg.norm(r_att_i))
            if dist > self.L_tow:
                u_t = r_att_i / dist
                T_main = max(0.0, self.k_t * (dist - self.L_tow) + self.c_t * float(np.dot(v_att_i, u_t)))
                F_tether_i = -T_main * u_t
            else:
                T_main, F_tether_i = 0.0, np.zeros(3)
            F_cable_drag_i = self._distributed_cable_drag(r_att_i, v_att_i, v_ac, omega_z, gust_y)
            F_rope_damp_i = -self.c_rope_trans * v_att_i
            F_tether_tot_i = F_tether_i + F_cable_drag_i + F_rope_damp_i
            M_tether_b = np.cross(rb, R_bi @ F_tether_tot_i)
            T_legs, r_J = [T_main], r_att_i

        v_rel_b = R_bi @ (vel_i - V_wind_i)
        F_aero_b, M_aero_b = compute_3d_aero_forces_moments(
            self.geom, self.aero, v_rel_b, omega_in_b, self.fin_cant_rad, cfg
        )

        F_tot_i = F_grav_i + F_nonin_i + F_tether_tot_i + R_ib @ F_aero_b
        M_tot_b = M_aero_b + M_tether_b

        V_mag = float(np.linalg.norm(v_rel_b))
        info = {
            "T_main": T_main, "T_legs": T_legs, "r_J": r_J, "phase": phase,
            "v_ac": v_ac, "V_air_rel_i": V_wind_i - vel_i,
            "omega_z": omega_z, "omega_dot_z": omega_dot_z,
            "M_aero_b": M_aero_b, "M_tether_b": M_tether_b,
            "beta_deg": math.degrees(math.atan2(v_rel_b[1], max(1e-3, abs(v_rel_b[0])))) if V_mag >= 1e-3 else 0.0,
        }
        return F_tot_i, M_tot_b, info

    def _omega_dot_rel(self, R_ib: np.ndarray, omega_b: np.ndarray, M_tot_b: np.ndarray, info: Dict) -> np.ndarray:
        R_bi = R_ib.T
        Omega_b = R_bi @ np.array([0.0, 0.0, info["omega_z"]])
        Omega_dot_b = R_bi @ np.array([0.0, 0.0, info["omega_dot_z"]])
        omega_in_b = omega_b + Omega_b
        omega_in_dot = self.I_inv * (M_tot_b - np.cross(omega_in_b, self.I * omega_in_b))
        return omega_in_dot - (Omega_dot_b - np.cross(omega_b, Omega_b))

    def rhs_quat(self, t: float, y: np.ndarray) -> np.ndarray:
        pos_i, vel_i, q, omega_b = y[0:3], y[3:6], y[6:10], y[10:13]
        R_ib = quat_to_dcm(q)
        F_tot_i, M_tot_b, info = self.forces_and_moments(t, pos_i, vel_i, R_ib, omega_b)
        acc_i = F_tot_i / self.m
        omega_dot = self._omega_dot_rel(R_ib, omega_b, M_tot_b, info)
        qw, qx, qy, qz = q
        p, qr, r = omega_b
        q_dot = 0.5 * np.array([
            -qx*p - qy*qr - qz*r,
             qw*p + qy*r  - qz*qr,
             qw*qr - qx*r + qz*p,
             qw*r + qx*qr - qy*p,
        ]) + 5.0 * (1.0 - np.dot(q, q)) * q
        return np.concatenate([vel_i, acc_i, q_dot, omega_dot])

    def rhs_euler12(self, y12: np.ndarray, t_eval: float = 0.0) -> np.ndarray:
        pos_i, vel_i = y12[0:3], y12[3:6]
        phi, theta, psi = y12[6:9]
        omega_b = y12[9:12]
        R_ib = quat_to_dcm(euler_to_quat(phi, theta, psi))
        F_tot_i, M_tot_b, info = self.forces_and_moments(t_eval, pos_i, vel_i, R_ib, omega_b)
        acc_i = F_tot_i / self.m
        omega_dot = self._omega_dot_rel(R_ib, omega_b, M_tot_b, info)
        sp, cp = math.sin(phi), math.cos(phi)
        tt, ct = math.tan(theta), max(1e-4, math.cos(theta))
        p, qr, r = omega_b
        euler_dot = np.array([p + (qr * sp + r * cp) * tt, qr * cp - r * sp, (qr * sp + r * cp) / ct])
        return np.concatenate([vel_i, acc_i, euler_dot, omega_dot])


def _initial_pitch_guess(model: TetheredSensorModel) -> float:
    W = model.m * model.cfg["g"]
    dx = model.rig["dx_eff"]
    r_top = model.rig["r_top_eff"]
    K_a = abs(model.aero["C_m_alpha"]) * model.aero["q_bar"] * model.geom.S_ref * model.geom.D
    M_bias = W * dx - model.aero["D_sensor"] * r_top
    K_tot = K_a + W * max(0.005, r_top) + model.aero["D_sensor"] * max(0.0, dx)
    return float(np.clip(math.atan2(M_bias, max(1e-3, K_tot)), -1.25, 1.25))


def solve_straight_trim(model: TetheredSensorModel) -> np.ndarray:
    model._last_r_J_b = model.r_J_nom_b.copy()
    W = model.m * model.cfg["g"]
    drag_tot = model.aero["D_sensor"] + model.aero["D_cable_half"]
    trail = math.atan2(drag_tot, W)
    L_eq = model.L_tow + model.aero["T_eq_est"] / model.k_t
    th_g = _initial_pitch_guess(model)
    R_init = quat_to_dcm(euler_to_quat(0.0, th_g, math.pi))
    att = np.array([L_eq * math.sin(trail), 0.0, L_eq * math.cos(trail)])
    pos_g = att - R_init @ np.array([model.rig["dx_eff"], 0.0, -model.rig["r_top_eff"]])
    y0 = np.array([pos_g[0], 0.0, pos_g[2], 0, 0, 0, 0.0, th_g, math.pi, 0, 0, 0], dtype=float)

    saved_cant, saved_gust = model.fin_cant_rad, model.gust_mps
    model.fin_cant_rad, model.gust_mps = 0.0, 0.0

    def res3(x3):
        yt = y0.copy()
        yt[0], yt[2], yt[7] = x3
        dy = model.rhs_euler12(yt)
        return np.array([dy[3], dy[5], dy[10]])

    sol = root(res3, [y0[0], y0[2], y0[7]], method="hybr")
    y_trim = y0.copy()
    if sol.success:
        y_trim[0], y_trim[2], y_trim[7] = sol.x
    model.fin_cant_rad, model.gust_mps = saved_cant, saved_gust
    return y_trim


def solve_in_turn_trim(model: TetheredSensorModel) -> np.ndarray:
    model._last_r_J_b = model.r_J_nom_b.copy()
    W = model.m * model.cfg["g"]
    R_t = model.turn_radius_m or 20.0
    a_c = (model.V_mps ** 2) / R_t
    bank = math.atan2(a_c, model.cfg["g"])
    drag_tot = model.aero["D_sensor"] + model.aero["D_cable_half"]
    T_est = math.sqrt(W**2 + (model.m * a_c) ** 2 + drag_tot**2)
    L_eq = model.L_tow + T_est / model.k_t
    th_g = _initial_pitch_guess(model)
    psi_g = math.pi - math.atan2(model.L_tow * math.sin(bank) * (model.V_mps / R_t), model.V_mps)
    R_init = quat_to_dcm(euler_to_quat(bank, th_g, psi_g))

    yz_proj = L_eq * math.cos(math.atan2(drag_tot, math.hypot(W, model.m * a_c)))
    att = np.array([L_eq * (drag_tot / T_est), yz_proj * math.sin(bank), yz_proj * math.cos(bank)])
    pos_g = att - R_init @ np.array([model.rig["dx_eff"], 0.0, -model.rig["r_top_eff"]])
    y0 = np.array([pos_g[0], pos_g[1], pos_g[2], 0, 0, 0, bank, th_g, psi_g, 0, 0, 0], dtype=float)

    saved_cant, saved_gust = model.fin_cant_rad, model.gust_mps
    model.fin_cant_rad, model.gust_mps = 0.0, 0.0

    def res6(x6):
        yt = y0.copy()
        yt[0], yt[1], yt[2], yt[6], yt[7], yt[8] = x6
        dy = model.rhs_euler12(yt, t_eval=0.0)
        return np.array([dy[3], dy[4], dy[5], dy[9], dy[10], dy[11]])

    sol = root(res6, [y0[0], y0[1], y0[2], y0[6], y0[7], y0[8]], method="hybr")
    y_eq = y0.copy()
    if sol.success:
        y_eq[0], y_eq[1], y_eq[2], y_eq[6], y_eq[7], y_eq[8] = sol.x
    model.fin_cant_rad, model.gust_mps = saved_cant, saved_gust
    return y_eq


def compute_exact_tethered_static_stability(model: TetheredSensorModel, y_trim: np.ndarray) -> Dict:
    saved_cant, saved_gust = model.fin_cant_rad, model.gust_mps
    model.fin_cant_rad, model.gust_mps = 0.0, 0.0

    pos, vel = y_trim[0:3], y_trim[3:6]
    phi0, th0, psi0 = y_trim[6:9]
    eps = 1e-4

    def eval_moments(dphi: float, dth: float, dpsi: float):
        R_ib = quat_to_dcm(euler_to_quat(phi0 + dphi, th0 + dth, psi0 + dpsi))
        _, _, info = model.forces_and_moments(0.0, pos, vel, R_ib, np.zeros(3))
        return info["M_aero_b"], info["M_tether_b"]

    ma_p, mt_p = eval_moments(0.0, +eps, 0.0)
    ma_m, mt_m = eval_moments(0.0, -eps, 0.0)
    K_th_aero = -(ma_p[1] - ma_m[1]) / (2.0 * eps)
    K_th_teth = -(mt_p[1] - mt_m[1]) / (2.0 * eps)

    ma_p, mt_p = eval_moments(0.0, 0.0, +eps)
    ma_m, mt_m = eval_moments(0.0, 0.0, -eps)
    K_psi_aero = -(ma_p[2] - ma_m[2]) / (2.0 * eps)
    K_psi_teth = -(mt_p[2] - mt_m[2]) / (2.0 * eps)

    ma_p, mt_p = eval_moments(+eps, 0.0, 0.0)
    ma_m, mt_m = eval_moments(-eps, 0.0, 0.0)
    K_phi_aero = -(ma_p[0] - ma_m[0]) / (2.0 * eps)
    K_phi_teth = -(mt_p[0] - mt_m[0]) / (2.0 * eps)

    model.fin_cant_rad, model.gust_mps = saved_cant, saved_gust

    denom = max(1e-6, model.aero["q_bar"] * model.geom.S_ref * model.aero["CN_alpha_tot"] * model.geom.D)
    return {
        "theta_trim_deg": math.degrees(th0),
        "trail_trim_deg": math.degrees(math.atan2(pos[0], max(1e-4, pos[2]))),
        "K_pitch_aero": K_th_aero, "K_pitch_tether": K_th_teth, "K_pitch_tot": K_th_aero + K_th_teth,
        "K_yaw_aero": K_psi_aero, "K_yaw_tether": K_psi_teth, "K_yaw_tot": K_psi_aero + K_psi_teth,
        "K_roll_aero": K_phi_aero, "K_roll_tether": K_phi_teth, "K_roll_tot": K_phi_aero + K_phi_teth,
        "SM_pitch_eff_cal": (K_th_aero + K_th_teth) / denom,
        "SM_yaw_eff_cal": (K_psi_aero + K_psi_teth) / denom,
    }


def compute_modal_analysis(model: TetheredSensorModel, y_trim: np.ndarray, t_eval: float = 0.0) -> List[Dict]:
    saved_cant, saved_gust = model.fin_cant_rad, model.gust_mps
    model.fin_cant_rad, model.gust_mps = 0.0, 0.0

    A = np.zeros((12, 12))
    eps = 1e-6
    for j in range(12):
        yp, ym = y_trim.copy(), y_trim.copy()
        yp[j] += eps
        ym[j] -= eps
        A[:, j] = (model.rhs_euler12(yp, t_eval=t_eval) - model.rhs_euler12(ym, t_eval=t_eval)) / (2.0 * eps)

    model.fin_cant_rad, model.gust_mps = saved_cant, saved_gust
    evals, evecs = eig(A)

    w_p = math.sqrt(model.cfg["g"] / model.L_tow)
    scales = np.array([
        model.L_tow, model.L_tow, model.L_tow,
        model.L_tow * w_p, model.L_tow * w_p, model.L_tow * w_p,
        1.0, 1.0, 1.0,
        w_p, w_p, w_p,
    ])

    modes = []
    for k, lam in enumerate(evals):
        if lam.imag < -1e-6:
            continue
        wn = abs(lam)
        if wn < 1e-4:
            continue
        zeta = -lam.real / wn
        wd = abs(lam.imag)
        t_half = (math.log(2.0) / (-lam.real)) if lam.real < -1e-6 else (-math.log(2.0) / lam.real if lam.real > 1e-6 else float("inf"))

        vn = np.abs(evecs[:, k]) / scales
        e_pend = float(np.sum(vn[0:2] ** 2))
        e_ax = float(vn[2] ** 2)
        e_roll, e_pitch, e_yaw = float(vn[6] ** 2), float(vn[7] ** 2), float(vn[8] ** 2)
        e_tot = max(1e-12, e_pend + e_ax + e_roll + e_pitch + e_yaw)
        part = {
            "Pend": 100.0 * e_pend / e_tot, "Axial": 100.0 * e_ax / e_tot,
            "Roll": 100.0 * e_roll / e_tot, "Pitch": 100.0 * e_pitch / e_tot, "Yaw": 100.0 * e_yaw / e_tot,
        }
        dom_key = max(part, key=part.get)
        if wn > 55.0 and dom_key in ("Axial", "Pitch", "Roll"):
            name = f"Elastic {dom_key} (Cable/Bridle)"
        elif dom_key == "Pend":
            name = "Pendulum Swing"
        else:
            name = f"{dom_key} Mode"

        modes.append({
            "name": name, "lambda": lam, "wn_rads": wn, "wn_hz": wn / (2.0 * math.pi),
            "wd_rads": wd, "zeta": zeta, "t_half": t_half, "part": part, "is_elastic": wn > 55.0,
        })

    modes.sort(key=lambda m: m["wn_rads"])
    return modes


def run_nonlinear_transient(
    model: TetheredSensorModel, y_start: np.ndarray, cfg: Dict,
    t_end: float, apply_swing_perturb: bool = True, n_pts: int = 360,
) -> Dict:
    if apply_swing_perturb:
        sw = math.radians(cfg["init_swing_deg"])
        r_yz = math.hypot(y_start[1], y_start[2])
        pos_init = np.array([y_start[0], r_yz * math.sin(sw), r_yz * math.cos(sw)])
        vel_init = np.zeros(3)
        q_init = euler_to_quat(y_start[6], y_start[7], y_start[8])
        om_init = np.deg2rad(cfg["init_rates_dps"])
    else:
        pos_init, vel_init = y_start[0:3].copy(), y_start[3:6].copy()
        q_init = euler_to_quat(y_start[6], y_start[7], y_start[8])
        om_init = y_start[9:12].copy()

    state0 = np.concatenate([pos_init, vel_init, q_init, om_init])
    t_eval = np.linspace(0.0, t_end, n_pts)
    sol = solve_ivp(model.rhs_quat, (0.0, t_end), state0, t_eval=t_eval, method="LSODA", rtol=1e-5, atol=1e-7)

    N = len(sol.t)
    n_legs = len(model.r_lugs_b)
    phi, theta, psi_err = np.zeros(N), np.zeros(N), np.zeros(N)
    swing_ang, beta_arr, T_main_arr = np.zeros(N), np.zeros(N), np.zeros(N)
    T_legs_arr = np.zeros((n_legs, N))
    r_J_arr, v_air_rel_arr = np.zeros((3, N)), np.zeros((3, N))
    phases: List[str] = []
    v_ac_arr, omega_z_dps_arr = np.zeros(N), np.zeros(N)

    # Reconstruct 2D ground track of the aircraft & sensor
    ac_x, ac_y, ac_psi = np.zeros(N), np.zeros(N), np.zeros(N)
    sens_wx, sens_wy = np.zeros(N), np.zeros(N)

    for i in range(N):
        pos_i, vel_i = sol.y[0:3, i], sol.y[3:6, i]
        q, om = sol.y[6:10, i], sol.y[10:13, i]
        p_a, t_a, ps_a = quat_to_euler(q)
        phi[i] = math.degrees(p_a)
        theta[i] = math.degrees(t_a)
        psi_err[i] = math.degrees((ps_a - math.pi + math.pi) % (2 * math.pi) - math.pi)
        swing_ang[i] = math.degrees(math.atan2(pos_i[1], max(1e-4, pos_i[2])))
        _, _, info = model.forces_and_moments(sol.t[i], pos_i, vel_i, quat_to_dcm(q), om)
        T_main_arr[i] = info["T_main"]
        T_legs_arr[:, i] = info["T_legs"]
        r_J_arr[:, i] = info["r_J"]
        v_air_rel_arr[:, i] = info["V_air_rel_i"]
        beta_arr[i] = info["beta_deg"]
        phases.append(info["phase"])
        v_ac_arr[i] = info["v_ac"]
        omega_z_dps_arr[i] = math.degrees(info["omega_z"])

        if i > 0:
            dt_i = sol.t[i] - sol.t[i - 1]
            # Aircraft turns left (+heading in standard 2D X-Y plot when omega_z > 0)
            ac_psi[i] = ac_psi[i - 1] + 0.5 * (math.radians(omega_z_dps_arr[i - 1]) + info["omega_z"]) * dt_i
            psi_m = 0.5 * (ac_psi[i - 1] + ac_psi[i])
            v_m = 0.5 * (v_ac_arr[i - 1] + info["v_ac"])
            ac_x[i] = ac_x[i - 1] + v_m * math.cos(psi_m) * dt_i
            ac_y[i] = ac_y[i - 1] + v_m * math.sin(psi_m) * dt_i

        # Map path-frame (+X aft, +Y outboard/right) onto 2D world ground track
        ch, sh = math.cos(ac_psi[i]), math.sin(ac_psi[i])
        sens_wx[i] = ac_x[i] - pos_i[0] * ch + pos_i[1] * sh
        sens_wy[i] = ac_y[i] - pos_i[0] * sh - pos_i[1] * ch

    phi_twist = (phi - swing_ang + 180.0) % 360.0 - 180.0
    rates_dps = np.rad2deg(sol.y[10:13, :])
    turn_idx = np.where(np.diff(np.sign(sol.y[4, :])) != 0)[0]
    n4 = max(1, N // 4)
    roll_div = (float(np.sqrt(np.mean(phi_twist[-n4:] ** 2))) > 1.5 * max(5.0, float(np.sqrt(np.mean(phi_twist[:n4] ** 2))))) or (np.max(np.abs(phi_twist)) > 45.0)

    out = {
        "t": sol.t, "pos": sol.y[0:3, :], "vel": sol.y[3:6, :], "quat": sol.y[6:10, :],
        "r_J": r_J_arr, "v_air_rel": v_air_rel_arr, "rates_dps": rates_dps,
        "phi_deg": phi, "phi_twist_deg": phi_twist, "theta_deg": theta,
        "psi_err_deg": psi_err, "beta_deg": beta_arr, "swing_deg": swing_ang,
        "T_main_N": T_main_arr, "T_legs_N": T_legs_arr, "lug_names": model.lug_names,
        "phases": phases, "v_ac": v_ac_arr, "omega_z_dps": omega_z_dps_arr,
        "ac_x": ac_x, "ac_y": ac_y, "ac_psi_deg": np.rad2deg(ac_psi),
        "sens_wx": sens_wx, "sens_wy": sens_wy,
        "peak_tensions": [float(np.max(T_legs_arr[k])) for k in range(n_legs)],
        "slack_pcts": [float(100.0 * np.mean(T_legs_arr[k] < 0.05)) for k in range(n_legs)],
        "turn_idx": turn_idx, "max_pitch": float(np.max(np.abs(theta))),
        "max_yaw": float(np.max(np.abs(psi_err))), "max_beta": float(np.max(np.abs(beta_arr))),
        "max_twist": float(np.max(np.abs(phi_twist))), "max_swing": float(np.max(np.abs(swing_ang))),
        "min_swing_inboard": float(np.min(swing_ang)), "peak_T_main": float(np.max(T_main_arr)),
        "roll_diverging": roll_div,
    }
    if model.loop_schedule is not None:
        ls = model.loop_schedule
        out["turn_windows"] = [(ls.t1, ls.t2), (ls.t3, ls.t4)]
    return out


def run_selected_scenarios(
    geom: ExtractedGeometry, cfg: Dict, selected_scenarios: List[str],
    compute_modes: bool = True, run_transients: bool = True,
) -> Dict:
    """On-demand runner for any subset of ['loop', 'exit', 'flight', 'tunnel']."""
    x_cg = cfg["x_cg"]
    rig = build_bridle_rig(geom, cfg)
    I_auto = geom.I_unit_mass * cfg["mass_kg"]
    I_diag = np.array([
        cfg["Ixx"] if cfg["Ixx"] is not None else I_auto[0],
        cfg["Iyy"] if cfg["Iyy"] is not None else I_auto[1],
        cfg["Izz"] if cfg["Izz"] is not None else I_auto[2],
    ], dtype=float)

    results = {"geom": geom, "rig": rig, "I_diag": I_diag, "scenarios": {}}

    for sc in selected_scenarios:
        if sc == "tunnel":
            V_mps = cfg["V_tunnel_kmph"] / 3.6
            aero = compute_aero_breakdown(geom, x_cg, V_mps, cfg)
            model = TetheredSensorModel(geom, aero, rig, I_diag, V_mps, 0.0, cfg)
            y_trim = solve_straight_trim(model)
            static = compute_exact_tethered_static_stability(model, y_trim)
            modes = compute_modal_analysis(model, y_trim) if compute_modes else []
            trans = run_nonlinear_transient(model, y_trim, cfg, cfg["t_sim_end"], True) if run_transients else None
            label = f"Wind Tunnel ({cfg['V_tunnel_kmph']:.0f} km/h)"
        elif sc == "flight":
            V_mps = cfg["V_flight_kmph"] / 3.6
            aero = compute_aero_breakdown(geom, x_cg, V_mps, cfg)
            model = TetheredSensorModel(geom, aero, rig, I_diag, V_mps, cfg["flight_crosswind_kmph"] / 3.6, cfg)
            y_trim = solve_straight_trim(model)
            static = compute_exact_tethered_static_stability(model, y_trim)
            modes = compute_modal_analysis(model, y_trim) if compute_modes else []
            trans = run_nonlinear_transient(model, y_trim, cfg, cfg["t_sim_end"], True) if run_transients else None
            label = f"Straight Flight ({cfg['V_flight_kmph']:.0f} km/h)"
        elif sc == "exit":
            V_mps = cfg["turn_speed_mps"]
            aero = compute_aero_breakdown(geom, x_cg, V_mps, cfg)
            model = TetheredSensorModel(
                geom, aero, rig, I_diag, V_mps, 0.0, cfg,
                turn_radius_m=cfg["turn_radius_m"], turn_exit_s=cfg["turn_exit_s"],
                exit_speed_mps=cfg["exit_speed_mps"],
            )
            y_trim = solve_in_turn_trim(model)
            static = compute_exact_tethered_static_stability(model, y_trim)
            modes = compute_modal_analysis(model, y_trim, t_eval=0.0) if compute_modes else []
            trans = run_nonlinear_transient(model, y_trim, cfg, cfg["t_exit_end"], False) if run_transients else None
            label = f"Turn->Straight ({cfg['turn_radius_m']:.0f}m @ {V_mps:.0f}m/s)"
        elif sc == "loop":
            sched = RacetrackLoopSchedule(cfg)
            V_mps = cfg["loop_straight_speed_mps"]
            aero = compute_aero_breakdown(geom, x_cg, V_mps, cfg)
            model = TetheredSensorModel(
                geom, aero, rig, I_diag, V_mps, 0.0, cfg, loop_schedule=sched,
            )
            y_trim = solve_straight_trim(model)
            static = compute_exact_tethered_static_stability(model, y_trim)
            modes = compute_modal_analysis(model, y_trim, t_eval=0.0) if compute_modes else []
            trans = run_nonlinear_transient(model, y_trim, cfg, sched.t_total, False, n_pts=680) if run_transients else None
            label = f"Full Loop (300m + {cfg['loop_turn_radius_m']:.0f}mR x2)"
        else:
            continue

        results["scenarios"][sc] = {
            "label": label, "aero": aero, "static": static, "modes": modes, "trans": trans,
        }

    return results