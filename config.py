"""Default physical parameters for babydragon.ork, 2.98 mm towline, 70 km/h tunnel & 40 mR loop."""

MODE_LABELS = {
    "4point": "4-Pt (2 Top + 2 Side)",
    "bridle": "2-Pt Top Bridle",
    "side": "2-Pt Side Bridle",
    "single": "1-Pt Top Single",
}
LABEL_TO_MODE = {v: k for k, v in MODE_LABELS.items()}

DEFAULT_CONFIG = {
    # --- Measured Mass & Principal Inertias (SI units) ---
    "mass_kg": 4.75,                  # Sensor mass (kg)
    "Ixx": 1.88e-3,                   # Roll inertia (kg*m^2) = 18.8 kg*cm^2
    "Iyy": 2.26e-2,                   # Pitch inertia (kg*m^2) = 226.1 kg*cm^2
    "Izz": 2.26e-2,                   # Yaw inertia (kg*m^2) = 226.1 kg*cm^2

    # --- CG Position (measured aft from nose tip, meters) ---
    "x_cg": 0.141,                    # 14.1 cm from nose tip
    "delta_cg": 0.008,                # +/- 8 mm CG uncertainty margin (m)

    # --- Unrestricted Bridle & Towline Attachment Positions (meters from nose tip) ---
    # Every point can be placed freely anywhere in [0, L] (ahead OR behind CG).
    "tow_mode": "4point",             # "4point", "bridle", "side", "single"
    "x_apex_m": None,                 # Bridle apex (or 1-Pt lug) x from nose (m)
    "x_top_fwd_m": None,              # Top-1 lug x from nose (m)
    "x_top_aft_m": None,              # Top-2 lug x from nose (m) — can be < x_cg
    "x_side_lug_m": None,             # Port/Stbd side lugs x from nose (m)
    "bridle_height_m": 0.115,         # Bridle apex height above main body top skin (m)
    "r_tow_radial_m": None,           # None -> follows local outer skin r(x) at each lug

    "default_apex_ahead_m": 0.004,
    "default_top_fwd_ahead_m": 0.035,
    "default_top_aft_behind_m": 0.030,
    "default_side_ahead_m": 0.004,

    # --- Measured 2.98 mm Towline (UHMWPE Core + Helical 26 AWG PTFE) ---
    "L_tow_m": 2.7432,                # 9 ft suspended length from anchor to skin (m)
    "d_tether": 0.00298,              # 2.98 mm outer diameter
    "m_tether_kg": 0.0237858,         # 23.7858 g total towline mass
    "k_tether": 23839.1847,           # Measured axial stiffness k_axial (N/m)
    "c_tether": 13.4165,              # Measured axial damping c_axial (N*s/m)
    "c_rope_trans": 0.4650,           # Measured transverse rope damping c_rope_nom (N*s/m)
    "C_D_cable": 1.17,                # Normal cable drag coeff (~3.67 N at 25 m/s)
    "k_bridle_leg": 85000.0,          # Short bridle leg axial stiffness (N/m)
    "c_bridle_leg": 25.0,             # Short bridle leg axial damping (N*s/m)

    # --- Straight-Line Operating Regimes ---
    "V_tunnel_kmph": 70.0,            # Wind-tunnel test speed (70 km/h = 19.44 m/s)
    "V_flight_kmph": 90.0,            # Straight cruise airspeed (90 km/h = 25.0 m/s)
    "rho_air": 1.225,                 # Air density (kg/m^3)
    "g": 9.80665,                     # Gravity (m/s^2)

    # --- Turn-to-Straight Roll-Out Transition ---
    "turn_radius_m": 40.0,            # Initial steady turn radius (40 m)
    "turn_speed_mps": 22.0,           # Tangential speed in turn (m/s)
    "exit_speed_mps": 22.0,           # Straight speed after roll-out (m/s)
    "turn_exit_s": 1.5,               # Roll-out duration from steady turn to straight (s)
    "t_exit_end": 12.0,               # Turn-to-straight simulation duration (s)

    # --- Full Racetrack Loop Mission (300 m -> 40 m R Semicircle -> 300 m -> 40 m R Semicircle) ---
    "loop_straight_len_m": 300.0,     # Straight leg length (m)
    "loop_turn_radius_m": 40.0,       # Semicircle turn radius (40 m radius = 80 m diameter)
    "loop_straight_speed_mps": 25.0,  # Straight leg cruise speed (90 km/h = 25.0 m/s)
    "loop_turn_speed_mps": 22.0,      # Speed through the 40 m radius semicircle turn (m/s)
    "loop_turn_ramp_s": 0.75,         # Smooth roll-in / roll-out ramp duration (s)
    "loop_speed_ramp_s": 1.5,         # Smooth decel/accel transition before/after turns (s)
    "loop_post_straight_s": 4.0,      # Extra straight coast after Turn 2 to watch swing decay (s)

    # --- Nonlinear Straight-Line Perturbations ---
    "t_sim_end": 10.0,
    "init_swing_deg": 35.0,
    "init_rates_dps": [15.0, 20.0, -25.0],
    "fin_cant_deg": 0.6,
    "flight_crosswind_kmph": 15.0,
    "gust_window_s": (3.0, 3.8),

    # --- Aerodynamic Constants ---
    "C_D0_body": 0.207,               # Zero-lift C_D from OpenRocket
    "C_Dc_crossflow": 1.15,           # Cylinder crossflow drag coefficient
    "C_D_fin_stall": 1.17,            # Post-stall flat-plate fin normal force coeff
    "alpha_stall_deg": 14.0,          # Fin stall onset angle (deg)
    "C_l_beta_body": -0.05,           # Residual body-vortex sideslip roll (/rad)
    "C_l_alpha_beta": -0.25,          # Residual alpha*beta vortex roll coupling (/rad^2)
    "max_fin_span_m": 0.040,          # Hard 4.0 cm max fin semispan cap

    # --- CSV Export Defaults ---
    "export_prefix": "babydragon_export",

    # --- Geometry Overrides (None -> auto-extracted from .ork / .step) ---
    "override_L": None,
    "override_D": None,
    "override_L_nose": None,
    "override_L_boattail": None,
    "override_d_aft": None,
    "override_n_fins": None,
    "override_c_r": None,
    "override_c_t": None,
    "override_s": None,
    "override_x_le_root": None,
    "override_sweep_deg": None,
}