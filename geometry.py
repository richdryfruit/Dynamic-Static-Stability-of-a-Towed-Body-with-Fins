"""OpenRocket (.ork), STEP (.step/.stp), STL/OBJ, and parametric geometry loader."""

import math
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


def trapz_compat(y: np.ndarray, x: np.ndarray) -> float:
    """NumPy 1.x & 2.x compatible trapezoidal integration."""
    fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(fn(y, x))


@dataclass
class ExtractedGeometry:
    L: float
    D: float
    R: float
    S_ref: float
    L_nose: float
    X_nose_cp: float
    L_boattail: float
    x_bt_start: float
    d_aft: float
    X_bt_cp: float
    S_planform_body: float
    S_wetted: float
    n_fins: int
    c_r: float
    c_t: float
    s: float                          # Tip overhang beyond main cylinder radius R (m)
    x_le_root: float
    sweep_deg: float
    vertices: np.ndarray
    faces: np.ndarray
    volume_est: float
    I_unit_mass: np.ndarray
    xs_prof: np.ndarray
    rs_prof: np.ndarray
    fin_thick: float = 0.003
    ork_mass_override: Optional[float] = None
    ork_cg_override: Optional[float] = None

    def r_at_x(self, xq: float) -> float:
        return float(np.interp(np.clip(xq, 0.0, self.L), self.xs_prof, self.rs_prof))


def _slender_body_cp(xs: np.ndarray, rs: np.ndarray) -> float:
    """Exact slender-body CP for any axisymmetric segment r(x): (x1*S1 - x0*S0 - V) / (S1 - S0)."""
    S = math.pi * (rs ** 2)
    dS = float(S[-1] - S[0])
    if abs(dS) < 1e-11:
        return float(0.5 * (xs[0] + xs[-1]))
    vol = trapz_compat(S, xs)
    x_cp = (float(xs[-1] * S[-1]) - float(xs[0] * S[0]) - vol) / dS
    return float(np.clip(x_cp, xs[0], xs[-1]))


def _get_text(elem: ET.Element, tag: str) -> Optional[str]:
    child = elem.find(tag)
    return child.text.strip() if (child is not None and child.text is not None) else None


def _get_float(elem: ET.Element, tag: str, default: float = 0.0) -> float:
    txt = _get_text(elem, tag)
    if txt is None:
        return default
    try:
        return float(txt)
    except ValueError:
        return default


def _parse_ork_radius(text: Optional[str], fallback: float) -> Tuple[float, bool]:
    if not text:
        return fallback, True
    parts = text.strip().split()
    is_auto = parts[0].lower() == "auto"
    for tok in parts:
        try:
            return float(tok), is_auto
        except ValueError:
            continue
    return fallback, True


def _eval_nose_profile(u: np.ndarray, R: float, shape: str, param: float) -> np.ndarray:
    u = np.clip(u, 0.0, 1.0)
    sh = (shape or "ogive").lower()
    if sh == "conical":
        return R * u
    if sh == "ellipsoid":
        return R * np.sqrt(np.maximum(0.0, 2.0 * u - u**2))
    if sh == "parabolic":
        k = np.clip(param, 0.0, 1.0)
        return R * (2.0 * u - k * u**2) / max(1e-6, 2.0 - k)
    if sh == "power":
        n = np.clip(param if param > 0 else 0.5, 0.05, 1.0)
        return R * (u ** n)
    if sh == "haack":
        th = np.arccos(np.clip(1.0 - 2.0 * u, -1.0, 1.0))
        return (R / math.sqrt(math.pi)) * np.sqrt(
            np.maximum(0.0, th - 0.5 * np.sin(2.0 * th) + param * (np.sin(th) ** 3))
        )
    return R * np.sin(0.5 * math.pi * u) ** 0.78


def _eval_transition_profile(u: np.ndarray, r0: float, r1: float, shape: str) -> np.ndarray:
    u = np.clip(u, 0.0, 1.0)
    sh = (shape or "conical").lower()
    if sh in ("ogive", "ellipsoid", "parabolic"):
        if r1 < r0:
            return r0 + (r1 - r0) * (1.0 - np.sqrt(np.maximum(0.0, 1.0 - u**2)))
        return r0 + (r1 - r0) * np.sqrt(np.maximum(0.0, 2.0 * u - u**2))
    return r0 + (r1 - r0) * u


def _resolve_ork_axial_offset(comp: ET.Element, parent_x0: float, parent_x1: float, comp_len: float) -> float:
    tag = comp.find("axialoffset")
    attr_name = "method"
    if tag is None:
        tag = comp.find("position")
        attr_name = "type"
    if tag is None or tag.text is None:
        return parent_x1 - comp_len

    method = (tag.attrib.get(attr_name, "bottom")).lower()
    try:
        val = float(tag.text.strip())
    except ValueError:
        val = 0.0

    if method == "top":
        return parent_x0 + val
    if method == "middle":
        return 0.5 * (parent_x0 + parent_x1) + val - 0.5 * comp_len
    if method == "absolute":
        return val
    return (parent_x1 + val) - comp_len


def build_mesh_from_profile(
    xs_prof: np.ndarray, rs_prof: np.ndarray, fin_specs: List[Dict],
) -> Tuple[np.ndarray, np.ndarray]:
    n_th = 24
    thetas = np.linspace(0.0, 2.0 * math.pi, n_th, endpoint=False)
    verts: List[List[float]] = []
    faces: List[List[int]] = []

    verts.append([float(xs_prof[0]), 0.0, 0.0])
    ring_starts = []
    for ix in range(1, len(xs_prof)):
        x_val = float(xs_prof[ix])
        r_val = max(1e-4, float(rs_prof[ix]))
        ring_starts.append(len(verts))
        for th in thetas:
            verts.append([x_val, r_val * math.cos(th), r_val * math.sin(th)])

    tail_idx = len(verts)
    verts.append([float(xs_prof[-1]), 0.0, 0.0])

    if ring_starts:
        r0 = ring_starts[0]
        for j in range(n_th):
            faces.append([0, r0 + j, r0 + (j + 1) % n_th])

    for ir in range(len(ring_starts) - 1):
        r0, r1 = ring_starts[ir], ring_starts[ir + 1]
        for j in range(n_th):
            jn = (j + 1) % n_th
            faces.append([r0 + j, r1 + j, r1 + jn])
            faces.append([r0 + j, r1 + jn, r0 + jn])

    if ring_starts:
        rl = ring_starts[-1]
        for j in range(n_th):
            faces.append([tail_idx, rl + (j + 1) % n_th, rl + j])

    for fspec in fin_specs:
        n_fins = fspec["n_fins"]
        ht = max(0.001, 0.5 * fspec.get("thickness", 0.003))
        poly = fspec["poly_xr"]
        m_pts = len(poly)
        if m_pts < 3:
            continue

        # Clock 4-fin in X (45 deg) or 6-fin (30 deg) so top dorsal spine (0 deg) is clear
        base_rot = fspec.get("rotation_rad", 0.0)
        if abs(base_rot) < 1e-4:
            if n_fins == 6:
                base_rot = math.radians(30.0)
            elif n_fins == 4:
                base_rot = math.radians(45.0)

        for k in range(n_fins):
            ang = k * (2.0 * math.pi / n_fins) + base_rot
            ca, sa = math.cos(ang), math.sin(ang)
            b_idx = len(verts)
            for sign in (-1.0, 1.0):
                for px, pr in poly:
                    y = pr * ca - sign * ht * sa
                    z = pr * sa + sign * ht * ca
                    verts.append([px, y, z])

            for i in range(1, m_pts - 1):
                faces.append([b_idx + 0, b_idx + i, b_idx + i + 1])
                faces.append([b_idx + m_pts, b_idx + m_pts + i + 1, b_idx + m_pts + i])
            for e in range(m_pts):
                en = (e + 1) % m_pts
                faces.append([b_idx + e, b_idx + m_pts + e, b_idx + m_pts + en])
                faces.append([b_idx + e, b_idx + m_pts + en, b_idx + en])

    return np.asarray(verts, dtype=float), np.asarray(faces, dtype=int)


def rebuild_geometry_with_fins(
    base_geom: ExtractedGeometry,
    n_fins: int,
    c_r: float,
    c_t: float,
    s: float,
    x_le_root: float,
    sweep_deg: float,
    rebuild_mesh: bool = True,
) -> ExtractedGeometry:
    """Return a geometry copy with updated fin planform (fast when rebuild_mesh=False)."""
    r_le = base_geom.r_at_x(x_le_root)
    r_te = base_geom.r_at_x(x_le_root + c_r)
    dx_sw = s * math.tan(math.radians(sweep_deg))

    if rebuild_mesh:
        fspec = [{
            "n_fins": n_fins,
            "thickness": base_geom.fin_thick,
            "rotation_rad": 0.0,
            "poly_xr": [
                (x_le_root, max(0.002, r_le * 0.90)),
                (x_le_root + c_r, max(0.002, r_te * 0.90)),
                (x_le_root + dx_sw + c_t, base_geom.R + s),
                (x_le_root + dx_sw, base_geom.R + s),
            ],
        }]
        verts, faces = build_mesh_from_profile(base_geom.xs_prof, base_geom.rs_prof, fspec)
    else:
        verts, faces = base_geom.vertices, base_geom.faces

    ds_prof = np.hypot(np.diff(base_geom.xs_prof), np.diff(base_geom.rs_prof))
    r_mid_seg = 0.5 * (base_geom.rs_prof[:-1] + base_geom.rs_prof[1:])
    S_wetted_body = float(np.sum(2.0 * math.pi * r_mid_seg * ds_prof))
    r_root_avg = 0.5 * (r_le + r_te)
    s_exp = max(0.005, (base_geom.R + s) - r_root_avg)
    S_wetted = S_wetted_body + 2.0 * n_fins * (0.5 * (c_r + c_t) * s_exp)

    Ixx_u = 0.5 * base_geom.R**2 + 0.08 * (s**2)
    Iyy_u = (1.0 / 12.0) * (3.0 * base_geom.R**2 + base_geom.L**2)

    return ExtractedGeometry(
        L=base_geom.L, D=base_geom.D, R=base_geom.R, S_ref=base_geom.S_ref,
        L_nose=base_geom.L_nose, X_nose_cp=base_geom.X_nose_cp,
        L_boattail=base_geom.L_boattail, x_bt_start=base_geom.x_bt_start,
        d_aft=base_geom.d_aft, X_bt_cp=base_geom.X_bt_cp,
        S_planform_body=base_geom.S_planform_body, S_wetted=S_wetted,
        n_fins=n_fins, c_r=c_r, c_t=c_t, s=s, x_le_root=x_le_root, sweep_deg=sweep_deg,
        vertices=verts, faces=faces, volume_est=base_geom.volume_est,
        I_unit_mass=np.array([Ixx_u, Iyy_u, Iyy_u]),
        xs_prof=base_geom.xs_prof, rs_prof=base_geom.rs_prof,
        fin_thick=base_geom.fin_thick,
        ork_mass_override=base_geom.ork_mass_override,
        ork_cg_override=base_geom.ork_cg_override,
    )


def load_geometry_from_ork(filepath: str, cfg: Dict) -> ExtractedGeometry:
    """Parse an OpenRocket (.ork) file (ZIP or plain XML) with exact nose & boat-tail CP."""
    if zipfile.is_zipfile(filepath):
        with zipfile.ZipFile(filepath, "r") as zf:
            xml_candidates = [n for n in zf.namelist() if n.lower().endswith((".ork", ".xml"))]
            if not xml_candidates:
                raise RuntimeError(f"No rocket.ork XML found inside ZIP archive '{filepath}'.")
            target = "rocket.ork" if "rocket.ork" in xml_candidates else xml_candidates[0]
            xml_bytes = zf.read(target)
        root_xml = ET.fromstring(xml_bytes)
    else:
        root_xml = ET.parse(filepath).getroot()

    rocket_el = root_xml.find("rocket")
    if rocket_el is None:
        raise RuntimeError(f"Invalid OpenRocket file '{filepath}': missing <rocket> element.")

    ork_mass_ov = _get_float(rocket_el, "overridemass") if _get_text(rocket_el, "overridemass") is not None else None
    ork_cg_ov = _get_float(rocket_el, "overridecgx") if _get_text(rocket_el, "overridecgx") is not None else None

    raw_segments = []
    for stage in rocket_el.findall(".//stage"):
        if ork_mass_ov is None and _get_text(stage, "overridemass") is not None:
            ork_mass_ov = _get_float(stage, "overridemass")
        if ork_cg_ov is None and _get_text(stage, "overridecgx") is not None:
            ork_cg_ov = _get_float(stage, "overridecgx")

        sub = stage.find("subcomponents")
        if sub is None:
            continue
        for comp in sub:
            tag = comp.tag.lower()
            if tag in ("nosecone", "bodytube", "transition"):
                length = _get_float(comp, "length", 0.0)
                if tag == "nosecone":
                    r_aft, aft_auto = _parse_ork_radius(_get_text(comp, "aftradius"), 0.0275)
                    raw_segments.append({
                        "type": "nosecone", "elem": comp, "length": length,
                        "r0": 0.0, "r0_auto": False, "r1": r_aft, "r1_auto": aft_auto,
                        "shape": _get_text(comp, "shape") or "ogive",
                        "param": _get_float(comp, "shapeparameter", 0.0),
                    })
                elif tag == "bodytube":
                    rad, rad_auto = _parse_ork_radius(_get_text(comp, "radius"), 0.0275)
                    raw_segments.append({
                        "type": "bodytube", "elem": comp, "length": length,
                        "r0": rad, "r0_auto": rad_auto, "r1": rad, "r1_auto": rad_auto,
                    })
                elif tag == "transition":
                    r0, r0_auto = _parse_ork_radius(_get_text(comp, "foreradius"), 0.0275)
                    r1, r1_auto = _parse_ork_radius(_get_text(comp, "aftradius"), 0.012)
                    raw_segments.append({
                        "type": "transition", "elem": comp, "length": length,
                        "r0": r0, "r0_auto": r0_auto, "r1": r1, "r1_auto": r1_auto,
                        "shape": _get_text(comp, "shape") or "conical",
                    })

    if not raw_segments:
        raise RuntimeError(f"No nosecone/bodytube/transition components found in '{filepath}'.")

    for i, seg in enumerate(raw_segments):
        if seg["r0_auto"] and i > 0:
            seg["r0"] = raw_segments[i - 1]["r1"]
            if seg["type"] == "bodytube":
                seg["r1"] = seg["r0"]
        if seg["r1_auto"] and i + 1 < len(raw_segments):
            seg["r1"] = raw_segments[i + 1]["r0"]
            if seg["type"] == "bodytube":
                seg["r0"] = seg["r1"]

    x_cursor = 0.0
    xs_list, rs_list = [], []
    for seg in raw_segments:
        x0 = x_cursor
        x1 = x_cursor + seg["length"]
        seg["x0"], seg["x1"] = x0, x1
        x_cursor = x1

        n_pts = 20 if seg["type"] != "bodytube" else 6
        u = np.linspace(0.0, 1.0, n_pts)
        xs_seg = x0 + u * seg["length"]
        if seg["type"] == "nosecone":
            rs_seg = _eval_nose_profile(u, seg["r1"], seg["shape"], seg["param"])
        elif seg["type"] == "transition":
            rs_seg = _eval_transition_profile(u, seg["r0"], seg["r1"], seg["shape"])
        else:
            rs_seg = np.full_like(u, seg["r0"])
        seg["xs_seg"], seg["rs_seg"] = xs_seg, rs_seg

        if xs_list:
            xs_seg, rs_seg = xs_seg[1:], rs_seg[1:]
        xs_list.append(xs_seg)
        rs_list.append(rs_seg)

    xs_prof = np.concatenate(xs_list)
    rs_prof = np.concatenate(rs_list)
    L_tot = float(xs_prof[-1])
    R_body = float(np.max(rs_prof))
    D_body = 2.0 * R_body
    S_ref = math.pi * R_body**2

    def r_at_x(xq: float) -> float:
        return float(np.interp(np.clip(xq, 0.0, L_tot), xs_prof, rs_prof))

    nose_segs = [s for s in raw_segments if s["type"] == "nosecone"]
    if nose_segs:
        ns = nose_segs[0]
        L_nose = float(ns["length"])
        X_nose_cp = _slender_body_cp(ns["xs_seg"], ns["rs_seg"])
    else:
        L_nose, X_nose_cp = 0.18 * L_tot, 0.08 * L_tot

    bt_segs = [s for s in raw_segments if s["type"] == "transition" and s["r1"] < s["r0"] - 1e-4]
    if bt_segs:
        bt = bt_segs[-1]
        L_boattail = float(bt["length"])
        x_bt_start = float(bt["x0"])
        d_aft = float(2.0 * bt["r1"])
        X_bt_cp = _slender_body_cp(bt["xs_seg"], bt["rs_seg"])
    else:
        L_boattail, x_bt_start, d_aft, X_bt_cp = 0.0, L_tot, D_body, L_tot

    fin_specs = []
    for seg in raw_segments:
        sub = seg["elem"].find("subcomponents")
        if sub is None:
            continue
        for f_el in sub:
            ftag = f_el.tag.lower()
            if ftag not in ("trapezoidfinset", "freeformfinset", "ellipticalfinset"):
                continue

            n_f = int(round(_get_float(f_el, "fincount", 4)))
            thick = _get_float(f_el, "thickness", 0.003)

            if ftag == "trapezoidfinset":
                c_r = _get_float(f_el, "rootchord", 0.08)
                c_t = _get_float(f_el, "tipchord", 0.04)
                h_fin = _get_float(f_el, "height", 0.04)
                if _get_text(f_el, "sweeplength") is not None:
                    dx_sw = _get_float(f_el, "sweeplength", 0.02)
                else:
                    sw_deg_raw = _get_float(f_el, "sweepangle", 30.0)
                    sw_rad = math.radians(sw_deg_raw) if abs(sw_deg_raw) > 1.6 else sw_deg_raw
                    dx_sw = h_fin * math.tan(sw_rad)
                x_le = _resolve_ork_axial_offset(f_el, seg["x0"], seg["x1"], c_r)
                r_tip = max(r_at_x(x_le), r_at_x(x_le + c_r)) + h_fin
                s_eff = max(0.005, r_tip - R_body)
                sweep_deg = math.degrees(math.atan2(dx_sw, max(1e-4, h_fin)))
                fin_specs.append({"n_fins": n_f, "c_r": c_r, "c_t": c_t, "s": s_eff, "x_le_root": x_le, "sweep_deg": sweep_deg, "thickness": thick})

            elif ftag == "freeformfinset":
                pts_el = f_el.find("finpoints")
                pts = [(float(p.attrib.get("x", 0.0)), float(p.attrib.get("y", 0.0))) for p in (pts_el.findall("point") if pts_el is not None else [])]
                if len(pts) < 3:
                    continue
                pxs, pys = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
                c_r = float(pxs.max() - pxs.min())
                x_le = _resolve_ork_axial_offset(f_el, seg["x0"], seg["x1"], c_r)
                pxs_abs = x_le + (pxs - pxs.min())
                r_tip_max = float(np.max([r_at_x(xa) + py for xa, py in zip(pxs_abs, pys)]))
                s_eff = max(0.005, r_tip_max - R_body)
                tip_mask = pys >= 0.85 * pys.max()
                x_le_tip, x_te_tip = float(pxs_abs[tip_mask].min()), float(pxs_abs[tip_mask].max())
                c_t = max(0.005, x_te_tip - x_le_tip)
                sweep_deg = math.degrees(math.atan2(max(0.0, x_le_tip - x_le), max(1e-4, float(pys.max()))))
                fin_specs.append({"n_fins": n_f, "c_r": c_r, "c_t": c_t, "s": s_eff, "x_le_root": x_le, "sweep_deg": sweep_deg, "thickness": thick})

            elif ftag == "ellipticalfinset":
                c_r = _get_float(f_el, "rootchord", 0.08)
                h_fin = _get_float(f_el, "height", 0.04)
                x_le = _resolve_ork_axial_offset(f_el, seg["x0"], seg["x1"], c_r)
                s_eff = max(0.005, r_at_x(x_le + 0.5 * c_r) + h_fin - R_body)
                fin_specs.append({"n_fins": n_f, "c_r": c_r, "c_t": 0.5 * c_r, "s": s_eff, "x_le_root": x_le, "sweep_deg": math.degrees(math.atan2(0.25 * c_r, max(1e-4, h_fin))), "thickness": thick})

    if fin_specs:
        pf = max(fin_specs, key=lambda f: f["x_le_root"])
        n_fins, c_r, c_t, s_ext, x_le_root, sweep_deg, fin_thick = (
            pf["n_fins"], pf["c_r"], pf["c_t"], pf["s"], pf["x_le_root"], pf["sweep_deg"], pf["thickness"]
        )
    else:
        n_fins, c_r, c_t, s_ext, x_le_root, sweep_deg, fin_thick = 6, 0.125, 0.099, 0.040, max(0.0, L_tot - 0.125), 33.2, 0.003

    # Apply explicit CONFIG overrides
    L_tot = cfg["override_L"] if cfg["override_L"] is not None else L_tot
    D_body = cfg["override_D"] if cfg["override_D"] is not None else D_body
    R_body = D_body / 2.0
    S_ref = math.pi * R_body**2
    n_fins = cfg["override_n_fins"] if cfg["override_n_fins"] is not None else n_fins
    c_r = cfg["override_c_r"] if cfg["override_c_r"] is not None else c_r
    c_t = cfg["override_c_t"] if cfg["override_c_t"] is not None else c_t
    s_ext = cfg["override_s"] if cfg["override_s"] is not None else s_ext
    x_le_root = cfg["override_x_le_root"] if cfg["override_x_le_root"] is not None else x_le_root
    sweep_deg = cfg["override_sweep_deg"] if cfg["override_sweep_deg"] is not None else sweep_deg

    base_geom = ExtractedGeometry(
        L=L_tot, D=D_body, R=R_body, S_ref=S_ref, L_nose=L_nose, X_nose_cp=X_nose_cp,
        L_boattail=L_boattail, x_bt_start=x_bt_start, d_aft=d_aft, X_bt_cp=X_bt_cp,
        S_planform_body=trapz_compat(2.0 * rs_prof, xs_prof), S_wetted=0.0,
        n_fins=n_fins, c_r=c_r, c_t=c_t, s=s_ext, x_le_root=x_le_root, sweep_deg=sweep_deg,
        vertices=np.zeros((1, 3)), faces=np.zeros((1, 3), dtype=int),
        volume_est=trapz_compat(math.pi * rs_prof**2, xs_prof), I_unit_mass=np.zeros(3),
        xs_prof=xs_prof, rs_prof=rs_prof, fin_thick=fin_thick,
        ork_mass_override=ork_mass_ov, ork_cg_override=ork_cg_ov,
    )
    return rebuild_geometry_with_fins(base_geom, n_fins, c_r, c_t, s_ext, x_le_root, sweep_deg, rebuild_mesh=True)


def build_parametric_geometry(cfg: Dict) -> ExtractedGeometry:
    L = cfg["override_L"] or 0.4196
    D = cfg["override_D"] or 0.055
    R = D / 2.0
    L_nose = cfg["override_L_nose"] or 0.065
    L_boattail = cfg["override_L_boattail"] or 0.060
    d_aft = cfg["override_d_aft"] or 0.024
    R_aft = d_aft / 2.0
    x_bt_start = L - L_boattail

    xs_prof = np.linspace(0.0, L, 48)
    rs_prof = np.zeros_like(xs_prof)
    for i, x in enumerate(xs_prof):
        if x < L_nose:
            u = x / L_nose
            rs_prof[i] = R * math.sqrt(max(0.0, 2.0 * u - u**2))
        elif x <= x_bt_start:
            rs_prof[i] = R
        else:
            u = (x - x_bt_start) / max(1e-5, L_boattail)
            rs_prof[i] = R - (R - R_aft) * (u ** 1.35)

    nose_m = xs_prof <= L_nose
    bt_m = xs_prof >= x_bt_start
    X_nose_cp = _slender_body_cp(xs_prof[nose_m], rs_prof[nose_m])
    X_bt_cp = _slender_body_cp(xs_prof[bt_m], rs_prof[bt_m])

    n_fins = cfg["override_n_fins"] if cfg["override_n_fins"] is not None else 6
    c_r = cfg["override_c_r"] if cfg["override_c_r"] is not None else 0.125
    c_t = cfg["override_c_t"] if cfg["override_c_t"] is not None else 0.099
    s = cfg["override_s"] if cfg["override_s"] is not None else 0.040
    x_le = cfg["override_x_le_root"] if cfg["override_x_le_root"] is not None else (L - c_r)
    sweep = cfg["override_sweep_deg"] if cfg["override_sweep_deg"] is not None else 33.2

    base = ExtractedGeometry(
        L=L, D=D, R=R, S_ref=math.pi * R**2, L_nose=L_nose, X_nose_cp=X_nose_cp,
        L_boattail=L_boattail, x_bt_start=x_bt_start, d_aft=d_aft, X_bt_cp=X_bt_cp,
        S_planform_body=trapz_compat(2.0 * rs_prof, xs_prof), S_wetted=0.0,
        n_fins=n_fins, c_r=c_r, c_t=c_t, s=s, x_le_root=x_le, sweep_deg=sweep,
        vertices=np.zeros((1, 3)), faces=np.zeros((1, 3), dtype=int),
        volume_est=trapz_compat(math.pi * rs_prof**2, xs_prof), I_unit_mass=np.zeros(3),
        xs_prof=xs_prof, rs_prof=rs_prof,
    )
    return rebuild_geometry_with_fins(base, n_fins, c_r, c_t, s, x_le, sweep, rebuild_mesh=True)


def load_geometry_from_cad(filepath: str, cfg: Dict) -> ExtractedGeometry:
    """Load STEP (.step/.stp) or STL/OBJ and extract body profile + fin dimensions."""
    lower = filepath.lower()
    if lower.endswith((".step", ".stp")):
        try:
            import cadquery as cq
            verts_raw, faces_raw = cq.importers.importStep(filepath).val().tessellate(0.002)
            verts = np.array([[v.x, v.y, v.z] for v in verts_raw], dtype=float)
            faces = np.array(faces_raw, dtype=int)
        except ImportError:
            import trimesh
            mesh = trimesh.load(filepath, force="mesh")
            verts, faces = np.asarray(mesh.vertices, dtype=float), np.asarray(mesh.faces, dtype=int)
    else:
        import trimesh
        mesh = trimesh.load(filepath, force="mesh")
        verts, faces = np.asarray(mesh.vertices, dtype=float), np.asarray(mesh.faces, dtype=int)

    if np.ptp(verts, axis=0).max() > 5.0:
        verts = verts * 1e-3

    vc = verts - verts.mean(axis=0)
    eigvals, eigvecs = np.linalg.eigh(np.cov(vc.T))
    R_pca = eigvecs[:, np.argsort(eigvals)[::-1]]
    if np.linalg.det(R_pca) < 0:
        R_pca[:, 2] *= -1.0
    v_al = vc @ R_pca
    x_min, x_max = v_al[:, 0].min(), v_al[:, 0].max()
    L = float(x_max - x_min)
    v_al[:, 0] -= x_min

    r_all = np.hypot(v_al[:, 1], v_al[:, 2])
    if r_all[v_al[:, 0] < 0.2 * L].mean() > r_all[v_al[:, 0] > 0.8 * L].mean():
        v_al[:, 0] = L - v_al[:, 0]
        v_al[:, 1] *= -1.0

    x, y, z = v_al[:, 0], v_al[:, 1], v_al[:, 2]
    r, theta = np.hypot(y, z), np.arctan2(z, y)
    n_sl = 44
    edges = np.linspace(0.0, L, n_sl + 1)
    xs_mid = 0.5 * (edges[:-1] + edges[1:])
    r_prof = np.array([np.percentile(r[(x >= edges[i]) & (x <= edges[i + 1])], 35) if np.any((x >= edges[i]) & (x <= edges[i + 1])) else 0.0 for i in range(n_sl)])
    R_body = float(np.percentile(r_prof, 85))
    D_body = 2.0 * R_body

    nose_idx = np.where(r_prof >= 0.95 * R_body)[0]
    L_nose = float(edges[nose_idx[0] + 1]) if len(nose_idx) > 0 else 0.18 * L
    if len(nose_idx) > 0 and nose_idx[-1] < n_sl - 2:
        x_bt_start = float(edges[nose_idx[-1] + 1])
        L_boattail = max(0.0, L - x_bt_start)
        d_aft = float(2.0 * max(0.005, r_prof[-1]))
    else:
        x_bt_start, L_boattail, d_aft = L, 0.0, D_body

    xs_full = np.concatenate([[0.0], xs_mid, [L]])
    rs_full = np.concatenate([[0.0], r_prof, [d_aft / 2.0]])
    X_nose_cp = _slender_body_cp(xs_full[xs_full <= L_nose], rs_full[xs_full <= L_nose]) if L_nose > 1e-4 else 0.0
    X_bt_cp = _slender_body_cp(xs_full[xs_full >= x_bt_start], rs_full[xs_full >= x_bt_start]) if L_boattail > 1e-4 else L

    tol = max(0.004, 0.12 * R_body)
    fm = r > (R_body + tol)
    if np.sum(fm) >= 12:
        xf, rf, thf = x[fm], r[fm], theta[fm]
        hist, _ = np.histogram(thf, bins=72, range=(-np.pi, np.pi))
        act = hist > max(1, 0.25 * hist.max())
        n_fins = max(3, len(np.where(np.diff(act.astype(int)) == 1)[0])) if np.any(act) else 4
        if act[0] and act[-1] and n_fins > 1:
            n_fins -= 1
        n_fins = n_fins if n_fins in (3, 4, 6, 8) else 4
        s_ext = float(rf.max() - R_body)
        rm, tm = rf <= (R_body + tol + 0.25 * s_ext), rf >= (R_body + 0.80 * s_ext)
        x_le_root = float(xf[rm].min()) if np.any(rm) else float(xf.min())
        c_r = max(0.01, (float(xf[rm].max()) if np.any(rm) else float(xf.max())) - x_le_root)
        c_t = max(0.005, float(xf[tm].max() - xf[tm].min())) if np.any(tm) else 0.5 * c_r
        sweep_deg = float(np.rad2deg(np.arctan2(max(0.0, float(xf[tm].min()) - x_le_root), max(1e-4, s_ext)))) if np.any(tm) else 30.0
    else:
        n_fins, c_r, c_t, s_ext, x_le_root, sweep_deg = 4, 0.095, 0.070, 0.040, max(0.0, L - 0.095), 32.0

    n_fins = cfg["override_n_fins"] if cfg["override_n_fins"] is not None else n_fins
    c_r = cfg["override_c_r"] if cfg["override_c_r"] is not None else c_r
    c_t = cfg["override_c_t"] if cfg["override_c_t"] is not None else c_t
    s_ext = cfg["override_s"] if cfg["override_s"] is not None else s_ext
    x_le_root = cfg["override_x_le_root"] if cfg["override_x_le_root"] is not None else x_le_root
    sweep_deg = cfg["override_sweep_deg"] if cfg["override_sweep_deg"] is not None else sweep_deg

    base = ExtractedGeometry(
        L=L, D=D_body, R=R_body, S_ref=math.pi * R_body**2, L_nose=L_nose, X_nose_cp=X_nose_cp,
        L_boattail=L_boattail, x_bt_start=x_bt_start, d_aft=d_aft, X_bt_cp=X_bt_cp,
        S_planform_body=trapz_compat(2.0 * rs_full, xs_full), S_wetted=0.0,
        n_fins=n_fins, c_r=c_r, c_t=c_t, s=s_ext, x_le_root=x_le_root, sweep_deg=sweep_deg,
        vertices=v_al, faces=faces[:: max(1, len(faces) // 480)] if len(faces) > 650 else faces,
        volume_est=trapz_compat(math.pi * rs_full**2, xs_full), I_unit_mass=np.zeros(3),
        xs_prof=xs_full, rs_prof=rs_full,
    )
    return rebuild_geometry_with_fins(base, n_fins, c_r, c_t, s_ext, x_le_root, sweep_deg, rebuild_mesh=True)