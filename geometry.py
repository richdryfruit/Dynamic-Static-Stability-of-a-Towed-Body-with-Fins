"""OpenRocket (.ork), STEP (.step/.stp), STL/OBJ, and exact fin-polygon geometry loader."""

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
    s: float                          # Max radial overhang beyond main cylinder radius R (m)
    x_le_root: float
    sweep_deg: float
    vertices: np.ndarray
    faces: np.ndarray
    volume_est: float
    I_unit_mass: np.ndarray
    xs_prof: np.ndarray
    rs_prof: np.ndarray
    fin_outer_pts: np.ndarray         # Editable outer fin points [(x, r), ...] from Root LE -> Tip(s) -> Root TE
    fin_poly_xr: np.ndarray           # Exact closed fin polygon [(x, r), ...] including curved boat-tail root
    fin_rotation_rad: float = 0.0     # Base roll clocking from .ork (rad)
    fin_thick: float = 0.003
    fin_type: str = "trapezoid"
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


def _eval_transition_profile(u: np.ndarray, r0: float, r1: float, shape: str, param: float = 0.0) -> np.ndarray:
    """Evaluate OpenRocket transition / boat-tail radius r(u) for u in [0, 1]."""
    u = np.clip(u, 0.0, 1.0)
    sh = (shape or "conical").lower()
    if sh == "conical":
        return r0 + (r1 - r0) * u
    if sh == "ellipsoid":
        if r1 < r0:
            return r1 + (r0 - r1) * np.sqrt(np.maximum(0.0, 1.0 - u**2))
        return r0 + (r1 - r0) * np.sqrt(np.maximum(0.0, 2.0 * u - u**2))
    if sh == "parabolic":
        k = np.clip(param if param > 0 else 1.0, 0.0, 1.0)
        f = (2.0 * u - k * u**2) / max(1e-6, 2.0 - k)
        return r1 + (r0 - r1) * (1.0 - f) if r1 < r0 else r0 + (r1 - r0) * f
    if sh == "power":
        n = np.clip(param if param > 0 else 0.5, 0.05, 1.0)
        return r1 + (r0 - r1) * ((1.0 - u) ** n) if r1 < r0 else r0 + (r1 - r0) * (u ** n)
    if sh == "ogive":
        if r1 < r0:
            return r1 + (r0 - r1) * np.cos(0.5 * math.pi * u) ** 0.78
        return r0 + (r1 - r0) * np.sin(0.5 * math.pi * u) ** 0.78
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


def _close_fin_along_body(
    outer_pts_xr: np.ndarray, xs_prof: np.ndarray, rs_prof: np.ndarray
) -> np.ndarray:
    """Close outer fin contour back along exact body / boat-tail profile r_body(x)."""
    pts = np.asarray(outer_pts_xr, dtype=float).copy()
    x_start, x_end = float(pts[0, 0]), float(pts[-1, 0])
    L_max = float(xs_prof[-1])

    def r_body(xq: float) -> float:
        return float(np.interp(np.clip(xq, 0.0, L_max), xs_prof, rs_prof))

    pts[0, 1] = r_body(x_start)
    pts[-1, 1] = r_body(x_end)

    x_lo, x_hi = min(x_start, x_end), max(x_start, x_end)
    inner_xs = xs_prof[(xs_prof > x_lo + 1e-5) & (xs_prof < x_hi - 1e-5)]
    root_xs = inner_xs[::-1] if x_end >= x_start else inner_xs
    root_pts = [[float(xr), r_body(float(xr))] for xr in root_xs]
    closed = np.vstack([pts, np.array(root_pts, dtype=float)]) if root_pts else pts

    clean = [closed[0]]
    for p in closed[1:]:
        if math.hypot(p[0] - clean[-1][0], p[1] - clean[-1][1]) > 1e-6:
            clean.append(p)
    if len(clean) > 2 and math.hypot(clean[-1][0] - clean[0][0], clean[-1][1] - clean[0][1]) <= 1e-6:
        clean.pop()
    return np.asarray(clean, dtype=float)


def _ear_clip_triangulate(pts_2d: np.ndarray) -> List[Tuple[int, int, int]]:
    """Robust 2D ear-clipping triangulation for arbitrary (possibly concave) fin polygons."""
    n = len(pts_2d)
    if n < 3:
        return []
    if n == 3:
        return [(0, 1, 2)]

    xs, ys = pts_2d[:, 0], pts_2d[:, 1]
    area2 = float(np.sum(xs * np.roll(ys, -1) - np.roll(xs, -1) * ys))
    idx = list(range(n)) if area2 >= 0.0 else list(range(n - 1, -1, -1))

    def cross2(a, b, c) -> float:
        return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))

    def pt_in_tri(p, a, b, c) -> bool:
        return (cross2(a, b, p) >= -1e-12) and (cross2(b, c, p) >= -1e-12) and (cross2(c, a, p) >= -1e-12)

    tris: List[Tuple[int, int, int]] = []
    guard = 0
    while len(idx) > 3 and guard < n * n:
        guard += 1
        ear_found = False
        m = len(idx)
        for i in range(m):
            i_prev, i_curr, i_next = idx[(i - 1) % m], idx[i], idx[(i + 1) % m]
            a, b, c = pts_2d[i_prev], pts_2d[i_curr], pts_2d[i_next]
            if cross2(a, b, c) <= 1e-12:
                continue
            if any(pt_in_tri(pts_2d[ij], a, b, c) for ij in idx if ij not in (i_prev, i_curr, i_next)):
                continue
            tris.append((i_prev, i_curr, i_next))
            idx.pop(i)
            ear_found = True
            break
        if not ear_found:
            break

    if len(idx) == 3:
        tris.append((idx[0], idx[1], idx[2]))
    elif not tris:
        tris = [(0, i, i + 1) for i in range(1, n - 1)]
    return tris


def _summarize_fin_outer(outer_pts_xr: np.ndarray, R_body: float) -> Tuple[float, float, float, float, float]:
    """Derive summary (c_r, c_t, s_over, x_le_root, sweep_deg) from an arbitrary fin outline."""
    x_le_root = float(outer_pts_xr[0, 0])
    x_te_root = float(outer_pts_xr[-1, 0])
    c_r = max(0.010, abs(x_te_root - x_le_root))

    rs = outer_pts_xr[:, 1]
    xs = outer_pts_xr[:, 0]
    r_max = float(np.max(rs))
    r_root_min = float(min(rs[0], rs[-1]))
    s_over = max(0.005, r_max - R_body)

    tip_mask = rs >= (r_root_min + 0.90 * max(1e-4, r_max - r_root_min))
    if np.any(tip_mask):
        x_le_tip = float(xs[tip_mask].min())
        x_te_tip = float(xs[tip_mask].max())
        c_t = max(0.005, x_te_tip - x_le_tip)
        h_ref = max(1e-4, r_max - float(rs[0]))
        sweep_deg = math.degrees(math.atan2(x_le_tip - x_le_root, h_ref))
    else:
        c_t, sweep_deg = 0.5 * c_r, 30.0
    return c_r, c_t, s_over, x_le_root, sweep_deg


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
        poly = np.asarray(fspec["poly_xr"], dtype=float)
        m_pts = len(poly)
        if m_pts < 3:
            continue

        tris_2d = _ear_clip_triangulate(poly)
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

            for i0, i1, i2 in tris_2d:
                faces.append([b_idx + i0, b_idx + i1, b_idx + i2])
                faces.append([b_idx + m_pts + i0, b_idx + m_pts + i2, b_idx + m_pts + i1])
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
    outer_pts_xr: Optional[np.ndarray] = None,
) -> ExtractedGeometry:
    """Rebuild geometry with an exact arbitrary fin outline or parametric trapezoid values."""
    if outer_pts_xr is not None and len(outer_pts_xr) >= 3:
        outer = np.asarray(outer_pts_xr, dtype=float).copy()
        c_r, c_t, s, x_le_root, sweep_deg = _summarize_fin_outer(outer, base_geom.R)
    else:
        r_le = base_geom.r_at_x(x_le_root)
        r_te = base_geom.r_at_x(x_le_root + c_r)
        dx_sw = s * math.tan(math.radians(sweep_deg))
        outer = np.array([
            [x_le_root, r_le],
            [x_le_root + dx_sw, base_geom.R + s],
            [x_le_root + dx_sw + c_t, base_geom.R + s],
            [x_le_root + c_r, r_te],
        ], dtype=float)

    fin_poly = _close_fin_along_body(outer, base_geom.xs_prof, base_geom.rs_prof)

    if rebuild_mesh:
        fspec = [{
            "n_fins": n_fins,
            "thickness": base_geom.fin_thick,
            "rotation_rad": base_geom.fin_rotation_rad,
            "poly_xr": fin_poly,
        }]
        verts, faces = build_mesh_from_profile(base_geom.xs_prof, base_geom.rs_prof, fspec)
    else:
        verts, faces = base_geom.vertices, base_geom.faces

    xs_p, rs_p = fin_poly[:, 0], fin_poly[:, 1]
    area_1fin = 0.5 * abs(float(np.sum(xs_p * np.roll(rs_p, -1) - np.roll(xs_p, -1) * rs_p)))
    ds_prof = np.hypot(np.diff(base_geom.xs_prof), np.diff(base_geom.rs_prof))
    r_mid_seg = 0.5 * (base_geom.rs_prof[:-1] + base_geom.rs_prof[1:])
    S_wetted = float(np.sum(2.0 * math.pi * r_mid_seg * ds_prof)) + 2.0 * n_fins * area_1fin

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
        fin_outer_pts=outer, fin_poly_xr=fin_poly,
        fin_rotation_rad=base_geom.fin_rotation_rad,
        fin_thick=base_geom.fin_thick, fin_type=base_geom.fin_type,
        ork_mass_override=base_geom.ork_mass_override,
        ork_cg_override=base_geom.ork_cg_override,
    )


def load_geometry_from_ork(filepath: str, cfg: Dict) -> ExtractedGeometry:
    """Parse an OpenRocket (.ork) file preserving the exact fin polygon & boat-tail root."""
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
                        "param": _get_float(comp, "shapeparameter", 0.0),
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

        n_pts = 24 if seg["type"] != "bodytube" else 6
        u = np.linspace(0.0, 1.0, n_pts)
        xs_seg = x0 + u * seg["length"]
        if seg["type"] == "nosecone":
            rs_seg = _eval_nose_profile(u, seg["r1"], seg["shape"], seg["param"])
        elif seg["type"] == "transition":
            rs_seg = _eval_transition_profile(u, seg["r0"], seg["r1"], seg["shape"], seg["param"])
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
            rot_raw = _get_float(f_el, "rotation", 0.0)
            rot_rad = math.radians(rot_raw) if abs(rot_raw) > 6.3 else rot_raw

            if ftag == "trapezoidfinset":
                c_r = _get_float(f_el, "rootchord", 0.08)
                c_t = _get_float(f_el, "tipchord", 0.04)
                h_fin = _get_float(f_el, "height", 0.04)
                if _get_text(f_el, "sweeplength") is not None:
                    dx_sw = _get_float(f_el, "sweeplength", 0.02)
                else:
                    sw_raw = _get_float(f_el, "sweepangle", 30.0)
                    sw_rad = math.radians(sw_raw) if abs(sw_raw) > 1.6 else sw_raw
                    dx_sw = h_fin * math.tan(sw_rad)

                x_le = _resolve_ork_axial_offset(f_el, seg["x0"], seg["x1"], c_r)
                r0 = r_at_x(x_le)
                r_end = r_at_x(x_le + c_r)
                outer_pts = np.array([
                    [x_le, r0],
                    [x_le + dx_sw, r0 + h_fin],
                    [x_le + dx_sw + c_t, r0 + h_fin],
                    [x_le + c_r, r_end],
                ], dtype=float)
                fin_specs.append({"n_fins": n_f, "outer_pts": outer_pts, "x_le": x_le, "thickness": thick, "rot_rad": rot_rad, "ftype": "trapezoid"})

            elif ftag == "freeformfinset":
                pts_el = f_el.find("finpoints")
                raw_pts = [(float(p.attrib.get("x", 0.0)), float(p.attrib.get("y", 0.0))) for p in (pts_el.findall("point") if pts_el is not None else [])]
                if len(raw_pts) < 3:
                    continue
                c_root_exact = max(1e-4, abs(raw_pts[-1][0] - raw_pts[0][0]))
                x_le = _resolve_ork_axial_offset(f_el, seg["x0"], seg["x1"], c_root_exact)
                r0 = r_at_x(x_le)
                x_ref0, y_ref0 = raw_pts[0]

                outer_list = []
                for idx_p, (px, py) in enumerate(raw_pts):
                    xa = x_le + (px - x_ref0)
                    rb_loc = r_at_x(xa)
                    ra = rb_loc if (idx_p == 0 or idx_p == len(raw_pts) - 1) else max(rb_loc + 0.001, r0 + (py - y_ref0))
                    outer_list.append([xa, ra])
                fin_specs.append({"n_fins": n_f, "outer_pts": np.asarray(outer_list, dtype=float), "x_le": x_le, "thickness": thick, "rot_rad": rot_rad, "ftype": "freeform"})

            elif ftag == "ellipticalfinset":
                c_r = _get_float(f_el, "rootchord", 0.08)
                h_fin = _get_float(f_el, "height", 0.04)
                x_le = _resolve_ork_axial_offset(f_el, seg["x0"], seg["x1"], c_r)
                r0 = r_at_x(x_le)
                angs = np.linspace(0.0, math.pi, 13)
                outer_pts = np.array([
                    [x_le + 0.5 * c_r * (1.0 - math.cos(a)), max(r_at_x(x_le + 0.5 * c_r * (1.0 - math.cos(a))), r0 + h_fin * math.sin(a))]
                    for a in angs
                ], dtype=float)
                fin_specs.append({"n_fins": n_f, "outer_pts": outer_pts, "x_le": x_le, "thickness": thick, "rot_rad": rot_rad, "ftype": "elliptical"})

    has_fin_override = any(
        cfg[k] is not None for k in ("override_c_r", "override_c_t", "override_s", "override_x_le_root", "override_sweep_deg")
    )

    if fin_specs:
        pf = max(fin_specs, key=lambda f: f["x_le"])
        n_fins, outer_exact, fin_thick, fin_rot, fin_type = pf["n_fins"], pf["outer_pts"], pf["thickness"], pf["rot_rad"], pf["ftype"]
        c_r, c_t, s_ext, x_le_root, sweep_deg = _summarize_fin_outer(outer_exact, R_body)
    else:
        n_fins, c_r, c_t, s_ext, x_le_root, sweep_deg = 6, 0.125, 0.099, 0.040, max(0.0, L_tot - 0.125), 33.2
        outer_exact, fin_thick, fin_rot, fin_type = None, 0.003, 0.0, "trapezoid"

    L_tot = cfg["override_L"] if cfg["override_L"] is not None else L_tot
    D_body = cfg["override_D"] if cfg["override_D"] is not None else D_body
    R_body = D_body / 2.0
    S_ref = math.pi * R_body**2
    n_fins = cfg["override_n_fins"] if cfg["override_n_fins"] is not None else n_fins
    if has_fin_override:
        c_r = cfg["override_c_r"] if cfg["override_c_r"] is not None else c_r
        c_t = cfg["override_c_t"] if cfg["override_c_t"] is not None else c_t
        s_ext = cfg["override_s"] if cfg["override_s"] is not None else s_ext
        x_le_root = cfg["override_x_le_root"] if cfg["override_x_le_root"] is not None else x_le_root
        sweep_deg = cfg["override_sweep_deg"] if cfg["override_sweep_deg"] is not None else sweep_deg
        outer_exact = None

    base = ExtractedGeometry(
        L=L_tot, D=D_body, R=R_body, S_ref=S_ref, L_nose=L_nose, X_nose_cp=X_nose_cp,
        L_boattail=L_boattail, x_bt_start=x_bt_start, d_aft=d_aft, X_bt_cp=X_bt_cp,
        S_planform_body=trapz_compat(2.0 * rs_prof, xs_prof), S_wetted=0.0,
        n_fins=n_fins, c_r=c_r, c_t=c_t, s=s_ext, x_le_root=x_le_root, sweep_deg=sweep_deg,
        vertices=np.zeros((1, 3)), faces=np.zeros((1, 3), dtype=int),
        volume_est=trapz_compat(math.pi * rs_prof**2, xs_prof), I_unit_mass=np.zeros(3),
        xs_prof=xs_prof, rs_prof=rs_prof,
        fin_outer_pts=np.zeros((4, 2)), fin_poly_xr=np.zeros((4, 2)),
        fin_rotation_rad=fin_rot, fin_thick=fin_thick, fin_type=fin_type,
        ork_mass_override=ork_mass_ov, ork_cg_override=ork_cg_ov,
    )
    return rebuild_geometry_with_fins(
        base, n_fins, c_r, c_t, s_ext, x_le_root, sweep_deg,
        rebuild_mesh=True, outer_pts_xr=outer_exact,
    )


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

    X_nose_cp = _slender_body_cp(xs_prof[xs_prof <= L_nose], rs_prof[xs_prof <= L_nose])
    X_bt_cp = _slender_body_cp(xs_prof[xs_prof >= x_bt_start], rs_prof[xs_prof >= x_bt_start])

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
        fin_outer_pts=np.zeros((4, 2)), fin_poly_xr=np.zeros((4, 2)),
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
        fin_outer_pts=np.zeros((4, 2)), fin_poly_xr=np.zeros((4, 2)),
    )
    return rebuild_geometry_with_fins(base, n_fins, c_r, c_t, s_ext, x_le_root, sweep_deg, rebuild_mesh=True)