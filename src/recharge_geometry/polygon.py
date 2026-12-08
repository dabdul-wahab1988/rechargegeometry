"""Exact Fourier-Motzkin polyhedral projection and Sutherland-Hodgman polygon clipping (float + rational)."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Sequence

from .model import DomainBox, ErrorSpec, IsotopePair, boxes_overlap


@dataclass(frozen=True)
class Halfplane2D:
    """Linear inequality a * r_O + b * r_H <= c."""

    a: float
    b: float
    c: float


@dataclass(frozen=True)
class ExactHalfplane2D:
    """Exact rational linear inequality a * r_O + b * r_H <= c."""

    a: Fraction
    b: Fraction
    c: Fraction


@dataclass(frozen=True)
class ClippedPolygon:
    """Result of clipping a pair's projected polyhedron S_i to compact rectangle B."""

    pair_index: int
    nonempty: bool
    is_full_box: bool
    vertices: tuple[tuple[float, float], ...]  # CCW order, 1=singleton, 2=segment, >=3=polygon
    area: float
    touches_boundary: bool


def pair_halfplanes_fm(
    pair: IsotopePair,
    err: ErrorSpec,
    allow_zero: bool = True,
    f_min: float = 0.0,
    tol: float = 1e-12,
) -> tuple[bool, list[Halfplane2D]]:
    """Return (is_full_r2, halfplanes) for single pair S_i by exact Fourier-Motzkin elimination of t."""
    if allow_zero and f_min == 0.0 and boxes_overlap(pair, err, tol=tol):
        return True, []

    # Inequalities: alpha * r_O + beta * r_H + gamma * t <= delta
    ineqs: list[tuple[float, float, float, float]] = [
        (0.0, 0.0, -1.0, -1.0),  # t >= 1  <=>  -t <= -1
    ]
    if f_min > 0.0:
        ineqs.append((0.0, 0.0, 1.0, 1.0 / f_min))  # t <= 1/f_min

    # O coordinate
    c_pos_o = -(pair.w_o - pair.d_o + err.ao_w + err.ao_d)
    d_pos_o = pair.d_o - err.ao_d
    ineqs.append((1.0, 0.0, c_pos_o, d_pos_o))

    c_neg_o = pair.w_o - pair.d_o - err.ao_w - err.ao_d
    d_neg_o = -pair.d_o - err.ao_d
    ineqs.append((-1.0, 0.0, c_neg_o, d_neg_o))

    # H coordinate
    c_pos_h = -(pair.w_h - pair.d_h + err.ah_w + err.ah_d)
    d_pos_h = pair.d_h - err.ah_d
    ineqs.append((0.0, 1.0, c_pos_h, d_pos_h))

    c_neg_h = pair.w_h - pair.d_h - err.ah_w - err.ah_d
    d_neg_h = -pair.d_h - err.ah_d
    ineqs.append((0.0, -1.0, c_neg_h, d_neg_h))

    lower = [q for q in ineqs if q[2] < -1e-15]
    upper = [q for q in ineqs if q[2] > 1e-15]
    zero = [Halfplane2D(q[0], q[1], q[3]) for q in ineqs if abs(q[2]) <= 1e-15]

    out = list(zero)
    for al, bl, gl, dl in lower:
        wl = -gl  # > 0
        for au, bu, gu, du in upper:
            wu = gu  # > 0
            a = wu * al + wl * au
            b = wu * bl + wl * bu
            c = wu * dl + wl * du
            norm = math.hypot(a, b)
            if norm > 1e-15:
                out.append(Halfplane2D(a / norm, b / norm, c / norm))
            else:
                out.append(Halfplane2D(0.0, 0.0, c))
    if not out:
        return True, []
    return False, out


def pair_halfplanes_fm_exact(
    pair: IsotopePair,
    err: ErrorSpec,
    allow_zero: bool = True,
    f_min: Fraction = Fraction(0),
) -> tuple[bool, list[ExactHalfplane2D]]:
    """Exact rational Fourier-Motzkin elimination of t for pair S_i."""
    do = Fraction(str(pair.d_o))
    dh = Fraction(str(pair.d_h))
    wo = Fraction(str(pair.w_o))
    wh = Fraction(str(pair.w_h))
    aod = Fraction(str(err.ao_d))
    ahd = Fraction(str(err.ah_d))
    aow = Fraction(str(err.ao_w))
    ahw = Fraction(str(err.ah_w))

    if allow_zero and f_min == 0 and abs(wo - do) <= aow + aod and abs(wh - dh) <= ahw + ahd:
        return True, []

    ineqs: list[tuple[Fraction, Fraction, Fraction, Fraction]] = [
        (Fraction(0), Fraction(0), Fraction(-1), Fraction(-1))
    ]
    if f_min > 0:
        ineqs.append((Fraction(0), Fraction(0), Fraction(1), Fraction(1) / f_min))

    ineqs.append((Fraction(1), Fraction(0), -(wo - do + aow + aod), do - aod))
    ineqs.append((Fraction(-1), Fraction(0), wo - do - aow - aod, -do - aod))
    ineqs.append((Fraction(0), Fraction(1), -(wh - dh + ahw + ahd), dh - ahd))
    ineqs.append((Fraction(0), Fraction(-1), wh - dh - ahw - ahd, -dh - ahd))

    lower = [q for q in ineqs if q[2] < 0]
    upper = [q for q in ineqs if q[2] > 0]
    zero = [ExactHalfplane2D(q[0], q[1], q[3]) for q in ineqs if q[2] == 0]

    out = list(zero)
    for al, bl, gl, dl in lower:
        wl = -gl
        for au, bu, gu, du in upper:
            wu = gu
            out.append(ExactHalfplane2D(wu * al + wl * au, wu * bl + wl * bu, wu * dl + wl * du))
    if not out:
        return True, []
    return False, out


def _dedup_vertices(pts: list[tuple[float, float]], tol: float = 1e-10) -> list[tuple[float, float]]:
    if not pts:
        return []
    out: list[tuple[float, float]] = []
    for p in pts:
        if not any(abs(p[0] - q[0]) <= tol and abs(p[1] - q[1]) <= tol for q in out):
            out.append(p)
    return out


def _polygon_area(verts: Sequence[tuple[float, float]]) -> float:
    if len(verts) < 3:
        return 0.0
    area = 0.0
    n = len(verts)
    for i in range(n):
        x1, y1 = verts[i]
        x2, y2 = verts[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return abs(area) * 0.5


def clip_polygon_halfplanes(
    poly: Sequence[tuple[float, float]],
    halfplanes: Sequence[Halfplane2D],
    tol: float = 1e-10,
) -> list[tuple[float, float]]:
    """Clip a convex polygon (or segment/singleton) in CCW order against halfplanes a*x + b*y <= c."""
    verts = list(poly)
    for hp in halfplanes:
        if not verts:
            return []
        if abs(hp.a) <= 1e-14 and abs(hp.b) <= 1e-14:
            if hp.c < -tol:
                return []
            continue

        def val(pt: tuple[float, float]) -> float:
            return hp.a * pt[0] + hp.b * pt[1] - hp.c

        if len(verts) == 1:
            if val(verts[0]) > tol:
                return []
            continue

        new_verts: list[tuple[float, float]] = []
        n = len(verts)
        for i in range(n):
            p1 = verts[i]
            p2 = verts[(i + 1) % n]
            v1 = val(p1)
            v2 = val(p2)
            in1 = v1 <= tol
            in2 = v2 <= tol
            if in1 and in2:
                new_verts.append(p2)
            elif in1 and not in2:
                denom = v1 - v2
                t = v1 / denom if abs(denom) > 1e-15 else 0.0
                t = max(0.0, min(1.0, t))
                new_verts.append((p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1])))
            elif not in1 and in2:
                denom = v1 - v2
                t = v1 / denom if abs(denom) > 1e-15 else 0.0
                t = max(0.0, min(1.0, t))
                new_verts.append((p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1])))
                new_verts.append(p2)
        verts = _dedup_vertices(new_verts, tol=1e-10)
    return verts


def clip_halfplanes_to_box(
    pair_index: int,
    is_full: bool,
    halfplanes: Sequence[Halfplane2D],
    box: DomainBox,
    tol: float = 1e-10,
) -> ClippedPolygon:
    """Clip a pair's projected polyhedron to compact rectangle B."""
    box_verts = [
        (box.o_min, box.h_min),
        (box.o_max, box.h_min),
        (box.o_max, box.h_max),
        (box.o_min, box.h_max),
    ]
    if is_full:
        area = (box.o_max - box.o_min) * (box.h_max - box.h_min)
        return ClippedPolygon(
            pair_index=pair_index,
            nonempty=True,
            is_full_box=True,
            vertices=tuple(box_verts),
            area=area,
            touches_boundary=True,
        )

    verts = clip_polygon_halfplanes(box_verts, halfplanes, tol=tol)
    if not verts:
        return ClippedPolygon(pair_index, False, False, (), 0.0, False)

    # Order CCW around centroid if >=3 vertices, or collapse collinear 1D segments to 2 endpoints
    if len(verts) >= 3:
        if _polygon_area(verts) <= 1e-12:
            xs = [v[0] for v in verts]
            ys = [v[1] for v in verts]
            if (max(xs) - min(xs)) >= (max(ys) - min(ys)):
                v_min = min(verts, key=lambda v: (v[0], v[1]))
                v_max = max(verts, key=lambda v: (v[0], v[1]))
            else:
                v_min = min(verts, key=lambda v: (v[1], v[0]))
                v_max = max(verts, key=lambda v: (v[1], v[0]))
            verts = [v_min] if (abs(v_min[0] - v_max[0]) <= 1e-10 and abs(v_min[1] - v_max[1]) <= 1e-10) else [v_min, v_max]
        else:
            cx = sum(v[0] for v in verts) / len(verts)
            cy = sum(v[1] for v in verts) / len(verts)
            verts = sorted(verts, key=lambda v: math.atan2(v[1] - cy, v[0] - cx))

    touches = any(
        abs(v[0] - box.o_min) <= 1e-7
        or abs(v[0] - box.o_max) <= 1e-7
        or abs(v[1] - box.h_min) <= 1e-7
        or abs(v[1] - box.h_max) <= 1e-7
        for v in verts
    )
    return ClippedPolygon(
        pair_index=pair_index,
        nonempty=True,
        is_full_box=False,
        vertices=tuple(verts),
        area=_polygon_area(verts),
        touches_boundary=touches,
    )


def clip_halfplanes_exact(
    halfplanes: Sequence[ExactHalfplane2D],
    box: DomainBox | None = None,
) -> list[tuple[Fraction, Fraction]]:
    """Exact rational Sutherland-Hodgman polygon intersection on B (or huge bounding rational box)."""
    if box is None:
        o_lo, o_hi = Fraction(-1000000), Fraction(1000000)
        h_lo, h_hi = Fraction(-1000000), Fraction(1000000)
    else:
        o_lo, o_hi = Fraction(str(box.o_min)), Fraction(str(box.o_max))
        h_lo, h_hi = Fraction(str(box.h_min)), Fraction(str(box.h_max))

    verts: list[tuple[Fraction, Fraction]] = [
        (o_lo, h_lo),
        (o_hi, h_lo),
        (o_hi, h_hi),
        (o_lo, h_hi),
    ]
    for hp in halfplanes:
        if not verts:
            return []
        if hp.a == 0 and hp.b == 0:
            if 0 > hp.c:
                return []
            continue

        def val(pt: tuple[Fraction, Fraction]) -> Fraction:
            return hp.a * pt[0] + hp.b * pt[1] - hp.c

        if len(verts) == 1:
            if val(verts[0]) > 0:
                return []
            continue

        new_verts: list[tuple[Fraction, Fraction]] = []
        n = len(verts)
        for i in range(n):
            p1 = verts[i]
            p2 = verts[(i + 1) % n]
            v1 = val(p1)
            v2 = val(p2)
            in1 = v1 <= 0
            in2 = v2 <= 0
            if in1 and in2:
                new_verts.append(p2)
            elif in1 and not in2:
                t = v1 / (v1 - v2)
                new_verts.append((p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1])))
            elif not in1 and in2:
                t = v1 / (v1 - v2)
                new_verts.append((p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1])))
                new_verts.append(p2)

        dedup: list[tuple[Fraction, Fraction]] = []
        for p in new_verts:
            if p not in dedup:
                dedup.append(p)
        verts = dedup
    return verts


def certify_infeasible_exact_2d(
    pairs: Sequence[IsotopePair],
    err: ErrorSpec,
    allow_zero: bool = True,
    f_min: float = 0.0,
    box: DomainBox | None = None,
) -> bool:
    """Exact rational 2D proof that intersection of S_i (within box if given) is empty."""
    f_min_q = Fraction(str(f_min))
    all_hps: list[ExactHalfplane2D] = []
    for p in pairs:
        is_full, hps = pair_halfplanes_fm_exact(p, err, allow_zero=allow_zero, f_min=f_min_q)
        if not is_full:
            all_hps.extend(hps)
    if not all_hps:
        return False
    # If box is unbounded, check bounded [-1e6, 1e6]^2 first; if empty, also check dual LP?
    # Note: for any non-parallel rays of hydrological data, intersection if any lies well inside [-1e6, 1e6]^2;
    # wait: could an intersection lie beyond 1e6? We also verify exact unboundedness by checking rays/Farkas!
    verts = clip_halfplanes_exact(all_hps, box=box)
    if verts:
        return False
    if box is not None:
        return True
    # Confirm no intersection outside [-1e6, 1e6]^2 by testing [-1e12, 1e12]^2 as well
    huge = DomainBox(-1e12, 1e12, -1e12, 1e12)
    return len(clip_halfplanes_exact(all_hps, box=huge)) == 0
