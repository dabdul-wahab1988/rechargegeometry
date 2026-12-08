"""Physical isotope data structures, coordinate scaling, mole-balance bound, and direct f-oracle."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Sequence

import numpy as np

SCALE_O = 1.0
SCALE_H = 8.0
R18_VSMOW = 2005.20e-6
R17_VSMOW = 379.9e-6
R2_VSMOW = 155.76e-6


@dataclass(frozen=True)
class IsotopePair:
    """Single borehole dry/wet paired observation."""

    pair_key: str
    community_id: str
    d_o: float
    d_h: float
    w_o: float
    w_h: float
    cl_d: float = 0.0
    cl_w: float = 0.0
    cbe_d: float = 0.0
    cbe_w: float = 0.0
    cbe_both_le5: int = 1
    geology: str = "UNKNOWN"


@dataclass(frozen=True)
class ErrorSpec:
    """Componentwise observation box halfwidths (permil VSMOW)."""

    ao_d: float
    ah_d: float
    ao_w: float
    ah_w: float

    def scaled(self, eta: float) -> "ErrorSpec":
        """Return error box multiplied by dimensionless factor eta >= 0."""
        if eta < 0:
            raise ValueError("eta must be non-negative")
        return ErrorSpec(
            ao_d=self.ao_d * eta,
            ah_d=self.ah_d * eta,
            ao_w=self.ao_w * eta,
            ah_w=self.ah_w * eta,
        )

    @classmethod
    def from_reference(
        cls,
        ref_o: float = 0.2,
        ref_h: float = 1.0,
        eta: float = 1.0,
        anisotropy_ratio: float | None = None,
        wet_dry_scale: float = 1.0,
    ) -> "ErrorSpec":
        """Construct box halfwidths from reference error, anisotropy e_H/e_O, and wet/dry scale."""
        ah_d = ref_o * anisotropy_ratio if anisotropy_ratio is not None else ref_h
        ao_d = ref_o
        return cls(
            ao_d=ao_d * eta,
            ah_d=ah_d * eta,
            ao_w=ao_d * eta * wet_dry_scale,
            ah_w=ah_d * eta * wet_dry_scale,
        )


@dataclass(frozen=True)
class DomainBox:
    """Compact axis-aligned search rectangle in (d18O, d2H) permil VSMOW."""

    o_min: float
    o_max: float
    h_min: float
    h_max: float

    @property
    def center(self) -> tuple[float, float]:
        return 0.5 * (self.o_min + self.o_max), 0.5 * (self.h_min + self.h_max)

    def contains(self, r_o: float, r_h: float, tol: float = 1e-12) -> bool:
        return (
            self.o_min - tol <= r_o <= self.o_max + tol
            and self.h_min - tol <= r_h <= self.h_max + tol
        )

    def expanded(self, factor: float = 2.0) -> "DomainBox":
        co, ch = self.center
        ho = 0.5 * (self.o_max - self.o_min) * factor
        hh = 0.5 * (self.h_max - self.h_min) * factor
        return DomainBox(co - ho, co + ho, ch - hh, ch + hh)


@dataclass(frozen=True)
class WitnessRecord:
    """Constructive pair-level witness satisfying w* = (1 - f)d* + f r within D_i, W_i."""

    pair_key: str
    f: float
    d_star_o: float
    d_star_h: float
    w_star_o: float
    w_star_h: float
    residual_scaled: float


@dataclass(frozen=True)
class OracleResult:
    """Outcome of direct fixed-r feasibility oracle in mixing fraction f."""

    feasible: bool
    f_lo: float
    f_hi: float
    witness: WitnessRecord | None


def load_processed_pairs(csv_path: Path) -> list[IsotopePair]:
    """Load anonymized paired borehole dataset from UTF-8 CSV."""
    pairs: list[IsotopePair] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            pairs.append(
                IsotopePair(
                    pair_key=row["pair_key"],
                    community_id=row["community_id"],
                    d_o=float(row["d18O_dry"]),
                    d_h=float(row["d2H_dry"]),
                    w_o=float(row["d18O_wet"]),
                    w_h=float(row["d2H_wet"]),
                    cl_d=float(row["cl_dry"]),
                    cl_w=float(row["cl_wet"]),
                    cbe_d=float(row["cbe_dry"]),
                    cbe_w=float(row["cbe_wet"]),
                    cbe_both_le5=int(row["cbe_both_le5"]),
                    geology=row["geology_stratigraphic_unit"],
                )
            )
    return pairs


def scaled_dist(r1: tuple[float, float], r2: tuple[float, float]) -> float:
    """Euclidean distance in conditioning-scaled coordinates (O/1, H/8)."""
    return float(np.hypot((r1[0] - r2[0]) / SCALE_O, (r1[1] - r2[1]) / SCALE_H))


def apply_shared_shift(pairs: Sequence[IsotopePair], shift_o: float, shift_h: float) -> list[IsotopePair]:
    """Apply a deterministic shared wet-minus-dry seasonal calibration shift to wet measurements."""
    if shift_o == 0.0 and shift_h == 0.0:
        return list(pairs)
    return [
        IsotopePair(
            pair_key=p.pair_key,
            community_id=p.community_id,
            d_o=p.d_o,
            d_h=p.d_h,
            w_o=p.w_o + shift_o,
            w_h=p.w_h + shift_h,
            cl_d=p.cl_d,
            cl_w=p.cl_w,
            cbe_d=p.cbe_d,
            cbe_w=p.cbe_w,
            cbe_both_le5=p.cbe_both_le5,
            geology=p.geology,
        )
        for p in pairs
    ]


def check_mole_balance_approximation(
    d_o: np.ndarray, d_h: np.ndarray, r_o: np.ndarray, r_h: np.ndarray, f: np.ndarray
) -> tuple[float, float]:
    """Return max |delta_exact - delta_linear| (permil) for 18O and 2H under conservative water mixing."""
    r18_d = R18_VSMOW * (1.0 + d_o / 1000.0)
    r18_r = R18_VSMOW * (1.0 + r_o / 1000.0)
    r17_d = R17_VSMOW * (1.0 + 0.528 * d_o / 1000.0)
    r17_r = R17_VSMOW * (1.0 + 0.528 * r_o / 1000.0)
    denom_d = 1.0 + r18_d + r17_d
    denom_r = 1.0 + r18_r + r17_r
    x18_m = (1.0 - f) * (r18_d / denom_d) + f * (r18_r / denom_r)
    x17_m = (1.0 - f) * (r17_d / denom_d) + f * (r17_r / denom_r)
    r18_m = x18_m / (1.0 - x18_m - x17_m)
    do_exact = (r18_m / R18_VSMOW - 1.0) * 1000.0
    do_lin = (1.0 - f) * d_o + f * r_o

    r2_d = R2_VSMOW * (1.0 + d_h / 1000.0)
    r2_r = R2_VSMOW * (1.0 + r_h / 1000.0)
    x2_m = (1.0 - f) * (r2_d / (1.0 + r2_d)) + f * (r2_r / (1.0 + r2_r))
    r2_m = x2_m / (1.0 - x2_m)
    dh_exact = (r2_m / R2_VSMOW - 1.0) * 1000.0
    dh_lin = (1.0 - f) * d_h + f * r_h
    return float(np.max(np.abs(do_exact - do_lin))), float(np.max(np.abs(dh_exact - dh_lin)))


def boxes_overlap(pair: IsotopePair, err: ErrorSpec, tol: float = 1e-12) -> bool:
    """Return True iff dry and wet observation boxes D_i and W_i have nonempty intersection."""
    return (
        abs(pair.w_o - pair.d_o) <= err.ao_w + err.ao_d + tol
        and abs(pair.w_h - pair.d_h) <= err.ah_w + err.ah_d + tol
    )


def _linear_bound_f(c: float, rhs: float, is_ge: bool, f_lo: float, f_hi: float, tol: float) -> tuple[bool, float, float]:
    """Intersect c * f >= rhs (if is_ge) or c * f <= rhs (if not is_ge) with [f_lo, f_hi]."""
    if abs(c) <= 1e-15:
        ok = (-tol <= rhs) if not is_ge else (rhs <= tol)
        return ok, f_lo, f_hi
    bound = rhs / c
    # Determine whether inequality implies f >= bound or f <= bound
    need_ge = is_ge if c > 0 else not is_ge
    if need_ge:
        f_lo = max(f_lo, bound)
    else:
        f_hi = min(f_hi, bound)
    return f_lo <= f_hi + tol, f_lo, f_hi


def check_fixed_r_oracle(
    pair: IsotopePair,
    err: ErrorSpec,
    r_o: float,
    r_h: float,
    allow_zero: bool = True,
    f_min: float = 0.0,
    tol: float = 1e-10,
) -> OracleResult:
    """Independent direct feasibility oracle in mixing fraction f without t = 1/f reparameterization."""
    if allow_zero and f_min == 0.0 and boxes_overlap(pair, err, tol=tol):
        d_star_o = 0.5 * (max(pair.d_o - err.ao_d, pair.w_o - err.ao_w) + min(pair.d_o + err.ao_d, pair.w_o + err.ao_w))
        d_star_h = 0.5 * (max(pair.d_h - err.ah_d, pair.w_h - err.ah_w) + min(pair.d_h + err.ah_d, pair.w_h + err.ah_w))
        res = max(
            max(0.0, abs(d_star_o - pair.d_o) - err.ao_d) / SCALE_O,
            max(0.0, abs(d_star_h - pair.d_h) - err.ah_d) / SCALE_H,
            max(0.0, abs(d_star_o - pair.w_o) - err.ao_w) / SCALE_O,
            max(0.0, abs(d_star_h - pair.w_h) - err.ah_w) / SCALE_H,
        )
        return OracleResult(
            True,
            0.0,
            1.0 if r_o == d_star_o and r_h == d_star_h else 0.0,
            WitnessRecord(pair.pair_key, 0.0, d_star_o, d_star_h, d_star_o, d_star_h, res),
        )

    f_lo = max(0.0, f_min)
    f_hi = 1.0
    for d_c, ad_c, w_c, aw_c, r_c in (
        (pair.d_o, err.ao_d, pair.w_o, err.ao_w, r_o),
        (pair.d_h, err.ah_d, pair.w_h, err.ah_w, r_h),
    ):
        d_lo, d_hi = d_c - ad_c, d_c + ad_c
        w_lo, w_hi = w_c - aw_c, w_c + aw_c
        # W_lo <= (1-f)*D_hi + f*r  <=>  (r - D_hi)*f >= W_lo - D_hi
        ok, f_lo, f_hi = _linear_bound_f(r_c - d_hi, w_lo - d_hi, True, f_lo, f_hi, tol)
        if not ok:
            return OracleResult(False, f_lo, f_hi, None)
        # W_hi >= (1-f)*D_lo + f*r  <=>  (r - D_lo)*f <= W_hi - D_lo
        ok, f_lo, f_hi = _linear_bound_f(r_c - d_lo, w_hi - d_lo, False, f_lo, f_hi, tol)
        if not ok:
            return OracleResult(False, f_lo, f_hi, None)

    if f_lo > f_hi + tol:
        return OracleResult(False, f_lo, f_hi, None)

    f_hi_clamped = min(1.0, f_hi)
    f_lo_clamped = max(0.0, f_min, min(f_lo, f_hi_clamped))
    if not allow_zero and f_min == 0.0 and f_hi_clamped <= tol * 0.1:
        return OracleResult(False, f_lo_clamped, f_hi_clamped, None)

    f_pick = 0.5 * (f_lo_clamped + f_hi_clamped)
    if not allow_zero and f_pick <= 0.0:
        f_pick = f_hi_clamped
    if f_pick <= 0.0 and not allow_zero:
        return OracleResult(False, f_lo_clamped, f_hi_clamped, None)

    # Reconstruct d* and w* per coordinate from interval intersection I1 & I2
    coords: list[tuple[float, float, float]] = []
    for d_c, ad_c, w_c, aw_c, r_c, sc in (
        (pair.d_o, err.ao_d, pair.w_o, err.ao_w, r_o, SCALE_O),
        (pair.d_h, err.ah_d, pair.w_h, err.ah_w, r_h, SCALE_H),
    ):
        d_lo, d_hi = d_c - ad_c, d_c + ad_c
        w_lo, w_hi = w_c - aw_c, w_c + aw_c
        if abs(1.0 - f_pick) <= 1e-15:
            d_star = d_c
            w_star = r_c
        else:
            i2_lo = (w_lo - f_pick * r_c) / (1.0 - f_pick)
            i2_hi = (w_hi - f_pick * r_c) / (1.0 - f_pick)
            lo = max(d_lo, i2_lo)
            hi = min(d_hi, i2_hi)
            if lo > hi:
                mid = 0.5 * (lo + hi)
                d_star = min(d_hi, max(d_lo, mid))
            else:
                d_star = 0.5 * (lo + hi)
            w_star = (1.0 - f_pick) * d_star + f_pick * r_c
        viol_d = max(0.0, abs(d_star - d_c) - ad_c) / sc
        viol_w = max(0.0, abs(w_star - w_c) - aw_c) / sc
        coords.append((d_star, w_star, max(viol_d, viol_w)))

    max_res = max(coords[0][2], coords[1][2])
    return OracleResult(
        True,
        f_lo_clamped,
        f_hi_clamped,
        WitnessRecord(
            pair_key=pair.pair_key,
            f=f_pick,
            d_star_o=coords[0][0],
            d_star_h=coords[1][0],
            w_star_o=coords[0][1],
            w_star_h=coords[1][1],
            residual_scaled=max_res,
        ),
    )


def check_fixed_r_oracle_exact(
    pair: IsotopePair,
    err: ErrorSpec,
    r_o: Fraction,
    r_h: Fraction,
    allow_zero: bool = True,
    f_min: Fraction = Fraction(0),
) -> bool:
    """Exact rational direct f-oracle using fractions.Fraction for boundary/tie resolution."""
    do = Fraction(str(pair.d_o))
    dh = Fraction(str(pair.d_h))
    wo = Fraction(str(pair.w_o))
    wh = Fraction(str(pair.w_h))
    aod = Fraction(str(err.ao_d))
    ahd = Fraction(str(err.ah_d))
    aow = Fraction(str(err.ao_w))
    ahw = Fraction(str(err.ah_w))

    if allow_zero and f_min == 0:
        if abs(wo - do) <= aow + aod and abs(wh - dh) <= ahw + ahd:
            return True

    f_lo = max(Fraction(0), f_min)
    f_hi = Fraction(1)
    for d_c, ad_c, w_c, aw_c, r_c in ((do, aod, wo, aow, r_o), (dh, ahd, wh, ahw, r_h)):
        d_lo, d_hi = d_c - ad_c, d_c + ad_c
        w_lo, w_hi = w_c - aw_c, w_c + aw_c
        for c, rhs, is_ge in ((r_c - d_hi, w_lo - d_hi, True), (r_c - d_lo, w_hi - d_lo, False)):
            if c == 0:
                if (not is_ge and 0 > rhs) or (is_ge and 0 < rhs):
                    return False
            else:
                b = rhs / c
                need_ge = is_ge if c > 0 else not is_ge
                if need_ge:
                    if b > f_lo:
                        f_lo = b
                else:
                    if b < f_hi:
                        f_hi = b
                if f_lo > f_hi:
                    return False

    if not allow_zero and f_min == 0 and f_hi <= 0:
        return False
    return f_lo <= f_hi
