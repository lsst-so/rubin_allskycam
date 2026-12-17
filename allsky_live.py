#!/usr/bin/env python3
"""Live reduction: frames reduced one at a time as the camera writes them, and scored at once.

allsky_reduce.run_night reduces a whole night in parallel, and the cloud indices are computed only after the
completeness models are rebuilt from every night (finalize_rerun.sh, finalize_deep.sh). A service that follows the
camera can wait for neither. LiveNight carries one running astrometric solution from frame to frame, as each
run_night worker does, and scores every frame against the models already under ALLSKY_OUT:
  * the standard index of cloud_metric.py (BSC V < 5.5) and its NSIDE-8 cell map,
  * the deep match of deep_match.py, then the deep index and grey extinction of cloud_metric_deep.py and its NSIDE-8
    and NSIDE-16 cell maps,
  * the re-gated astrometry flag of regate_frames.py,
  * and a grey extinction per NSIDE-8 cell, which the batch pipeline lacks: ext_deep's inversion applied to the
    stars of each cell.
A frame scored live has the batch value for that frame until the models are next rebuilt (README issue 4). The night
in progress is assigned to its unit's latest stint (allsky_units.stint_of): the unit history has no entry for it yet.

Inputs under ALLSKY_OUT, as for the batch pipeline: catalogs/bsc5_v50.parquet, catalogs/hip_deep_v75.parquet (built
from catalogs/hipparcos_v85.parquet when missing), calib/astrometry_bootstrap_clear.json, calib/astrometry/*.json,
calib/clear_sky_completeness_v2.parquet, calib/clear_sky_completeness_deep.parquet, and index/unit_nights.parquet if
present. Written: calib/astrometry/<day_obs>.json by LiveNight.write_night_solution (the next night's seed),
catalogs/hip_deep_v75.parquet when missing, and the empty output directories that cloud_metric.py and
cloud_metric_deep.py create when imported.

Usage, to compare with the batch products of a night:
  allsky_live.py 20261215 /path/asc2612150500.cr2 ... [--out live.parquet]
"""

import argparse
import importlib
import io
import json
import os
import re
import time
from dataclasses import dataclass, field
from fractions import Fraction

import healpy as hp
import numpy as np
import pandas as pd

from allsky_paths import ALLSKY_OUT
from allsky_raw import black_level, read_tags
from allsky_reduce import (
    MIN_EXPTIME,
    MOON_EXCL_DEG,
    SUN_ALT_MAX,
    Reducer,
    _night_units,
    _tilt,
    angsep,
    apply_lens_cal,
    axis_tilt_deg,
    load_solutions,
    night_ephemeris,
    project,
    unit_key,
)
from allsky_units import optics, stint_keys, stint_of
from deep_match import (
    ALT_MIN,
    CHANCE_DX,
    DEEP_CAT,
    DEEP_R,
    build_deep_catalog,
    hadec_to_altaz,
    lst_deg,
    night_hadec,
)

OUT = ALLSKY_OUT
NS8, NS16 = 8, 16
# fewest expected deep stars for a cell's extinction (the cell cloud maps use 3; one star then moves it by ~0.3 mag)
EXT_CELL_MIN_EXP = 5.0
RAW_NAME = re.compile(r"asc(\d{6})(\d{4})\.(cr2|cr3)$", re.I)

_MODELS = {}


def load_models():
    """(cloud_metric, cloud_metric_deep), reloaded on every call after the first, so that models rebuilt under
    ALLSKY_OUT since the last call are read. Both read their completeness table and the stints when imported.
    """
    for name in ("cloud_metric", "cloud_metric_deep"):
        _MODELS[name] = (
            importlib.reload(_MODELS[name])
            if name in _MODELS
            else importlib.import_module(name)
        )
    return _MODELS["cloud_metric"], _MODELS["cloud_metric_deep"]


def frame_unit(head):
    """Camera unit ('8323/0552/8') from a raw frame, or its first 256 kB."""
    t = read_tags(head)
    return unit_key(
        t.get("EXIF BodySerialNumber"),
        t.get("EXIF LensSerialNumber"),
        t.get("EXIF FocalLength"),
    )


def green_plane(raw_bytes):
    """Black-subtracted green plane, as allsky_reduce.Reducer.reduce reads it."""
    import rawpy

    with rawpy.imread(io.BytesIO(raw_bytes)) as r:
        g = r.raw_image_visible[0::2, 1::2].astype(np.float32)
    return g - black_level(read_tags(raw_bytes))


def regate(cat, m):
    """regate_frames.py's columns for one frame, from its detections and BSC matches."""
    from scipy.spatial import cKDTree

    out = dict(
        ast_n_all=0,
        n_bright_vis=0,
        ast_ok=False,
        fd5_far=np.nan,
        fd4_far=np.nan,
        fd5_near=np.nan,
        n5_far=0,
    )
    if not len(m):
        return out
    far = m.moon_sep.values > MOON_EXCL_DEG  # moon_sep is 180 with the moon down
    hi = m.alt.values > 30
    V, det = m.Vmag.values, m.detected.values
    s5, s4, n5 = far & hi & (V < 5), far & hi & (V < 4), ~far & hi & (V < 5)
    out.update(
        fd5_far=det[s5].mean() if s5.any() else np.nan,
        fd4_far=det[s4].mean() if s4.any() else np.nan,
        fd5_near=det[n5].mean() if n5.any() else np.nan,
        n5_far=int(s5.sum()),
    )
    b = far & (m.alt.values > 12) & (V < 4)
    out["n_bright_vis"] = int(b.sum())
    pts = cat.loc[cat.sharpness > 0.2, ["x", "y"]].values if len(cat) else []
    if len(pts) >= 20 and b.sum() >= 15:
        d, _ = cKDTree(pts).query(m[["x", "y"]].values[b], distance_upper_bound=3.0)
        n = int(np.isfinite(d).sum())
        out["ast_n_all"] = n
        out["ast_ok"] = bool(n >= max(10, 0.25 * b.sum()) and n >= 25)
    return out


def cell_maps(pix, pe, det, nside, min_exp=3.0):
    """Cloud index per cell (1 - observed / expected), NaN where fewer than min_exp stars are expected."""
    npix = hp.nside2npix(nside)
    ee = np.bincount(pix, weights=pe, minlength=npix)
    oo = np.bincount(pix, weights=det, minlength=npix)
    cp = np.full(npix, np.nan, np.float32)
    g = ee >= min_exp
    cp[g] = np.clip(1 - oo[g] / ee[g], 0, 1)
    return cp


def frac_cloudy(cp):
    """Fraction of the cells with a value whose cloud index is > 0.5 (NaN if none)."""
    ok = np.isfinite(cp)
    return float((cp[ok] > 0.5).mean()) if ok.any() else np.nan


@dataclass
class FrameResult:
    """One frame's reduction and scores.

    rec: the frames/ row of allsky_reduce plus the regate_frames, cloud_metric and cloud_metric_deep columns (deep
    ones suffixed _deep where the names clash) and `stint`. The rest is None for a frame that was not reduced
    (daylight, short exposure, bad EXIF time): image is the black-subtracted green plane, p / flip its astrometric
    solution (allsky_reduce.project), bsc the BSC matches (allsky_reduce `matches`), deep the deep stars of the index
    (V, alt, az, x, y, detected), and cells the HEALPix cell maps (horizon coordinates, ring order):
    cloud_idx_pix8 (standard), cloud_idx_deep_pix8, cloud_idx_deep_pix16 and ext_deep_pix8 (mag).
    """

    rec: dict
    image: np.ndarray = None
    p: np.ndarray = None
    flip: int = 1
    bsc: pd.DataFrame = None
    deep: pd.DataFrame = None
    cells: dict = field(default_factory=dict)


class _Reducer(Reducer):
    """Reducer that reads through a caller's fetch (e.g. another S3 client) and keeps the last raw frame read."""

    def __init__(self, sol, unit_sols=None, fetch=None):
        super().__init__(sol, unit_sols)
        self._fetch = fetch
        self.last_raw = None

    def fetch(self, uri):
        self.last_raw = self._fetch(uri) if self._fetch else super().fetch(uri)
        return self.last_raw


class LiveNight:
    """One night (day_obs) reduced frame by frame.

    unit: the camera unit of tonight's frames (frame_unit), so that the seed comes from the nearest night of the same
    body + lens. Without it the seed is the nearest solved night of any unit, as for a night the unit history lacks.
    fetch: callable uri -> bytes for reading the frames; default allsky_reduce's (local path or the LFA S3 profile).
    """

    def __init__(self, day_obs, unit=None, fetch=None):
        self.day_obs = int(day_obs)
        units = _night_units()
        if unit:
            units[self.day_obs] = [unit]
        sol, unit_sols = load_solutions(self.day_obs, units)
        self.stints = stint_keys()
        self.sol = apply_lens_cal(sol, self.day_obs, self.stints)
        unit_sols = {
            k: apply_lens_cal(v, self.day_obs, self.stints)
            for k, v in unit_sols.items()
        }
        self.reducer = _Reducer(self.sol, unit_sols, fetch)
        eph = night_ephemeris(self.day_obs)
        self.reducer.eph = eph
        self.cm, self.cmd = load_models()
        if not DEEP_CAT.exists():
            build_deep_catalog()
        self.deep_cat = pd.read_parquet(DEEP_CAT)
        # deep catalogue HA/Dec once per night at the middle of tonight's dark time (deep_match uses the median frame)
        noon = eph["mjd"][0] + 0.5
        dark = (eph["sun_alt"] < -12) & (eph["mjd"] >= noon)
        self.mjd0 = float(np.median(eph["mjd"][dark])) if dark.any() else noon + 0.5
        self._hadec = None
        self.recs, self.ps, self._disk_R = {}, {}, {}

    def is_dark(self, head):
        """Whether Reducer.reduce would reduce a frame (sun below SUN_ALT_MAX, exposure of at least MIN_EXPTIME),
        from the frame's first 256 kB, so that a daytime frame need not be read whole. True when the EXIF lacks the
        time or exposure, leaving the decision to reduce."""
        import astropy.units as u
        from astropy.time import Time

        tags = read_tags(head)
        if "EXIF DateTimeOriginal" not in tags or "EXIF ExposureTime" not in tags:
            return True
        exptime = float(Fraction(str(tags["EXIF ExposureTime"])))
        dto = str(tags["EXIF DateTimeOriginal"])
        t = (
            Time(dto.replace(":", "-", 2).replace(" ", "T"), scale="utc")
            + exptime / 2 * u.s
        )
        return self.reducer.solar(t)[0] <= SUN_ALT_MAX and exptime >= MIN_EXPTIME

    def stint(self, unit):
        """Service stint of a unit tonight (allsky_units.stint_of), or its body/lens if never seen."""
        opt = optics(unit) if isinstance(unit, str) else None
        if opt is None:
            return None
        return stint_of(self.day_obs, opt, self.stints) or opt

    def process(self, uri, seq):
        """Reduce and score one frame; returns a FrameResult."""
        seq = int(seq)
        rec, cat, m, _, mp = self.reducer.reduce(uri, seq, self.day_obs)
        self.recs[seq] = rec
        if not rec.get("reduced"):
            return FrameResult(rec=rec)
        p, flip = mp["p"], int(rec["ast_flip"])
        self.ps[seq] = p
        rec.update(regate(cat, m))
        rec["geometry_ok"] = bool(rec["ast_mode"] != "failed" or rec["ast_ok"])
        stint = self.stint(rec["unit"])
        rec["stint"] = stint
        # the model's lens-epoch fallback takes the median disk radius of the unit's frames (cloud_metric._one)
        radii = self._disk_R.setdefault(stint, [])
        radii.append(rec["disk_R"])
        R = float(np.nanmedian(radii)) if np.isfinite(radii).any() else np.nan
        cells = {}
        rec.update(self._score_standard(rec, m, mp["sky"], stint, R, cells))
        deep_scores, deep = self._score_deep(
            rec, cat, p, flip, mp["sky"], stint, R, cells
        )
        rec.update(deep_scores)
        return FrameResult(
            rec=rec,
            image=green_plane(self.reducer.last_raw),
            p=p,
            flip=flip,
            bsc=m,
            deep=deep,
            cells=cells,
        )

    def _score_standard(self, rec, m, sky, stint, R, cells):
        """cloud_metric._one for one frame."""
        cm = self.cm
        m = m[(m.Vmag < 5.5) & (m.alt > 20)]
        alt, az = m.alt.values, m.az.values
        skyv = sky[hp.ang2pix(32, np.radians(90 - alt), np.radians(az))]
        vb = np.clip(np.digitize(m.Vmag.values, cm.VB) - 1, 0, len(cm.VB) - 2)
        ab = np.clip(np.digitize(alt, cm.AB) - 1, 0, len(cm.AB) - 2)
        sb = np.clip(
            np.digitize(np.nan_to_num(skyv, nan=1.0), cm.SB) - 1, 0, len(cm.SB) - 2
        )
        key, P = cm.table_for(int(rec["night"]), R, stint)
        pexp = P[vb, ab, sb]
        use = (m.moon_sep.values > 25) & np.isfinite(pexp) & np.isfinite(skyv)
        pe, det, V = pexp[use], m.detected.values[use].astype(float), m.Vmag.values[use]
        e, o = pe.sum(), det.sum()
        e4, o4 = pe[V < 4.5].sum(), det[V < 4.5].sum()
        pix8 = hp.ang2pix(NS8, np.radians(90 - alt[use]), np.radians(az[use]))
        cp = cell_maps(pix8, pe, det, NS8)
        cells["cloud_idx_pix8"] = cp
        return dict(
            n_exp=e,
            n_obs=o,
            cloud_idx=float(np.clip(1 - o / e, 0, 1)) if e > 0 else np.nan,
            cloud_idx_V4=float(np.clip(1 - o4 / e4, 0, 1)) if e4 > 0 else np.nan,
            frac_sky_cloudy=frac_cloudy(cp),
            n_cells=int(np.isfinite(cp).sum()),
            model_key=key,
        )

    def _deep_altaz(self, mjd):
        if self._hadec is None:
            ha0, dec0, site = night_hadec(self.deep_cat, self.mjd0)
            self._hadec = ha0, dec0, site, lst_deg(self.mjd0, site)
        ha0, dec0, site, lst0 = self._hadec
        return hadec_to_altaz(ha0 + (lst_deg(mjd, site) - lst0), dec0)

    def _score_deep(self, rec, cat, p, flip, sky, stint, R, cells):
        """deep_match._one, then cloud_metric_deep._one, for one frame, plus the cell extinction map."""
        from scipy.spatial import cKDTree

        cmd = self.cmd
        alt, az = self._deep_altaz(rec["mjd"])
        keep = alt > ALT_MIN
        if rec["moon_alt"] > -5:
            keep &= angsep(alt, az, rec["moon_alt"], rec["moon_az"]) > MOON_EXCL_DEG
        alt, az, idx = alt[keep], az[keep], np.flatnonzero(keep)
        x, y = project(p, alt, az, flip)
        if len(cat):
            tr = cKDTree(cat[["x", "y"]].values)
            d, _ = tr.query(np.c_[x, y], distance_upper_bound=DEEP_R)
            det = np.isfinite(d)
            dc, _ = tr.query(np.c_[x + CHANCE_DX, y], distance_upper_bound=DEEP_R)
            chance = np.isfinite(dc)
        else:
            det = chance = np.zeros(len(x), bool)
        V = self.deep_cat.Vmag.values[idx]
        a20 = alt > 20
        s = (alt > 30) & (V >= 6.0) & (V < 7.25)
        c = a20 & (V >= 6.0)
        out = dict(
            n_deep=int(a20.sum()),
            fdeep_far=float(det[s].mean()) if s.any() else np.nan,
            p_chance=float(chance[c].mean()) if c.any() else np.nan,
            n_exp_deep=np.nan,
            n_obs_deep=np.nan,
            cloud_idx_deep=np.nan,
            ext_deep=np.nan,
        )
        # cloud_metric_deep: stars above 20 deg with a sky value and a model probability
        alt, az, x, y, V, det = alt[a20], az[a20], x[a20], y[a20], V[a20], det[a20]
        skyv = sky[hp.ang2pix(32, np.radians(90 - alt), np.radians(az))]
        ab = np.clip(np.digitize(alt, cmd.AB) - 1, 0, len(cmd.AB) - 2)
        sb = np.clip(
            np.digitize(np.nan_to_num(skyv, nan=1.0), cmd.SB) - 1, 0, len(cmd.SB) - 2
        )
        key, P = cmd.table_for(int(rec["night"]), R, stint)
        out["model_key_deep"] = key
        pe = np.full(len(V), np.nan)
        ok = np.isfinite(skyv)
        pe[ok] = P[
            np.clip(np.digitize(V[ok], cmd.VB) - 1, 0, len(cmd.VB) - 2), ab[ok], sb[ok]
        ]
        ok &= np.isfinite(pe)
        alt, az, x, y, V, det, ab, sb, pe = (
            a[ok] for a in (alt, az, x, y, V, det, ab, sb, pe)
        )
        deep = pd.DataFrame(dict(V=V, alt=alt, az=az, x=x, y=y, detected=det))
        e, o = pe.sum(), float(det.sum())
        pix8 = hp.ang2pix(NS8, np.radians(90 - alt), np.radians(az))
        pix16 = hp.ang2pix(NS16, np.radians(90 - alt), np.radians(az))
        cp8 = cell_maps(pix8, pe, det, NS8)
        cp16 = cell_maps(pix16, pe, det, NS16)
        ext8 = np.full(hp.nside2npix(NS8), np.nan, np.float32)
        if len(pe):
            out.update(
                n_exp_deep=e,
                n_obs_deep=o,
                cloud_idx_deep=float(np.clip(1 - o / e, 0, 1)) if e > 0 else np.nan,
            )
            S = cmd.shifted(
                P, V, ab, sb
            )  # [star, grey shift DM]: P(detect) dimmed by DM mag
            if e >= cmd.MIN_EXP_EXT:
                curve = S.sum(axis=0)
                out["ext_deep"] = (
                    float(np.interp(-o, -curve, cmd.DM)) if o < curve[0] else 0.0
                )
            ext8 = self._cell_extinction(S, pix8, pe, det)
        out.update(
            frac_sky_cloudy_deep=frac_cloudy(cp8),
            n_cells8=int(np.isfinite(cp8).sum()),
            n_cells16=int(np.isfinite(cp16).sum()),
        )
        cells.update(
            cloud_idx_deep_pix8=cp8, cloud_idx_deep_pix16=cp16, ext_deep_pix8=ext8
        )
        return out, deep

    def _cell_extinction(self, S, pix, pe, det):
        """ext_deep per NSIDE-8 cell: the grey shift that brings the cell's expected count to its observed one.
        Capped at the model's largest shift (3 mag), which a cell with no star detected reads as a lower limit.
        """
        npix = hp.nside2npix(NS8)
        ext = np.full(npix, np.nan, np.float32)
        ee = np.bincount(pix, weights=pe, minlength=npix)
        oo = np.bincount(pix, weights=det, minlength=npix)
        cells = np.flatnonzero(ee >= EXT_CELL_MIN_EXP)
        if not len(cells):
            return ext
        curves = np.stack(
            [
                np.bincount(pix, weights=S[:, j], minlength=npix)
                for j in range(S.shape[1])
            ],
            axis=1,
        )
        for c in cells:
            ext[c] = (
                np.interp(-oo[c], -curves[c], self.cmd.DM)
                if oo[c] < curves[c, 0]
                else 0.0
            )
        return ext

    def night_solution(self):
        """The night's astrometric solution as allsky_reduce.run_night chooses it (best frame of > 100 matches, else
        of refine frames with >= 40 matches at < 0.8 px), or None. run_night's extra tier for the first night of a
        unit with no seed is left out: live, that unit's frames refine from its own best bootstrap anyway.
        """
        fr = pd.DataFrame([r for r in self.recs.values() if r.get("reduced")])
        if not len(fr):
            return None
        good = fr[fr.ast_n > 100]
        if not len(good):
            good = fr[
                (fr.ast_mode == "refine") & (fr.ast_n >= 40) & (fr.ast_rms_px < 0.8)
            ]
        if not len(good):
            return None
        good = good[good.unit == good.unit.value_counts().idxmax()]
        best = good.sort_values("ast_rms_px").iloc[0]
        p = self.ps[int(best.seq)]
        dR = (
            float(np.nanmedian(good.disk_R))
            if np.isfinite(good.disk_R).any()
            else self.sol["disk_R_px"]
        )
        th = np.pi / 2
        tilt = _tilt(p)
        return dict(
            {k: v for k, v in self.sol.items() if k not in ("sensor_tilt", "lens_cal")},
            **(dict(sensor_tilt=list(tilt), lens_cal=True) if tilt else {}),
            cx=float(p[0]),
            cy=float(p[1]),
            rot_vec=[float(v) for v in p[2:5]],
            f_px_per_rad=float(p[5]),
            k1=float(p[6]),
            k2=float(p[7]),
            optical_axis_tilt_deg=axis_tilt_deg(p[2:5]),
            zenith_px_scale_arcmin=float(np.degrees(1 / p[5]) * 60),
            horizon_r_px=float(p[5] * th * (1 + p[6] * th**2 + p[7] * th**4)),
            flip=int(best.ast_flip),
            disk_R_px=dR,
            frame=str(best.uri),
            t_mid=str(best.t_mid),
            n_matched=int(best.ast_n),
            rms_px=float(best.ast_rms_px),
            n_frames_solved=int(len(good)),
            day_obs=self.day_obs,
            unit=best.unit,
        )

    def write_night_solution(self):
        """Write calib/astrometry/<day_obs>.json, the seed of the following nights; returns its path or None."""
        sol = self.night_solution()
        if sol is None:
            return None
        d = OUT / "calib" / "astrometry"
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / f"{self.day_obs}.json.tmp"
        with open(tmp, "w") as f:
            json.dump(sol, f, indent=1)
        os.replace(tmp, d / f"{self.day_obs}.json")
        return d / f"{self.day_obs}.json"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("day_obs", type=int)
    ap.add_argument("files", nargs="+", help="raw frames (ascYYMMDDNNNN.cr2 / .cr3)")
    ap.add_argument("--out", help="write the frame rows to this parquet file")
    a = ap.parse_args()
    files = sorted(a.files, key=lambda f: int(RAW_NAME.search(f).group(2)))
    with open(files[-1], "rb") as f:
        unit = frame_unit(f.read(1 << 18))
    night = LiveNight(a.day_obs, unit=unit)
    rows = []
    for f in files:
        t0 = time.time()
        r = night.process(f, int(RAW_NAME.search(f).group(2))).rec
        rows.append(r)
        if r.get("reduced"):
            print(
                f"{r['seq']:4d} {r['t_mid'][11:19]} {r['ast_mode']:9s} n={r['ast_n']:4d} "
                f"cloud_idx={r['cloud_idx']:.2f} deep={r['cloud_idx_deep']:.2f} "
                f"ext_deep={r['ext_deep']:.2f} {time.time() - t0:.1f}s",
                flush=True,
            )
        else:
            print(f"{r['seq']:4d} skipped: {r.get('skip_reason')}", flush=True)
    if a.out:
        pd.DataFrame(rows).to_parquet(a.out)
