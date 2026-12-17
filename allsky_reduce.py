#!/usr/bin/env python3
"""All-sky camera (Canon EOS 5D Mk IV until 2026-12-12, EOS R6 Mark III since; EF 8-15 mm fisheye, Cerro Pachón)
per-frame reducer.

For each night (day_obs) listed on the command line:
  * stream every raw frame (CR2 or CR3; LFA S3 or disk), read EXIF time/exposure, skip frames with sun alt > SUN_ALT_MAX
  * decode the green Bayer plane (green[0::2,1::2]), subtract black, build a 4x-binned background
  * detect point sources (DAOStarFinder) on the high-passed plane
  * solve a tilt-aware fisheye astrometric model against the Yale BSC (refined from the epoch solution;
    falls back to a coarse roll search if the camera has moved)
  * match catalog stars V<V_CAT to detections -> per-star detected flag + instrumental magnitude
  * build horizon-coordinate HEALPix maps (NSIDE 32, same as DREAM): n_catalog, n_detected, sky (ADU/s)
  * detect elongated features (satellite / aircraft streaks)
  * store an 8x-binned calibrated green image
Outputs under OUT/<kind>/<day_obs>.* :
  frames/   <day_obs>.parquet   one row per frame (scalars: time, exposure, sun/moon, n_det, n_match, frac_det, zp, k, sky, rms, flags;
                                n_phot_sat = saturated stars left out of the zp fit, NaN for a model without a cut)
  catalogs/ <day_obs>.parquet   all detections (frame seq, x, y, flux, peak, sharpness, roundness, alt, az)
  matches/  <day_obs>.parquet   catalog stars with detected flag and m_inst (seq, HR, Vmag, alt, az, x, y, detected, m_inst)
  streaks/  <day_obs>.parquet   elongated components (seq, x0,y0,x1,y1, length_px, flux)
  maps/     <day_obs>.h5        healpix maps per frame [nframe, 12288] (n_cat, n_det, sky) + binned images [nframe, 282, 422] uint16
  calib/astrometry/<day_obs>.json  per-night refined astrometric solution (tagged with the camera unit)
v4 (2026-10-10): every frame records its camera unit (EXIF body/lens serial + focal length) and true `night`
(UTC - 12 h of the EXIF time; 2021-07..2022-05 directories are UTC dates, so their frames straddle two nights);
each unit is seeded from the nearest solved night of the SAME unit (the camera was swapped 6 times, see
build_unit_history.py); frames whose EXIF clock is >2 days from the directory date are skipped (bad_exif_time).
v5 (2026-10-10): looser DAOStarFinder shape cuts (DAO_SHAPE); otherwise identical to v4.
v6 (2026-10-15): plate-scale scan (SCALE_SCAN, +-12 %) before the refine when the running solution matches poorly,
and seeds are matched on body + lens only (the EXIF focal length is a rounded zoom reading): the 8-15 mm zoom of
8323/0552 creeps after the 2026-10-10 restart (8 -> 9 mm tag on 10-12; a 9-mm seed came from 2024, before the re-mount).
v7 (2026-12-12): reads the CR3 frames of the EOS R6 Mark III (body 165202001728, swapped in on 2026-12-12 between seq 112
and 115): EXIF via allsky_raw.read_tags, black level by camera model (2048 for the R6 Mark III; LibRaw's is wrong), the
green plane is 2320 x 3479 (was 2251 x 3372). CR2 output is unchanged. A unit with no seed of its own (first night of
a new body or lens) gets a wider bootstrap (disk centre +-30 px, running k1) and a second pass seeded from its best
frame, and its night solution is kept at the running-solution standard (README, v7).
Run:  python allsky_reduce.py 20260520 20260521 --workers 32
"""

import os, sys, io, json, time, argparse, pathlib, warnings, traceback
import numpy as np, pandas as pd

from allsky_paths import ALLSKY_OUT, s3_client
from allsky_units import (
    optics,
    LENS_CAL,
    stint_of,
    stint_keys,
    mounting_of,
    mounting_keys,
)
from allsky_raw import read_tags, black_level, linear_limit, star_sat_level

warnings.filterwarnings("ignore")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

OUT = ALLSKY_OUT
INDEX = OUT / "index" / "frame_index.parquet"
BSC = OUT / "catalogs" / "bsc5_v50.parquet"
EPOCH_SOL = OUT / "calib" / "astrometry_bootstrap_clear.json"
SUN_ALT_MAX = -12.0  # only frames darker than nautical twilight
MIN_EXPTIME = 10.0  # night frames are 30 s; twilight frames 1 s are skipped
V_CAT = 6.0  # catalog depth for matching / completeness
NSIDE = 32  # DREAM convention
BIN = 8  # stored image binning (green plane 2251x3372 -> 281x421 on the 5D Mk IV, 2320x3479 -> 290x434 on the R6 Mark III)
BLACK = 2049.0  # 5D Mk IV; the reducer takes each frame's black level from allsky_raw.black_level (by EXIF model)
MOON_EXCL_DEG = 25.0  # catalog stars closer than this to the moon are excluded from astrometry and completeness
MATCH_MAX = 6000  # match against (up to) this many sharp detections, brightest first
SITE = dict(lat=-30.2446, lon=-70.7494, height=2663.0)
PIPE_VERSION = 9
# DAOStarFinder shape cuts. v1-v4 used sharpness 0.1-1.2, roundness +-0.8, which rejects the soft, elongated off-axis
# PSFs of the defocused configurations (FWHM 2.6-3.5 px): V<5 clear-sky completeness 0.67-0.84 there, 0.53-0.72 at
# alt 20-30 deg. These cuts give 0.90-1.00 in every configuration for +0.005-0.014 chance matches (2026-10-10 test).
DAO_SHAPE = dict(sharplo=0.05, sharphi=2.0, roundlo=-1.5, roundhi=1.5)
# v6: plate-scale factors tried before the refine when the running solution matches < 60 % of bright stars
SCALE_SCAN = np.r_[np.arange(0.88, 0.999, 0.005), np.arange(1.005, 1.121, 0.005)]


def unit_key(body, lens, focal):
    """Camera unit label: last 4 digits of body / lens serial + focal length, e.g. '8323/0552/8'."""
    return f"{str(body)[-4:]}/{str(lens)[-4:]}/{focal}"


# ----------------------------------------------------------------------------- geometry
def unit(alt, az):
    a, z = np.radians(alt), np.radians(az)
    return np.c_[
        np.cos(a) * np.sin(z), np.cos(a) * np.cos(z), np.sin(a)
    ]  # x=E, y=N, z=up


def angsep(alt, az, alt0, az0):
    return np.degrees(
        np.arccos(
            np.clip(
                np.sin(np.radians(alt)) * np.sin(np.radians(alt0))
                + np.cos(np.radians(alt))
                * np.cos(np.radians(alt0))
                * np.cos(np.radians(az - az0)),
                -1,
                1,
            )
        )
    )


def _tilt(p):
    """Sensor tilt (t1, t2) of a solution vector, or None: p is 8 numbers (cx, cy, rot_vec, f, k1, k2), or 10 with
    the tilt of a calibrated unit (allsky_units.LENS_CAL) appended."""
    if len(p) >= 10 and (p[8] != 0 or p[9] != 0):
        return float(p[8]), float(p[9])
    return None


def p_from_sol(s):
    """Solution vector of a seed / night solution dict (always 10 numbers; the tilt is 0, 0 unless calibrated)."""
    return np.array(
        [
            s["cx"],
            s["cy"],
            *s["rot_vec"],
            s["f_px_per_rad"],
            s["k1"],
            s["k2"],
            *s.get("sensor_tilt", (0.0, 0.0)),
        ],
        dtype=float,
    )


def apply_lens_cal(sol, day_obs, keys=None):
    """Seed with the lens calibration of its unit's stint on this night (allsky_units.LENS_CAL) laid over it.

    k2 and the sensor tilt always come from the calibration. A seed fitted without it (no 'lens_cal' mark, e.g. the
    night solution of an earlier pipeline version) also takes the calibration's f and k1, which go with that k2.
    A stint with no calibration gets its seed back as is, unless the seed carries another mounting's calibration:
    the tilt belongs to that mounting and is dropped (k2, a property of the lens, stays).
    """
    opt = optics(sol.get("unit"))
    stint = stint_of(day_obs, opt, keys) if opt else None
    cal = LENS_CAL.get(stint)
    if cal is None:
        if not sol.get("lens_cal"):
            return sol
        print(
            f"{day_obs}: no lens calibration for stint {stint}; the seed's tilt (from an earlier mounting) "
            f"is dropped. Fit one with fit_lens_cal.py and add it to allsky_units.LENS_CAL.",
            flush=True,
        )
        return {k: v for k, v in sol.items() if k not in ("sensor_tilt", "lens_cal")}
    s = dict(sol, k2=cal["k2"], sensor_tilt=list(cal["tilt"]))
    if not sol.get("lens_cal"):
        s.update(f_px_per_rad=cal["f"], k1=cal["k1"])
    s["lens_cal"] = True
    return s


def project(p, alt, az, flip):
    from scipy.spatial.transform import Rotation

    cx, cy, rx, ry, rz, f, k1, k2 = p[:8]
    v = Rotation.from_rotvec([rx, ry, rz]).apply(unit(alt, az))
    th = np.arccos(np.clip(v[:, 2], -1, 1))
    phi = np.arctan2(v[:, 1], v[:, 0])
    rr = f * th * (1 + k1 * th**2 + k2 * th**4)
    t = _tilt(p)
    if t is None:
        return cx + rr * np.cos(phi) * flip, cy + rr * np.sin(phi)
    X, Y = rr * np.cos(phi), rr * np.sin(phi)
    den = 1 + (t[0] * X + t[1] * Y) / f
    return cx + X / den * flip, cy + Y / den


def axis_tilt_deg(rot_vec):
    """Angle (deg) between the optical axis and the zenith for a solution's rotation vector: the angle of the rotated
    z-axis, acos(R[2, 2]). The norm of the vector's x, y part is NOT this angle once the roll is large (allskycam
    roll ~258 deg: the norm is ~2.9x the tilt)."""
    from scipy.spatial.transform import Rotation

    return float(
        np.degrees(
            np.arccos(np.clip(Rotation.from_rotvec(rot_vec).as_matrix()[2, 2], -1, 1))
        )
    )


def deproject(p, x, y, flip):
    """Pixel -> (alt, az) by inverting the radial polynomial numerically (vectorised Newton)."""
    from scipy.spatial.transform import Rotation

    cx, cy, rx, ry, rz, f, k1, k2 = p[:8]
    dx, dy = (x - cx) * flip, (y - cy)
    t = _tilt(p)
    if t is not None:  # exact inverse of the tilt in project()
        s = 1 / (1 - (t[0] * dx + t[1] * dy) / f)
        dx, dy = dx * s, dy * s
    rr = np.hypot(dx, dy)
    phi = np.arctan2(dy, dx)
    th = rr / f
    for _ in range(6):
        g = f * th * (1 + k1 * th**2 + k2 * th**4) - rr
        dg = f * (1 + 3 * k1 * th**2 + 5 * k2 * th**4)
        th = th - g / dg
    v = np.c_[np.sin(th) * np.cos(phi), np.sin(th) * np.sin(phi), np.cos(th)]
    v = Rotation.from_rotvec([rx, ry, rz]).inv().apply(v)
    alt = np.degrees(np.arcsin(np.clip(v[:, 2], -1, 1)))
    az = np.degrees(np.arctan2(v[:, 0], v[:, 1])) % 360
    return alt, az


def disk_center(bg_small, binf):
    """Centre (full-plane px) of the illuminated fisheye disk from a binned background image; None if not found."""
    import cv2

    sm = cv2.GaussianBlur(bg_small.astype(np.float32), (0, 0), 1.5)
    pos = sm[sm > 1.0]
    if pos.size < 100:
        return None
    thr = max(1.5, 0.25 * np.median(pos))
    mask = cv2.morphologyEx(
        (sm > thr).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
    )
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return None
    i = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    edge = cv2.Canny((lab == i).astype(np.uint8) * 255, 50, 150)
    ey, ex = np.where(edge > 0)
    h, w = sm.shape
    keep = (ex > 2) & (ex < w - 3) & (ey > 2) & (ey < h - 3)
    ex, ey = ex[keep], ey[keep]
    if len(ex) < 50:
        return None
    A = np.c_[2 * ex, 2 * ey, np.ones(len(ex))]
    b = ex**2 + ey**2
    cx, cy, c0 = np.linalg.lstsq(A, b, rcond=None)[0]
    return (
        float((cx + 0.5) * binf),
        float((cy + 0.5) * binf),
        float(np.sqrt(max(c0 + cx**2 + cy**2, 0)) * binf),
    )


# ----------------------------------------------------------------------------- per-frame worker
class Reducer:
    def __init__(self, sol, unit_sols=None):
        import healpy as hp
        from astropy.coordinates import EarthLocation
        import astropy.units as u

        self.sol = dict(sol)
        self.p = p_from_sol(sol)
        self.flip = sol["flip"]
        self.unit = sol.get("unit")
        self.unit_sols = dict(
            unit_sols or {}
        )  # unit -> seed solution (nearest solved night of that unit)
        self.site = EarthLocation(
            lat=SITE["lat"] * u.deg,
            lon=SITE["lon"] * u.deg,
            height=SITE["height"] * u.m,
        )
        self.bsc = pd.read_parquet(BSC)
        self.bsc = self.bsc[self.bsc.Vmag < V_CAT].reset_index(drop=True)
        self.hp = hp
        self.npix = hp.nside2npix(NSIDE)
        self._s3 = None
        self.eph = None  # per-night 1-min table: mjd, sun_alt, moon_alt, moon_az(unwrapped), moon_illum

    @property
    def s3(self):
        if self._s3 is None:
            self._s3 = s3_client()
        return self._s3

    def fetch(self, uri):
        if uri.startswith("s3://"):
            b, k = uri[5:].split("/", 1)
            buf = io.BytesIO()
            self.s3.download_fileobj(b, k, buf)
            return buf.getvalue()
        return open(uri, "rb").read()

    def catalog_altaz(self, t):
        from astropy.coordinates import SkyCoord, AltAz
        import astropy.units as u

        aa = SkyCoord(
            self.bsc.ra.values * u.deg, self.bsc.dec.values * u.deg
        ).transform_to(AltAz(obstime=t, location=self.site))
        return aa.alt.deg, aa.az.deg

    def solar(self, t):
        if self.eph is not None and self.eph["mjd"][0] <= t.mjd <= self.eph["mjd"][-1]:
            e = self.eph
            return (
                float(np.interp(t.mjd, e["mjd"], e["sun_alt"])),
                float(np.interp(t.mjd, e["mjd"], e["moon_alt"])),
                float(np.interp(t.mjd, e["mjd"], e["moon_az"]) % 360),
                float(np.interp(t.mjd, e["mjd"], e["moon_illum"])),
            )
        from astropy.coordinates import get_body, get_sun, AltAz

        aa = AltAz(obstime=t, location=self.site)
        s = get_sun(t).transform_to(aa)
        m = get_body("moon", t, self.site)
        ma = m.transform_to(aa)
        elong = m.separation(get_sun(t)).deg
        return (
            float(s.alt.deg),
            float(ma.alt.deg),
            float(ma.az.deg),
            float((1 - np.cos(np.radians(elong))) / 2),
        )

    def use_unit(self, unit):
        """Switch the running solution to this unit's seed when the frame comes from a different camera unit."""
        if optics(unit) == optics(self.unit) or optics(unit) not in self.unit_sols:
            return
        s = self.unit_sols[optics(unit)]
        self.sol = dict(s)
        self.p = p_from_sol(s)
        self.flip = s["flip"]
        self.unit = unit

    def refine_astrometry(
        self, stars, alt, az, vmag, disk_c=None, moon=None, scan=True, offsets=False
    ):
        """Refine the fisheye solution on bright stars. Returns (p, n_matched@3px, rms, mode, flip); flip is the
        handedness that goes with p (the running self.flip when the fit failed).
        mode: refine (small update of the running solution) | bootstrap (coarse search after the camera moved)
              | failed (too few stars: clouds / moon; the running solution is returned unchanged).
        offsets: also start the bootstrap from centres +-30 px around the disk centre. For a unit with no seed
              of its own (new body or lens): the zenith need not sit at the disk centre (R6 Mark III 2026-12-12:
              34 px off, vs <=20 px for the 5D bodies), and a zero-tilt start 34 px off matches too few stars.
        """
        from scipy.optimize import least_squares
        from scipy.spatial import cKDTree

        p = self.p.copy()
        flip = self.flip
        bright = (vmag < 4.0) & (alt > 12)
        if moon is not None and moon[0] > -5:
            bright &= angsep(alt, az, moon[0], moon[1]) > MOON_EXCL_DEG
        A, Z = alt[bright], az[bright]
        nb = int(bright.sum())
        if nb < 15 or len(stars) < 20:
            return p, 0, np.nan, "failed", flip
        good = (
            stars[(stars[:, 4] > 0.2)] if stars.shape[1] > 4 else stars
        )  # drop diffuse glare/nebulosity detections
        tr = cKDTree(good[:MATCH_MAX, :2] if len(good) > MATCH_MAX else good[:, :2])

        # Coarse tree for a unit with no seed (offsets): only the brightest detections, about three per bright
        # catalogue star. A clear, sharp frame has 9-10 thousand detections, 2.7 of them within 25 px of any
        # position, so against all of them every trial geometry matches every star and the coarse search cannot tell
        # them apart (20261214, first night of the re-mounted 9127/0545: 2 of 59 frames solved, at 1.6 px). The
        # indices are those of `good`, which is sorted brightest first.
        n_coarse = max(200, 3 * nb)
        trc = cKDTree(good[:n_coarse, :2]) if offsets and len(good) > n_coarse else tr

        def matched(pp, fl, tol, tree=tr):
            x, y = project(pp, A, Z, fl)
            d, i = tree.query(np.c_[x, y], distance_upper_bound=tol)
            ok = np.isfinite(d)
            return ok, i, d

        ok, i, d = matched(p, flip, 6.0)
        scanned = False
        if scan and ok.sum() < 0.6 * nb:
            # plate-scale scan: the 8-15 mm zoom creeps (2026-10-11..14: f 759 -> 842 px/rad, ~1 %/h on 10-11),
            # which the running solution cannot follow from a 6-px match; keep the scale only if it matches more
            n0, best = ok.sum(), None
            for k in SCALE_SCAN:
                pp = p.copy()
                pp[5] *= k
                okk, ii, dd = matched(pp, flip, 6.0)
                if okk.sum() > (best[1].sum() if best else n0):
                    best = (pp, okk, ii, dd)
            # a moonlit / cloudy frame's chance matches can favour a wrong scale: require a clear gain
            if best and best[1].sum() >= max(1.5 * n0, n0 + 8, 10, 0.25 * nb):
                (p, ok, i, d), scanned = best, True
        mode = "refine"
        if ok.sum() < max(10, 0.25 * nb):
            mode = "bootstrap"
            best = (0, None, flip)
            f0 = p[5]
            f_disk = p[5] * disk_c[2] / self.sol["disk_R_px"] if disk_c else p[5]
            shifts = (
                [(dx, dy) for dx in (-30, 0, 30) for dy in (-30, 0, 30)]
                if offsets
                else [(0, 0)]
            )
            seeds = [(p[0], p[1], f0)] + (
                [
                    (disk_c[0] + dx, disk_c[1] + dy, f_disk * k)
                    for dx, dy in shifts
                    for k in (0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15)
                ]
                if disk_c
                else [(p[0], p[1], f0 * k) for k in (0.85, 1.0, 1.15)]
            )
            # every lens so far has k1 = -0.036..-0.041 (7 % of the radius at alt 12 deg): start a new unit from the
            # running k1 instead of an undistorted model (a unit that has a seed keeps the v6 start, k1 = 0; since
            # v9 a re-mounted unit has none and starts as a new unit)
            k1_0 = p[6] if offsets else 0.0
            # a calibrated stint (LENS_CAL) keeps its constants and k1 through the coarse search; any other frame
            # starts without them, as before (a new unit must not inherit the previous unit's k2 and tilt)
            cal = bool(self.sol.get("lens_cal")) and not offsets
            if cal:
                k1_0 = p[6]
            k2_0 = p[7] if cal else 0.0
            for cx0, cy0, fs in seeds:
                for fl in (1, -1):
                    for rz in np.radians(np.arange(0, 360, 1.5)):
                        pp = p.copy()
                        pp[0], pp[1], pp[2], pp[3], pp[4], pp[5], pp[6], pp[7] = (
                            cx0,
                            cy0,
                            0.0,
                            0.0,
                            rz,
                            fs,
                            k1_0,
                            k2_0,
                        )
                        if not cal:
                            pp[8:] = 0.0
                        x, y = project(pp, A, Z, fl)
                        dd, _ = trc.query(np.c_[x, y], distance_upper_bound=25)
                        n = np.isfinite(dd).sum()
                        if n > best[0]:
                            best = (n, pp, fl)
            n, pp, fl = best
            if pp is None or n < max(12, 0.3 * nb):
                return self.p.copy(), int(n), np.nan, "failed", self.flip
            p, flip = pp, fl
            tols = [
                (25.0, [0, 1, 4, 5]),
                (12.0, [0, 1, 2, 3, 4, 5]),
                (6.0, [0, 1, 2, 3, 4, 5, 6]),
                (3.0, [0, 1, 2, 3, 4, 5, 6]),
            ]
        else:
            tols = [
                (6.0, [0, 1, 2, 3, 4]),
                (4.0, [0, 1, 2, 3, 4, 5, 6]),
                (3.0, [0, 1, 2, 3, 4, 5, 6]),
            ]  # free plate scale + k1 at the end so an inherited solution can re-converge
        for tol, free in tols:
            # the wide stages of a bootstrap match the bright detections only (chance matches, as above)
            ok, i, d = matched(
                p, flip, tol, trc if mode == "bootstrap" and tol > 6.0 else tr
            )
            if ok.sum() < 8:
                break
            X, Y = good[i[ok], 0], good[i[ok], 1]
            AA, ZZ = A[ok], Z[ok]

            def fun(q):
                pp = p.copy()
                pp[free] = q
                xx, yy = project(pp, AA, ZZ, flip)
                return np.r_[xx - X, yy - Y]

            p[free] = least_squares(fun, p[free], loss="soft_l1", f_scale=2.0).x
        ok, i, d = matched(p, flip, 3.0)
        n = int(ok.sum())
        rms = float(np.sqrt(np.mean(d[ok] ** 2))) if n else np.nan
        if n < max(10, 0.25 * nb) or not np.isfinite(rms) or rms > 2.0:
            if (
                scanned
            ):  # the scanned scale led nowhere: retry as v5 (refine / bootstrap from the running solution)
                return self.refine_astrometry(
                    stars, alt, az, vmag, disk_c, moon, scan=False, offsets=offsets
                )
            return self.p.copy(), n, rms, "failed", self.flip
        if (
            n >= 40 and rms < 1.2
        ):  # adopt as the running solution for the rest of this worker's frames
            self.p, self.flip = p.copy(), flip
        # the flip belongs to the returned p: a bootstrap that is not adopted as the running solution (n < 40 or
        # rms >= 1.2 px) may have fitted the other handedness than self.flip
        return p, n, rms, mode, flip

    def reduce(self, uri, seq, day_obs):
        import rawpy
        from astropy.time import Time
        import astropy.units as u
        from astropy.stats import sigma_clipped_stats
        from photutils.detection import DAOStarFinder
        from scipy import ndimage
        from scipy.spatial import cKDTree

        t0 = time.time()
        raw_bytes = self.fetch(uri)
        t_fetch = time.time() - t0
        tags = read_tags(raw_bytes)
        black = black_level(tags)
        white = linear_limit(tags)
        star_sat = star_sat_level(tags)
        dto = str(tags["EXIF DateTimeOriginal"])
        cam_unit = unit_key(
            tags.get("EXIF BodySerialNumber"),
            tags.get("EXIF LensSerialNumber"),
            tags.get("EXIF FocalLength"),
        )
        exptime = float(eval(str(tags["EXIF ExposureTime"])))
        iso = int(str(tags.get("EXIF ISOSpeedRatings", "0")))
        t = (
            Time(dto.replace(":", "-", 2).replace(" ", "T"), scale="utc")
            + exptime / 2 * u.s
        )
        night = int((t.datetime - pd.Timedelta(hours=12)).strftime("%Y%m%d"))
        dir_date = pd.Timestamp(str(day_obs))
        if abs((t.datetime - dir_date).total_seconds()) > 2 * 86400:
            # camera clock wrong (e.g. 2024-12-03 stamps on 2025-12-04 after a swap): sun/moon/catalogue would be wrong
            return (
                dict(
                    day_obs=day_obs,
                    seq=seq,
                    uri=uri,
                    t_exif=dto,
                    unit=cam_unit,
                    reduced=False,
                    skip_reason="bad_exif_time",
                ),
                None,
                None,
                None,
                None,
            )
        sun_alt, moon_alt, moon_az, moon_illum = self.solar(t)
        rec = dict(
            day_obs=day_obs,
            night=night,
            seq=seq,
            uri=uri,
            unit=cam_unit,
            t_mid=t.isot,
            mjd=t.mjd,
            exptime=exptime,
            iso=iso,
            model=str(tags.get("Image Model", "")).strip(),
            black=black,
            sun_alt=sun_alt,
            moon_alt=moon_alt,
            moon_az=moon_az,
            moon_illum=moon_illum,
            reduced=False,
        )
        if sun_alt > SUN_ALT_MAX or exptime < MIN_EXPTIME:
            rec["skip_reason"] = (
                "daylight" if sun_alt > SUN_ALT_MAX else "short_exposure"
            )
            return rec, None, None, None, None
        self.use_unit(cam_unit)
        # --- image
        r = rawpy.imread(io.BytesIO(raw_bytes))
        g = r.raw_image_visible[0::2, 1::2].astype(np.float32) - black
        ny, nx = g.shape
        bg8 = ndimage.median_filter(g[::8, ::8], size=11)
        bg = ndimage.zoom(bg8, 8, order=1)[:ny, :nx]
        disk_c = disk_center(bg8, 8)
        yy, xx = np.mgrid[:ny, :nx]
        if disk_c and 900 < disk_c[2] < 1400:
            cx, cy, R = disk_c
        else:
            cx, cy, R = self.p[0], self.p[1], self.sol["disk_R_px"]
        inside = np.hypot(xx - cx, yy - cy) < 0.96 * R
        hp_img = (g - bg) * inside
        _, _, std = sigma_clipped_stats(hp_img[inside][::7], sigma=3.0)
        rec.update(
            sky_median_adu_s=float(np.median(g[inside]) / exptime),
            noise_adu=float(std),
            sat_frac=float((g[inside] > white - black - 50).mean()),
        )
        # --- detections
        # locally adaptive threshold: noise map from 8x8 blocks (moon glare, Milky Way), floored at 0.6*global
        gy8, gx8 = ny // 8 * 8, nx // 8 * 8
        h8 = hp_img[:gy8, :gx8].reshape(ny // 8, 8, nx // 8, 8)
        loc = ndimage.median_filter(
            1.4826
            * np.median(
                np.abs(h8 - np.median(h8, axis=(1, 3), keepdims=True)), axis=(1, 3)
            ),
            5,
        )
        sd = np.full((ny, nx), std, np.float32)
        sd[:gy8, :gx8] = ndimage.zoom(loc, 8, order=1)[:gy8, :gx8]
        sd = np.maximum(sd, 0.6 * std)
        # min_separation=0: photutils 3 changed its default from 0 to 2.5 FWHM, which drops close pairs
        src = DAOStarFinder(fwhm=4.0, threshold=5.0, min_separation=0, **DAO_SHAPE)(
            hp_img / sd
        )
        if src is None or len(src) == 0:
            stars = np.zeros((0, 7))
            sat_star = np.zeros(0, bool)
        else:
            # photutils 3 names the centroids x_centroid / y_centroid
            src = src.to_pandas().rename(
                columns={"x_centroid": "xcentroid", "y_centroid": "ycentroid"}
            )
            xi = np.clip(np.round(src.xcentroid.values).astype(int), 0, nx - 1)
            yi = np.clip(np.round(src.ycentroid.values).astype(int), 0, ny - 1)
            src["flux"] = (
                hp_img[yi, xi] * 1.133 * 16.0
            )  # approx Gaussian flux (FWHM 4 px) in ADU from the peak; DAO flux was on the SNR image
            src["peak"] = hp_img[yi, xi]
            src["snr"] = src.peak / sd[yi, xi]
            src = src.sort_values("flux", ascending=False)
            # saturated star: its raw (black-subtracted) 3x3 core reaches the model's cut, if it has one
            if star_sat is None:
                sat_star = np.zeros(len(src), bool)
            else:
                xs = np.clip(np.round(src.xcentroid.values).astype(int), 1, nx - 2)
                ys = np.clip(np.round(src.ycentroid.values).astype(int), 1, ny - 2)
                core = np.max(
                    [g[ys + dy, xs + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)],
                    axis=0,
                )
                sat_star = core > star_sat - black - 50
            stars = src[
                [
                    "xcentroid",
                    "ycentroid",
                    "flux",
                    "peak",
                    "sharpness",
                    "roundness1",
                    "snr",
                ]
            ].values
        rec["n_det"] = len(stars)
        # --- astrometry + catalog match
        alt, az = self.catalog_altaz(t)
        p, n_ast, rms, mode, flip = self.refine_astrometry(
            stars,
            alt,
            az,
            self.bsc.Vmag.values,
            disk_c,
            moon=(moon_alt, moon_az),
            offsets=optics(cam_unit) != optics(self.unit)
            and optics(cam_unit) not in self.unit_sols,
        )
        rec.update(
            ast_flip=int(flip),
            ast_n=n_ast,
            ast_rms_px=rms,
            ast_mode=mode,
            ast_cx=float(p[0]),
            ast_cy=float(p[1]),
            ast_roll=float(p[4]),
            # NOT the axis tilt: the x, y norm of the rotation vector (~2.9x axis_tilt_deg at the allskycam roll).
            # Kept as it has been since v1 so the column means one thing over 2021-2026; fix at a full re-reduction.
            ast_tilt_deg=float(np.degrees(np.hypot(p[2], p[3]))),
            disk_cx=disk_c[0] if disk_c else np.nan,
            disk_cy=disk_c[1] if disk_c else np.nan,
            disk_R=disk_c[2] if disk_c else np.nan,
        )
        up = alt > 5
        cx_, cy_ = project(p, alt[up], az[up], flip)
        if len(stars):
            d, i = cKDTree(stars[:, :2]).query(
                np.c_[cx_, cy_], distance_upper_bound=3.0
            )
            det = np.isfinite(d)
            minst = np.where(
                det,
                -2.5 * np.log10(np.where(det, stars[np.where(det, i, 0), 2], 1.0)),
                np.nan,
            )
            satd = det & sat_star[np.where(det, i, 0)]
        else:
            det = np.zeros(up.sum(), bool)
            minst = np.full(up.sum(), np.nan)
            satd = np.zeros(up.sum(), bool)
        m = pd.DataFrame(
            dict(
                seq=seq,
                HR=self.bsc.HR.values[up],
                Vmag=self.bsc.Vmag.values[up],
                alt=alt[up],
                az=az[up],
                x=cx_,
                y=cy_,
                detected=det,
                m_inst=minst,
            )
        )
        m["moon_sep"] = (
            angsep(m.alt.values, m.az.values, moon_alt, moon_az)
            if moon_alt > -5
            else 180.0
        )
        hi = m[(m.alt > 30)]
        far = hi[hi.moon_sep > MOON_EXCL_DEG]
        near = hi[hi.moon_sep <= MOON_EXCL_DEG]
        rec["frac_det_alt30_V5"] = (
            float(far[far.Vmag < 5].detected.mean()) if (far.Vmag < 5).any() else np.nan
        )
        rec["frac_det_alt30_V4"] = (
            float(far[far.Vmag < 4].detected.mean()) if (far.Vmag < 4).any() else np.nan
        )
        rec["frac_det_alt30_V5_nearmoon"] = (
            float(near[near.Vmag < 5].detected.mean())
            if (near.Vmag < 5).any()
            else np.nan
        )
        rec["n_cat_alt30_V5"] = int((far.Vmag < 5).sum())
        use = (
            m.detected & (m.Vmag < 5.5) & (m.alt > 20) & (m.moon_sep > MOON_EXCL_DEG)
        ).values
        # n_phot_sat: saturated stars left out of the fit; NaN for a model without a cut
        rec["n_phot_sat"] = (
            float((use & satd).sum()) if star_sat is not None else np.nan
        )
        ph = m[use & ~satd]
        if len(ph) >= 15:
            X = 1 / np.cos(np.radians(90 - ph.alt.values))
            A = np.c_[np.ones(len(ph)), X]
            coef, *_ = np.linalg.lstsq(A, ph.Vmag.values - ph.m_inst.values, rcond=None)
            res = ph.Vmag.values - ph.m_inst.values - A @ coef
            rec.update(
                zp=float(coef[0]),
                k_airmass=float(-coef[1]),
                zp_scatter=float(1.4826 * np.median(np.abs(res))),
                n_phot=len(ph),
            )
        # --- healpix maps (horizon coords: theta = zenith angle, phi = az)
        pix_cat = self.hp.ang2pix(
            NSIDE, np.radians(90 - m.alt.values), np.radians(m.az.values)
        )
        n_cat = np.bincount(pix_cat, minlength=self.npix).astype(np.int16)
        n_det = np.bincount(pix_cat[m.detected.values], minlength=self.npix).astype(
            np.int16
        )
        # sky map: deproject binned pixel centres once per frame (cheap at 8x binning)
        gy, gx = (ny // BIN) * BIN, (nx // BIN) * BIN
        gb = g[:gy, :gx].reshape(ny // BIN, BIN, nx // BIN, BIN).mean(axis=(1, 3))
        by, bx = np.mgrid[: gb.shape[0], : gb.shape[1]]
        bxc, byc = (bx + 0.5) * BIN, (by + 0.5) * BIN
        balt, baz = deproject(p, bxc.ravel(), byc.ravel(), flip)
        inb = (np.hypot(bxc.ravel() - cx, byc.ravel() - cy) < 0.96 * R) & (balt > 0)
        pix_sky = self.hp.ang2pix(
            NSIDE, np.radians(90 - balt[inb]), np.radians(baz[inb])
        )
        ssum = np.bincount(pix_sky, weights=gb.ravel()[inb], minlength=self.npix)
        scnt = np.bincount(pix_sky, minlength=self.npix)
        sky_map = np.where(
            scnt > 0, ssum / np.maximum(scnt, 1) / exptime, np.nan
        ).astype(np.float32)
        zen = (balt > 80) & inb
        rec["sky_zenith_adu_s"] = (
            float(np.nanmedian(gb.ravel()[zen]) / exptime) if zen.any() else np.nan
        )
        # --- streaks: elongated connected components in a 2-sigma binary
        lab, nl = ndimage.label((hp_img > 2.5 * std) & inside)
        streaks = []
        if nl:
            idx = np.arange(1, nl + 1)
            npix = ndimage.sum(np.ones_like(lab), lab, idx)
            big = idx[npix > 60]
            for lb in big[:50]:
                ys, xs = np.where(lab == lb)
                cov = np.cov(np.c_[xs, ys].T)
                ev = np.linalg.eigvalsh(cov)
                if ev[0] > 0 and ev[1] / ev[0] > 25:
                    v = np.linalg.eigh(cov)[1][:, 1]
                    proj = (xs - xs.mean()) * v[0] + (ys - ys.mean()) * v[1]
                    a, b = proj.argmin(), proj.argmax()
                    streaks.append(
                        dict(
                            seq=seq,
                            x0=float(xs[a]),
                            y0=float(ys[a]),
                            x1=float(xs[b]),
                            y1=float(ys[b]),
                            length_px=float(np.hypot(xs[b] - xs[a], ys[b] - ys[a])),
                            npix=int(len(xs)),
                            flux=float(hp_img[ys, xs].sum()),
                        )
                    )
        rec["n_streaks"] = len(streaks)
        # --- detections table with alt/az
        if len(stars):
            dalt, daz = deproject(p, stars[:, 0], stars[:, 1], flip)
            cat = pd.DataFrame(
                dict(
                    seq=seq,
                    x=stars[:, 0],
                    y=stars[:, 1],
                    flux=stars[:, 2],
                    peak=stars[:, 3],
                    sharpness=stars[:, 4],
                    roundness=stars[:, 5],
                    snr=stars[:, 6],
                    alt=dalt,
                    az=daz,
                )
            )
        else:
            cat = pd.DataFrame(
                columns=[
                    "seq",
                    "x",
                    "y",
                    "flux",
                    "peak",
                    "sharpness",
                    "roundness",
                    "snr",
                    "alt",
                    "az",
                ]
            )
        rec.update(
            reduced=True,
            t_reduce_s=time.time() - t0,
            t_fetch_s=t_fetch,
            pipe_version=PIPE_VERSION,
        )
        img8 = np.clip(gb + black, 0, 65535).astype(
            np.uint16
        )  # keep raw ADU scale (black re-added) for lossless storage
        return (
            rec,
            cat,
            m,
            pd.DataFrame(streaks),
            dict(
                n_cat=n_cat, n_det=n_det, sky=sky_map, img8=img8, p=p.astype(np.float64)
            ),
        )


def night_ephemeris(day_obs):
    """1-min sun/moon table spanning 00:00 UTC day_obs -> 12:00 UTC next day (36 h: UTC-dated 2021-22 directories start at 00:00)."""
    from astropy.coordinates import EarthLocation, AltAz, get_body, get_sun
    from astropy.time import Time
    import astropy.units as u

    site = EarthLocation(
        lat=SITE["lat"] * u.deg, lon=SITE["lon"] * u.deg, height=SITE["height"] * u.m
    )
    t0 = Time(
        f"{str(day_obs)[:4]}-{str(day_obs)[4:6]}-{str(day_obs)[6:]}T12:00:00",
        scale="utc",
    )
    grid = t0 + np.arange(-12 * 60, 24 * 60 + 1, 1) * u.min
    aa = AltAz(obstime=grid, location=site)
    s = get_sun(grid)
    m = get_body("moon", grid, site)
    ma = m.transform_to(aa)
    return dict(
        mjd=grid.mjd,
        sun_alt=s.transform_to(aa).alt.deg,
        moon_alt=ma.alt.deg,
        moon_az=np.degrees(np.unwrap(np.radians(ma.az.deg))),
        moon_illum=(1 - np.cos(np.radians(m.separation(s).deg))) / 2,
    )


# ----------------------------------------------------------------------------- night driver
_RED = None


def _init(sol, eph=None, unit_sols=None):
    global _RED
    _RED = Reducer(sol, unit_sols)
    _RED.eph = eph


def _work(args):
    uri, seq, day_obs = args
    try:
        return _RED.reduce(uri, seq, day_obs)
    except Exception as e:
        return (
            dict(
                day_obs=day_obs,
                seq=seq,
                uri=uri,
                reduced=False,
                skip_reason="error: " + repr(e)[:200],
            ),
            None,
            None,
            None,
            None,
        )


def run_night(day_obs, workers, sol, limit=None, force=False, unit_sols=None):
    import h5py
    from concurrent.futures import ProcessPoolExecutor

    for sub in ["frames", "catalogs", "matches", "streaks", "maps", "calib/astrometry"]:
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    done = OUT / "frames" / f"{day_obs}.parquet"
    if done.exists() and not force:
        print(day_obs, "already reduced")
        return
    idx = pd.read_parquet(INDEX)
    fr = idx[(idx.day_obs == day_obs) & idx.has_cr2].sort_values("seq")
    if limit:
        fr = fr.iloc[:: max(1, len(fr) // limit)]
    jobs = [(r.cr2_uri, int(r.seq), int(day_obs)) for r in fr.itertuples()]
    t0 = time.time()
    eph = night_ephemeris(day_obs)

    def solve(jobs, unit_sols):
        with ProcessPoolExecutor(
            workers, initializer=_init, initargs=(sol, eph, unit_sols)
        ) as ex:
            return list(ex.map(_work, jobs, chunksize=4))

    # lens calibration (allsky_units.LENS_CAL): constants laid over the seeds of calibrated stints
    stints = stint_keys()
    sol = apply_lens_cal(sol, day_obs, stints)
    unit_sols = {
        k: apply_lens_cal(v, day_obs, stints) for k, v in (unit_sols or {}).items()
    }
    res = solve(jobs, unit_sols)
    # A unit with no seed of its own (first night of a new body or lens: R6 Mark III, 2026-12-12) is bootstrapped
    # frame by frame, and a frame that fails keeps its worker's running solution -- possibly the previous unit's
    # geometry, which puts the catalogue in the wrong place and reads as cloud. Seed each such unit from its
    # best-solved frame and reduce its frames again, so the whole night uses that unit's own geometry.
    unit_sols = dict(unit_sols or {})
    seeded = set(unit_sols) | {optics(sol.get("unit"))}
    new = {}
    for rec, *_, mp in res:
        u = rec.get("unit")
        if not (rec.get("reduced") and isinstance(u, str)) or optics(u) in seeded:
            continue
        if rec["ast_mode"] == "failed" or not (
            rec["ast_n"] >= 40 and rec["ast_rms_px"] < 1.5
        ):
            continue
        if optics(u) not in new or rec["ast_n"] > new[optics(u)][0]["ast_n"]:
            new[optics(u)] = (rec, mp)
    if new:
        for k, (rec, mp) in new.items():
            p = mp["p"]
            # the default seed may be another unit's: its calibration does not carry over
            base = {
                kk: v for kk, v in sol.items() if kk not in ("sensor_tilt", "lens_cal")
            }
            unit_sols[k] = dict(
                base,
                cx=float(p[0]),
                cy=float(p[1]),
                rot_vec=[float(v) for v in p[2:5]],
                f_px_per_rad=float(p[5]),
                k1=float(p[6]),
                k2=float(p[7]),
                flip=int(rec["ast_flip"]),
                disk_R_px=(
                    float(rec["disk_R"])
                    if np.isfinite(rec["disk_R"])
                    else sol["disk_R_px"]
                ),
                unit=rec["unit"],
            )
            unit_sols[k] = apply_lens_cal(unit_sols[k], day_obs, stints)
            print(
                f"{day_obs}: new unit {rec['unit']} seeded from seq {rec['seq']} "
                f"({rec['ast_n']:.0f} stars, {rec['ast_rms_px']:.2f} px); reducing its frames again",
                flush=True,
            )
        redo = [
            i
            for i, (rec, *_) in enumerate(res)
            if rec.get("reduced")
            and isinstance(rec.get("unit"), str)
            and optics(rec["unit"]) in new
        ]
        for i, r in zip(redo, solve([jobs[i] for i in redo], unit_sols)):
            res[i] = r
    recs, cats, mats, strs, maps = [], [], [], [], []
    for rec, cat, m, s, mp in res:
        recs.append(rec)
        if rec.get("reduced"):
            cats.append(cat)
            mats.append(m)
            strs.append(s)
            maps.append(mp)
    frames = pd.DataFrame(recs).sort_values("seq")
    nred = int(frames.reduced.sum())
    print(
        f"{day_obs}: {len(frames)} frames, {nred} reduced in {time.time()-t0:.0f}s ({(time.time()-t0)/max(nred,1):.2f} s/frame wall)",
        flush=True,
    )
    if nred:
        f32 = lambda df: df.astype(
            {c: "float32" for c in df.select_dtypes("float64").columns}
        )
        f32(pd.concat(cats)).to_parquet(OUT / "catalogs" / f"{day_obs}.parquet")
        f32(pd.concat(mats)).to_parquet(OUT / "matches" / f"{day_obs}.parquet")
        pd.concat(
            [s for s in strs if len(s)] or [pd.DataFrame(columns=["seq"])]
        ).to_parquet(OUT / "streaks" / f"{day_obs}.parquet")
        seqs = frames.seq[frames.reduced].values
        with h5py.File(OUT / "maps" / f"{day_obs}.h5", "w") as h:
            h.attrs.update(
                dict(
                    day_obs=day_obs,
                    nside=NSIDE,
                    coords="horizon: theta=zenith angle, phi=azimuth (N=0,E=90)",
                    bin=BIN,
                    plane="green[0::2,1::2]",
                    img_units="ADU (black level included: 2049 5D Mk IV, 2048 R6 Mark III)",
                    sky_units="ADU/s above black",
                )
            )
            h.create_dataset("seq", data=seqs)
            h.create_dataset("mjd", data=frames.mjd[frames.reduced].values)
            for k, dt in [
                ("n_cat", np.int16),
                ("n_det", np.int16),
                ("sky", np.float32),
            ]:
                h.create_dataset(
                    k,
                    data=np.stack([mp[k] for mp in maps]).astype(dt),
                    compression="gzip",
                    compression_opts=4,
                )
            # a swap night with dark frames from both bodies has two image sizes: zero-pad to the larger one
            shp = np.max([mp["img8"].shape for mp in maps], axis=0)
            img8 = np.zeros((len(maps), *shp), np.uint16)
            for j, mp in enumerate(maps):
                img8[j, : mp["img8"].shape[0], : mp["img8"].shape[1]] = mp["img8"]
            h.create_dataset(
                "img8",
                data=img8,
                compression="gzip",
                compression_opts=4,
                chunks=(1, *img8.shape[1:]),
            )
            # 8 numbers per frame, or 10 (with the sensor tilt) when a calibrated unit is in the night
            P = np.stack([mp["p"] for mp in maps])
            h.create_dataset("astrometry_p", data=P if P[:, 8:].any() else P[:, :8])
        good = frames[frames.reduced & (frames.ast_n > 100)]
        if not len(good):
            # cloudy night: no frame reaches 100 matches, but a few well-solved frames still pin the geometry
            # (2026-10-10: best frame 94 matches at 0.56 px). Without a night solution the next night is seeded
            # from an older one, which may predate a re-mount (that night's roll was 4.6 deg off the 2022 seed).
            good = frames[
                frames.reduced
                & (frames.ast_mode == "refine")
                & (frames.ast_n >= 40)
                & (frames.ast_rms_px < 0.8)
            ]
        if not len(good) and new:
            # first night of a new unit: the only other seed for the next night is the previous unit's geometry,
            # so keep this unit's solution at the running-solution standard (>= 40 stars, < 1.2 px)
            good = frames[
                frames.reduced
                & (frames.ast_mode == "refine")
                & (frames.ast_n >= 40)
                & (frames.ast_rms_px < 1.2)
                & frames.unit.map(lambda u: isinstance(u, str) and optics(u) in new)
            ]
        if len(good):
            # a swap night has two units: store the solution of the unit with the most solved frames
            good = good[good.unit == good.unit.value_counts().idxmax()]
            best = good.sort_values("ast_rms_px").iloc[0]
            i = list(seqs).index(best.seq)
            p = maps[i]["p"]
            dR = (
                float(np.nanmedian(good.disk_R))
                if np.isfinite(good.disk_R).any()
                else sol["disk_R_px"]
            )
            th = (
                np.pi / 2
            )  # derived fields, as in the bootstrap solution (until 2026-12-13 they were copied from the seed)
            tilt = _tilt(p)
            json.dump(
                dict(
                    {
                        kk: v
                        for kk, v in sol.items()
                        if kk not in ("sensor_tilt", "lens_cal")
                    },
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
                    frame=best.uri,
                    t_mid=best.t_mid,
                    n_matched=int(best.ast_n),
                    rms_px=float(best.ast_rms_px),
                    n_frames_solved=int(len(good)),
                    day_obs=int(day_obs),
                    unit=best.unit,
                ),
                open(OUT / "calib" / "astrometry" / f"{day_obs}.json.tmp", "w"),
                indent=1,
            )
            os.replace(
                OUT / "calib" / "astrometry" / f"{day_obs}.json.tmp",
                OUT / "calib" / "astrometry" / f"{day_obs}.json",
            )
    frames.to_parquet(done)


UNIT_NIGHTS = OUT / "index" / "unit_nights.parquet"  # build_unit_history.py


def _night_units():
    """day_obs -> list of camera units seen in that directory (first and last frame; both on a swap night)."""
    if not UNIT_NIGHTS.exists():
        return {}
    u = pd.read_parquet(UNIT_NIGHTS)
    out = {}
    for r in u.itertuples():
        a = unit_key(r.first_body, r.first_lens, r.first_focal)
        b = unit_key(r.last_body, r.last_lens, r.last_focal)
        out[int(r.day_obs)] = [a] if a == b else [a, b]
    return out


def load_solution(day_obs):
    """Nearest previously solved night, else the bootstrap."""
    return load_solutions(day_obs)[0]


def load_solutions(day_obs, units_by_night=None, mountings=None):
    """(default seed, {body/lens: seed}) -- each unit seen tonight is seeded from the nearest solved night of the SAME
    body + lens in the SAME mounting (any focal-length tag; the plate-scale scan absorbs the zoom).

    The same body + lens put back on the mount after another unit sits differently, so a solution from its earlier
    mounting is not a seed: 9127/0545 on 20261214, seeded from 20231117, failed every frame of a clear night (centre
    14 px off, another tilt axis, plate scale 865 against 790-824 px/rad). Such a unit gets no seed, and is solved as a
    new unit is: bootstrapped frame by frame, then seeded from its best frame (run_night). The default seed is never a
    solution of a unit seen tonight in another mounting (the reducer would take it for that unit's seed); with no
    seed of tonight's mountings it is the nearest night of any other unit, else the bootstrap.

    Solutions written before v4 carry no unit tag; their unit is the one seen on that night (single-unit nights only).
    mountings: allsky_units.mounting_keys(). Where the mounting of either night is not known (no unit history), the
    body + lens match alone decides, as before v9.
    """
    units_by_night = _night_units() if units_by_night is None else units_by_night
    mountings = mounting_keys() if mountings is None else mountings
    sols = (
        sorted((OUT / "calib" / "astrometry").glob("*.json"))
        if (OUT / "calib" / "astrometry").exists()
        else []
    )
    by_dist = sorted(sols, key=lambda f: abs(int(f.stem) - day_obs))
    tonight = {optics(u) for u in units_by_night.get(day_obs, [])}
    mount = {o: mounting_of(day_obs, o, mountings) for o in tonight}

    def same_mounting(night, o):
        m = mounting_of(night, o, mountings)
        return mount.get(o) is None or m is None or m == mount[o]

    unit_sols, default, other = {}, None, None
    for f in by_dist:
        if default is not None and all(u in unit_sols for u in tonight):
            break
        night = int(f.stem)
        seen = units_by_night.get(night, [])
        if (
            tonight
            and seen
            and (default is not None or other is not None)
            and not any(
                optics(u) in tonight
                and optics(u) not in unit_sols
                and same_mounting(night, optics(u))
                for u in seen
            )
        ):
            continue  # no seed left to take from this night: do not open it (a re-mounted unit scans every night)
        try:
            s = json.load(open(f))
        except Exception:
            continue  # another task may be mid-write
        u = s.get("unit")
        if u is None:
            u = seen[0] if len(seen) == 1 else None
        s["unit"] = u
        o = optics(u)
        if not tonight:
            default = s
            continue
        if o not in tonight:
            other = s if other is None and u is not None else other
            continue
        if not same_mounting(night, o):
            continue
        if default is None:
            default = s
        if o not in unit_sols:
            unit_sols[o] = s
    if default is None:
        default = other if other is not None else json.load(open(EPOCH_SOL))
    return default, unit_sols


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("nights", nargs="+", type=int)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument(
        "--limit",
        type=int,
        default=None,
        help="reduce only ~N evenly spaced frames (testing)",
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="re-reduce nights that already have products",
    )
    a = ap.parse_args()
    units_by_night = _night_units()
    for d in a.nights:
        try:
            sol, unit_sols = load_solutions(d, units_by_night)
            run_night(d, a.workers, sol, a.limit, a.force, unit_sols)
        except Exception:
            traceback.print_exc()
