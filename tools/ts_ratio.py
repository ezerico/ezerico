#!/usr/bin/env python3
"""ts_ratio.py — Touchstone v1 per-lane amplitude/phase correction tool.

Reads a Touchstone v1 S-parameter file, computes the ratio transform
    S_i1_new(f) = S_ref1(f) / S_i1(f)   for i = 2..N
to produce a correction descriptor file, and writes a new Touchstone file.

Usage
-----
    python3 ts_ratio.py <input> [-o OUTPUT] [--ref-port N] [--format FMT] [-v]

See `ts_ratio.py --help` for full details.
"""

__version__ = "1.0.0"

import argparse
import cmath
import hashlib
import json
import logging
import math
import os
import re
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    fmt = "%(asctime)s %(levelname)-8s %(name)s: %(message)s"
    logging.basicConfig(level=level, format=fmt, datefmt="%Y-%m-%dT%H:%M:%S")

log = logging.getLogger("ts_ratio")

# ---------------------------------------------------------------------------
# Touchstone v1 reader
# ---------------------------------------------------------------------------

def _parse_option_line(line: str):
    """Parse the # option line, return (freq_unit_hz, param_type, data_fmt, z0)."""
    parts = line.upper().split()
    freq_map = {"HZ": 1.0, "KHZ": 1e3, "MHZ": 1e6, "GHZ": 1e9}
    freq_unit = 1.0
    param_type = "S"
    data_fmt = "RI"
    z0 = 50.0
    i = 0
    while i < len(parts):
        p = parts[i]
        if p in freq_map:
            freq_unit = freq_map[p]
        elif p in ("S", "Y", "Z", "H", "G"):
            param_type = p
        elif p in ("RI", "MA", "DB"):
            data_fmt = p
        elif p == "R":
            i += 1
            z0 = float(parts[i])
        i += 1
    return freq_unit, param_type, data_fmt, z0


def read_touchstone(path: str):
    """Read a Touchstone v1 file.

    Returns
    -------
    freqs : ndarray shape (F,)  — frequency in Hz
    S     : ndarray shape (F, N, N) — complex S matrix
    opts  : dict with keys freq_unit, param_type, data_fmt, z0, n_ports
    """
    path = Path(path)
    # Infer N from extension .sNp
    m = re.search(r"\.s(\d+)p$", path.name, re.IGNORECASE)
    n_ports_hint = int(m.group(1)) if m else None

    option_line = None
    tokens = []

    with path.open() as fh:
        for raw in fh:
            # Strip inline comments
            line = raw.split("!")[0].strip()
            if not line:
                continue
            if line.startswith("#"):
                if option_line is None:
                    option_line = line[1:].strip()
                continue
            tokens.extend(line.split())

    if option_line is None:
        raise ValueError("No # option line found in Touchstone file")

    freq_unit, param_type, data_fmt, z0 = _parse_option_line(option_line)

    # Determine N from token count
    n_tok = len(tokens)
    if n_ports_hint is not None:
        N = n_ports_hint
        stride = 1 + 2 * N * N
        if n_tok % stride != 0:
            raise ValueError(
                f"Token count {n_tok} is not divisible by stride {stride} "
                f"(inferred from extension .s{N}p)"
            )
    else:
        # Try to find N
        found = False
        for N in range(1, 100):
            stride = 1 + 2 * N * N
            if n_tok % stride == 0:
                found = True
                break
        if not found:
            raise ValueError(
                f"Cannot determine port count: token count {n_tok} has no "
                "valid divisor of the form 1+2*N*N"
            )

    stride = 1 + 2 * N * N
    n_freq = n_tok // stride
    log.debug("Detected N=%d ports, F=%d frequency points", N, n_freq)

    arr = np.array(tokens, dtype=np.float64)
    arr = arr.reshape(n_freq, stride)

    freqs = arr[:, 0] * freq_unit
    raw_data = arr[:, 1:].reshape(n_freq, N, N, 2)  # (F, N, N, re/im_or_mag/ang)

    if data_fmt == "RI":
        S = raw_data[..., 0] + 1j * raw_data[..., 1]
    elif data_fmt == "MA":
        S = raw_data[..., 0] * np.exp(1j * np.deg2rad(raw_data[..., 1]))
    elif data_fmt == "DB":
        mag = 10 ** (raw_data[..., 0] / 20.0)
        S = mag * np.exp(1j * np.deg2rad(raw_data[..., 1]))
    else:
        raise ValueError(f"Unknown data format: {data_fmt}")

    opts = dict(
        freq_unit=freq_unit,
        param_type=param_type,
        data_fmt=data_fmt,
        z0=z0,
        n_ports=N,
    )
    return freqs, S, opts


# ---------------------------------------------------------------------------
# Touchstone v1 writer
# ---------------------------------------------------------------------------

def write_touchstone(path: str, freqs, S, z0: float, header_comments: list,
                     out_fmt: str = "RI") -> None:
    """Write a Touchstone v1 file.

    Parameters
    ----------
    path            : output file path
    freqs           : shape (F,) in Hz
    S               : shape (F, N, N) complex
    z0              : reference impedance
    header_comments : list of strings (without leading '!')
    out_fmt         : 'RI', 'MA', or 'DB'
    """
    F, N, _ = S.shape
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w") as fh:
        for c in header_comments:
            fh.write(f"! {c}\n")
        fh.write(f"# Hz S {out_fmt} R {z0:.6f}\n")

        for fi in range(F):
            freq = freqs[fi]
            fh.write(f" {freq:.10e}")
            col = 0
            for row in range(N):
                for c in range(N):
                    v = S[fi, row, c]
                    if out_fmt == "RI":
                        a, b = v.real, v.imag
                    elif out_fmt == "MA":
                        a, b = abs(v), math.degrees(cmath.phase(v))
                    elif out_fmt == "DB":
                        mag = abs(v)
                        a = 20 * math.log10(mag) if mag > 0 else -400.0
                        b = math.degrees(cmath.phase(v))
                    fh.write(f"  % .10e  % .10e" % (a, b))
                    col += 1
                    if col % 4 == 0 and not (row == N - 1 and c == N - 1):
                        fh.write("\n ")
            fh.write("\n")

    log.info("Wrote %s (%d ports, %d frequencies)", path, N, F)


# ---------------------------------------------------------------------------
# Core transform
# ---------------------------------------------------------------------------

NEAR_ZERO = 1e-12


def compute_ratio(S, ref_port: int = 2):
    """Compute the ratio correction matrix.

    S_i1_new(f) = S[ref_port-1, 0](f) / S[i-1, 0](f)   for i in 2..N
    All other entries = 0+0j.
    """
    F, N, _ = S.shape
    ref_idx = ref_port - 1  # 0-based

    S_new = np.zeros((F, N, N), dtype=complex)

    for i in range(1, N):  # ports 2..N (0-based: 1..N-1)
        s_ref = S[:, ref_idx, 0]   # S[ref,1] at all freqs
        s_i1 = S[:, i, 0]          # S[i+1,1] at all freqs

        mag_i1 = np.abs(s_i1)
        small_mask = mag_i1 < NEAR_ZERO
        if np.any(small_mask):
            bad_freqs = np.where(small_mask)[0]
            for fi in bad_freqs:
                warnings.warn(
                    f"Near-zero |S{i+1}1| = {mag_i1[fi]:.3e} at index {fi}; clamping"
                )
                log.warning(
                    "Near-zero |S%d1| = %.3e at freq index %d; clamping to %g",
                    i + 1, mag_i1[fi], fi, NEAR_ZERO,
                )
            s_i1 = np.where(small_mask, NEAR_ZERO, s_i1)

        ratio = s_ref / s_i1
        S_new[:, i, 0] = ratio

    return S_new


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------

def _safe_db(x):
    """20*log10(|x|), guarded."""
    m = np.abs(x)
    with np.errstate(divide="ignore"):
        return np.where(m > 0, 20 * np.log10(m), -400.0)


def lane_stats(S, S_new, N):
    """Compute per-lane statistics, return a dict."""
    stats = {}
    for i in range(1, N):
        orig_db = _safe_db(S[:, i, 0])
        corr_db = _safe_db(S_new[:, i, 0])
        lane_key = f"S{i+1}1"
        stats[lane_key] = {
            "orig_db_min": float(np.min(orig_db)),
            "orig_db_max": float(np.max(orig_db)),
            "orig_db_ripple": float(np.max(orig_db) - np.min(orig_db)),
            "corr_db_min": float(np.min(corr_db)),
            "corr_db_max": float(np.max(corr_db)),
        }
        log.info(
            "Lane %s: orig dB [%.4f, %.4f] ripple=%.4f dB | corr dB [%.4f, %.4f]",
            lane_key,
            stats[lane_key]["orig_db_min"], stats[lane_key]["orig_db_max"],
            stats[lane_key]["orig_db_ripple"],
            stats[lane_key]["corr_db_min"], stats[lane_key]["corr_db_max"],
        )
    return stats


def passivity_check(S_new, N):
    """Return (max_corr_db, is_passive)."""
    all_mag = [np.abs(S_new[:, i, 0]) for i in range(1, N)]
    max_mag = float(np.max([np.max(m) for m in all_mag]))
    max_corr_db = 20 * math.log10(max_mag) if max_mag > 0 else -400.0
    is_passive = max_corr_db <= 0.0
    if not is_passive:
        log.warning(
            "PASSIVITY: max correction = %.4f dB > 0 dB — NOT PASSIVE (correction "
            "descriptor only; not a physical network)",
            max_corr_db,
        )
    else:
        log.info("PASSIVITY: max correction = %.4f dB (passive)", max_corr_db)
    return max_corr_db, is_passive


def verification(S, S_new, N):
    """Verify S_orig * S_new ≈ S_ref for all lanes. Returns worst spread in dB."""
    products = []
    for i in range(1, N):
        prod = S[:, i, 0] * S_new[:, i, 0]
        products.append(prod)
    # All products should be identical (= S_ref1); check lane-to-lane spread
    # at each frequency point
    products = np.array(products)  # (N-1, F)
    mags_db = _safe_db(products)   # (N-1, F)
    spread_per_freq = np.max(mags_db, axis=0) - np.min(mags_db, axis=0)  # (F,)
    spread_db = float(np.max(spread_per_freq))
    log.info("Verification: worst lane-to-lane magnitude spread = %.4e dB", spread_db)
    if spread_db > 1e-9:
        log.warning("Verification spread %.4e dB exceeds 1e-9 threshold", spread_db)
    return spread_db


# ---------------------------------------------------------------------------
# SHA-256 helper
# ---------------------------------------------------------------------------

def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser():
    p = argparse.ArgumentParser(
        description="Compute per-lane Touchstone correction descriptor."
    )
    p.add_argument("input", help="Input Touchstone v1 file (e.g. save.txt)")
    p.add_argument("-o", "--output", default=None,
                   help="Output correction file (default: <input>_corr.s<N>p)")
    p.add_argument("--ref-port", type=int, default=2,
                   help="Reference port index (1-based, default 2)")
    p.add_argument("--format", dest="fmt", choices=["RI", "MA", "DB"], default="RI",
                   help="Output data format (default RI)")
    p.add_argument("-v", "--verbose", action="store_true",
                   help="Enable DEBUG logging")
    p.add_argument("--version", action="version", version=f"ts_ratio {__version__}")
    return p


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    _setup_logging(args.verbose)
    log.info("ts_ratio v%s", __version__)

    in_path = args.input
    in_sha = sha256_file(in_path)
    log.info("Input: %s  SHA-256: %s", in_path, in_sha)

    freqs, S, opts = read_touchstone(in_path)
    N = opts["n_ports"]
    log.info("Read %d ports, %d frequencies, z0=%.1f Ω, fmt=%s",
             N, len(freqs), opts["z0"], opts["data_fmt"])

    if args.ref_port < 2 or args.ref_port > N:
        parser.error(f"--ref-port must be in [2, {N}]; got {args.ref_port}")

    # Compute ratio
    S_new = compute_ratio(S, ref_port=args.ref_port)

    # Stats
    stats = lane_stats(S, S_new, N)
    max_corr_db, is_passive = passivity_check(S_new, N)
    spread_db = verification(S, S_new, N)

    stats["max_correction_db"] = max_corr_db
    stats["passive"] = is_passive
    stats["verification_spread_db"] = spread_db

    # Output path
    if args.output is None:
        stem = Path(in_path).stem
        out_path = str(Path(in_path).parent / f"{stem}_corr.s{N}p")
    else:
        out_path = args.output

    # Build header
    utc_now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    not_passive_line = "! WARNING: NOT PASSIVE" if not is_passive else ""
    header = [
        f"Touchstone correction descriptor — generated by ts_ratio v{__version__}",
        f"Source: {in_path}  SHA-256: {in_sha}",
        f"Transform: S_i1_new(f) = S{args.ref_port}1(f) / S_i1(f)  for i=2..{N}",
        f"Reference port: {args.ref_port}",
        f"Max correction: {max_corr_db:.4f} dB",
        "This is a correction descriptor, not a physical network.",
        "Not reciprocal; generally non-causal; do not use as a DUT model.",
        f"Generated: {utc_now}",
    ]
    if not is_passive:
        header.append("WARNING: NOT PASSIVE — max correction exceeds 0 dB")

    write_touchstone(out_path, freqs, S_new, opts["z0"], header, out_fmt=args.fmt)

    # Sidecar JSON
    meta_path = out_path + ".meta.json"
    meta = {
        "tool": "ts_ratio",
        "version": __version__,
        "timestamp_utc": utc_now,
        "python_version": sys.version,
        "numpy_version": np.__version__,
        "input_path": in_path,
        "input_sha256": in_sha,
        "cli_options": {
            "ref_port": args.ref_port,
            "format": args.fmt,
            "output": out_path,
        },
        "per_lane_stats": stats,
    }
    with open(meta_path, "w") as fh:
        json.dump(meta, fh, indent=2)
    log.info("Wrote metadata sidecar: %s", meta_path)

    log.info("Done. Output: %s", out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
