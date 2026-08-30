"""Tests for ts_ratio.py"""
import cmath
import io
import math
import tempfile
import textwrap
from pathlib import Path

import numpy as np
import pytest

# Make sure tools/ is importable
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "tools"))

from ts_ratio import (
    read_touchstone,
    write_touchstone,
    compute_ratio,
    verification,
    passivity_check,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_s3p(freqs, S, fmt="RI", z0=50.0) -> str:
    """Write a 3-port Touchstone to a temp file, return path."""
    tmp = tempfile.NamedTemporaryFile(suffix=".s3p", delete=False, mode="w")
    tmp_path = tmp.name
    with open(tmp_path, "w") as fh:
        fh.write("! synthetic 3-port test\n")
        fh.write(f"# Hz S {fmt} R {z0}\n")
        N = S.shape[1]
        for fi, freq in enumerate(freqs):
            fh.write(f" {freq:.6e}")
            for row in range(N):
                for col in range(N):
                    v = S[fi, row, col]
                    if fmt == "RI":
                        fh.write(f"  {v.real:.10e}  {v.imag:.10e}")
                    elif fmt == "MA":
                        fh.write(f"  {abs(v):.10e}  {math.degrees(cmath.phase(v)):.10e}")
                    elif fmt == "DB":
                        mag = abs(v)
                        db = 20 * math.log10(mag) if mag > 0 else -400.0
                        fh.write(f"  {db:.10e}  {math.degrees(cmath.phase(v)):.10e}")
            fh.write("\n")
    return tmp_path


# ---------------------------------------------------------------------------
# Round-trip tests
# ---------------------------------------------------------------------------

def test_roundtrip_ri():
    freqs = np.array([1e9, 2e9, 3e9])
    N = 3
    rng = np.random.default_rng(42)
    S_orig = rng.standard_normal((3, N, N)) + 1j * rng.standard_normal((3, N, N))
    S_orig *= 0.3  # keep passive

    tmp_in = _make_s3p(freqs, S_orig)
    f_out, S_out, opts = read_touchstone(tmp_in)

    assert np.allclose(f_out, freqs, rtol=1e-10)
    assert np.allclose(S_out, S_orig, atol=1e-12)
    Path(tmp_in).unlink(missing_ok=True)


def test_roundtrip_write_read():
    """write_touchstone then read_touchstone preserves data."""
    freqs = np.array([1e9, 2e9])
    N = 3
    rng = np.random.default_rng(7)
    S_orig = rng.standard_normal((2, N, N)) + 1j * rng.standard_normal((2, N, N))
    S_orig *= 0.4

    with tempfile.NamedTemporaryFile(suffix=".s3p", delete=False) as tf:
        tmp_path = tf.name

    write_touchstone(tmp_path, freqs, S_orig, z0=50.0, header_comments=["test"], out_fmt="RI")
    f2, S2, opts = read_touchstone(tmp_path)

    assert np.allclose(f2, freqs, rtol=1e-12)
    assert np.allclose(S2, S_orig, atol=1e-12)
    Path(tmp_path).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Parser robustness: wrapped lines, tabs, inline comments
# ---------------------------------------------------------------------------

WRAPPED_S3P = textwrap.dedent("""\
    ! wrapped-line test
    ! another comment
    # Hz S RI R 50
    ! inline comment at top
    1.0e9\t 0.1  0.0   0.2  0.0   0.3  0.0  ! row 0 (S11 S12 S13)
       0.2  0.0  ! S21 re/im
       -0.8 0.0   0.4  0.0  ! S22 S23
       0.3  0.0  -0.7  0.0  -0.9  0.0  ! S31 S32 S33
    2.0e9   0.15 0.0   0.25 0.0   0.35 0.0
      0.25 0.0  -0.85 0.0   0.45 0.0
      0.35 0.0  -0.75 0.0  -0.65 0.0
""")

INLINE_S3P = textwrap.dedent("""\
    # Hz S RI R 50
    1.0e9  0.1 0.0  0.2 0.0  0.3 0.0  0.2 0.0  -0.8 0.0  0.4 0.0  0.3 0.0  -0.7 0.0  -0.9 0.0
    2.0e9  0.15 0.0  0.25 0.0  0.35 0.0  0.25 0.0  -0.85 0.0  0.45 0.0  0.35 0.0  -0.75 0.0  -0.65 0.0
""")


def _write_temp(content: str, suffix: str = ".s3p") -> str:
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False, mode="w") as tf:
        tf.write(content)
        return tf.name


def test_parser_wrapped_vs_inline():
    """Wrapped / tabbed / inline-commented version parses identically to single-line."""
    p_w = _write_temp(WRAPPED_S3P)
    p_i = _write_temp(INLINE_S3P)
    try:
        f_w, S_w, _ = read_touchstone(p_w)
        f_i, S_i, _ = read_touchstone(p_i)
        assert np.allclose(f_w, f_i)
        assert np.allclose(S_w, S_i)
    finally:
        Path(p_w).unlink(missing_ok=True)
        Path(p_i).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Transform correctness
# ---------------------------------------------------------------------------

def test_transform_s21_is_one():
    """After ratio transform, S21_new == 1+0j at every frequency."""
    freqs = np.array([1e9, 2e9, 3e9, 4e9])
    N = 4
    rng = np.random.default_rng(99)
    S = rng.standard_normal((4, N, N)) + 1j * rng.standard_normal((4, N, N))
    S *= 0.3

    S_new = compute_ratio(S, ref_port=2)
    assert np.allclose(S_new[:, 1, 0], 1.0 + 0j, atol=1e-14), (
        f"S21_new not 1+0j: {S_new[:, 1, 0]}"
    )


def test_transform_product():
    """S_i1_orig * S_i1_new == S_ref1 (S21) for all lanes i >= 3."""
    freqs = np.array([1e9, 2e9, 3e9])
    N = 4
    rng = np.random.default_rng(13)
    S = rng.standard_normal((3, N, N)) + 1j * rng.standard_normal((3, N, N))
    S *= 0.3

    S_new = compute_ratio(S, ref_port=2)
    s_ref = S[:, 1, 0]  # S21_orig

    for i in range(2, N):  # S31, S41, ...
        product = S[:, i, 0] * S_new[:, i, 0]
        assert np.allclose(product, s_ref, atol=1e-12), (
            f"S{i+1}1_orig * S{i+1}1_new != S21_orig, max_err={np.max(np.abs(product - s_ref))}"
        )


def test_zeros_outside_first_column():
    """All entries outside column 0 of S_new are exactly zero."""
    freqs = np.array([1e9, 2e9])
    N = 3
    rng = np.random.default_rng(5)
    S = rng.standard_normal((2, N, N)) + 1j * rng.standard_normal((2, N, N))
    S *= 0.3

    S_new = compute_ratio(S, ref_port=2)
    assert np.all(S_new[:, :, 1:] == 0), "Non-zero entries found outside column 0"
    assert np.all(S_new[:, 0, 0] == 0), "S11_new is not zero"


# ---------------------------------------------------------------------------
# Malformed input
# ---------------------------------------------------------------------------

TRUNCATED_S3P = textwrap.dedent("""\
    # Hz S RI R 50
    1.0e9  0.1 0.0  0.2 0.0  0.3 0.0  0.2 0.0
""")
# Correct 3-port stride = 1+2*9 = 19 tokens per freq; this has only 9.


def test_malformed_raises_valueerror():
    """Truncated token stream raises ValueError."""
    p = _write_temp(TRUNCATED_S3P)
    try:
        with pytest.raises(ValueError, match="[Tt]oken"):
            read_touchstone(p)
    finally:
        Path(p).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Passivity check
# ---------------------------------------------------------------------------

def test_passivity_check_passive():
    N = 3
    S_new = np.zeros((2, N, N), dtype=complex)
    S_new[:, 1, 0] = 0.5 + 0j  # |S| < 1 => passive
    S_new[:, 2, 0] = 0.3 + 0.1j
    max_db, passive = passivity_check(S_new, N)
    assert passive, f"Expected passive, got max_db={max_db}"


def test_passivity_check_not_passive():
    N = 3
    S_new = np.zeros((2, N, N), dtype=complex)
    S_new[:, 1, 0] = 2.0 + 0j  # |S| > 1 => not passive
    S_new[:, 2, 0] = 0.9 + 0j
    max_db, passive = passivity_check(S_new, N)
    assert not passive, f"Expected not passive, got max_db={max_db}"
    assert max_db > 0.0
