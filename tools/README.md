# tools/ts_ratio.py — Touchstone Ratio Correction Tool

Computes a **per-lane amplitude/phase correction descriptor** from a Touchstone v1 S-parameter file.

## What it does

Given an N-port Touchstone file where port 1 is a single input and ports 2..N are outputs with different frequency-dependent amplitude/phase profiles, `ts_ratio.py` generates a correction file encoding:

```
S_i1_new(f) = S_ref1(f) / S_i1(f)   for i = 2..N
```

Multiplying each lane's S-parameter by the corresponding correction factor equalises all lanes to the reference lane (default: port 2 / lane `S21`).

> **Passivity caveat:** The output is a *correction descriptor*, not a physical network. It is generally not passive, not reciprocal, and non-causal. Do **not** use it as a DUT model in simulation.

## Usage

```bash
python3 tools/ts_ratio.py save.txt -o out/save_corr.s9p -v
```

### Options

| Flag | Default | Description |
|---|---|---|
| `<input>` | — | Input Touchstone v1 file |
| `-o / --output` | `<stem>_corr.s<N>p` | Output file path |
| `--ref-port N` | `2` | Reference lane (1-based port index) |
| `--format {RI,MA,DB}` | `RI` | Output data format |
| `-v / --verbose` | off | Enable DEBUG logging |
| `--version` | — | Print version and exit |

## Per-lane results from `save.txt`

Input: 9-port, 239 frequency points, 1 GHz – 120.5 GHz in 500 MHz steps.  
Reference: `S21` (port 2).

| Lane | Orig dB min | Orig dB max | Ripple (dB) | Corr dB min | Corr dB max |
|------|------------|------------|-------------|-------------|-------------|
| S21  | −13.06     | −5.11      | 7.95        | ~0.0        | ~0.0        |
| S31  | −13.06     | −5.53      | 7.53        | 0.00        | 0.42        |
| S41  | −13.69     | −11.39     | 2.31        | 0.63        | 6.94        |
| S51  | −13.70     | −11.73     | 1.97        | 0.64        | 7.33        |
| S61  | −19.89     | −14.27     | 5.63        | 1.21        | 14.78       |
| S71  | −20.23     | −14.27     | 5.96        | 1.21        | 15.12       |
| S81  | −28.11     | −14.65     | 13.46       | 1.59        | 23.00       |
| S91  | −28.19     | −14.65     | 13.53       | 1.59        | 23.08       |

**Max correction: 23.08 dB — NOT PASSIVE** (S91 at its lowest-magnitude frequency).  
Verification spread (lane-to-lane product consistency): ~7.1 × 10⁻¹⁵ dB (well within 1 × 10⁻⁹ dB threshold).

## Output files

| File | Description |
|---|---|
| `out/save_corr.s9p` | Correction Touchstone (9-port, RI format) |
| `out/save_corr.s9p.meta.json` | Run metadata sidecar (JSON) |

## Dependencies

- Python ≥ 3.9
- NumPy (see `requirements.txt`)

No network access or external secrets required.
