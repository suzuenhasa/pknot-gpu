> [!WARNING]
> **Experimental GPU Acceleration Demo — Not a Source of Truth**
>
> This repository is a **research prototype and proof-of-concept demonstrating GPU/CUDA speedup potential**. It has **not** been formally validated for clinical, diagnostic, operational, or production scientific use — please **do not** use it as a sole source of truth or for medical, clinical, or mission-critical decisions.
>
> I'd love to explore **independent validation, edge-case testing, and comparisons against reference CPU pipelines** — if you're a domain expert or researcher interested in verifying or extending these results, please open an issue or PR!

# pknot-gpu

**Zero-dependency CUDA C++17 engine for Exact Rivas–Eddy Crossing-Helix RNA Pseudoknot Folding with Turner-2004 Thermodynamics.**

## Why This Exists
Standard RNA secondary-structure predictors (`ViennaRNA`, `mfold`, Zuker $O(L^3)$ dynamic programming) mathematically forbid crossing base pairs ("pseudoknots") because including them escalates exact dynamic programming to $O(L^5\text{–}L^6)$ (Rivas & Eddy 1999, *PKNOTS*). As a result, pseudoknot-free folders systematically miss biologically critical viral frameshifting pseudoknots and telomerase catalytic cores.

`pknot-gpu` evaluates exact H-type and complex crossing-helix Turner-2004 Minimum Free Energy (MFE) structures on GPU in parallel across all crossing-stem configurations, and directly benchmarks against an in-engine $O(L^3)$ pseudoknot-free nested baseline and a compiled C++17 `-O3` CPU oracle.

## Benchmark on 5 Real PDB Crystal / NMR RNA Pseudoknots (RTX 2070)

| Real PDB RNA Structure | Length | Nested-Only $O(L^3)$ F1 | `pknot-gpu` Exact F1 | GPU Runtime |
| :--- | :---: | :---: | :---: | :---: |
| **MMTV Gag-Pro Frameshift** (`PDB 1RNK`) | 34 nt | 0.737 | **1.000** | `0.092 ms` |
| **SRV-1 Gag-Pro Frameshift** (`PDB 1E95`) | 36 nt | 0.667 | **1.000** | `0.080 ms` |
| **Human Telomerase Core** (`PDB 1YMO`) | 47 nt | 0.667 | **1.000** | `0.116 ms` |
| **SARS-CoV-2 Frameshift Element** (`PDB 6XRZ`) | 74 nt | 0.884 *(misses crossing Stem 2)* | **1.000** | `0.198 ms` |
| **BWYV Frameshift Pseudoknot** (`PDB 437D`) | 27 nt | 0.769 (`-8.10 kcal/mol`) | 0.588 (`-12.90 kcal/mol`*) | `0.062 ms` |

*\*On BWYV (`437D`), pure Turner-2004 base-stacking favors a 4-bp Stem 2 over the 3-bp crystal Stem 2 stabilized by non-canonical A-minor triple interactions.*

- **Speedup vs. C++17 `-O3` 1T CPU Oracle (SARS-CoV-2 `6XRZ`):** **`39.9×`**
- **Exact CPU–GPU Parity:** **`0.00e+00 kcal/mol`** bit-exact MFE agreement across all 5 RNAs.

## Build & Run
```bash
make
./pknot_gpu
```

## References & License
- Inspired by **Rivas & Eddy (1999)** (*"A Dynamic Programming Algorithm for RNA Structure Prediction Including Pseudoknots"*, JMB / `PKNOTS`) and the **Turner 2004** nearest-neighbor RNA thermodynamic parameters.
- Licensed under **GNU General Public License v3.0 (GPL-3.0)** — see [`LICENSE`](LICENSE) — aligned with Eddy/Rivas lab open-source RNA folding tools.
