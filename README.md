# Finite-Depth Corrections, Variational Plane Shifts, and Restricted-Strip Spectrum for Ising Wilson Sheets

[Paper PDF](tex/main.pdf)

**Zenodo Preprint:** DOI [10.5281/zenodo.25637924](https://doi.org/10.5281/zenodo.25637924) — [Zenodo Record 25637924](https://zenodo.org/record/25637924)

**Author:** Yitzchak Shmalo (Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem; work done while in research partnership with Axia / BRAG Research Partnership)

## Overview

This repository contains the complete LaTeX source, compiled PDF, 6 pure-black-text vector PDF figures, primary benchmark datasets, and independent exact-rational & `python-flint` ARB verification script for:

> **Finite-depth corrections, variational plane shifts, and restricted-strip spectrum for Ising Wilson sheets**

### Main Mathematical Results

1. **Stratified Sixth-Order & Transverse-Circuit Bounds (Theorems 1.1–1.6):** Two-sided degree-six bounds on $\log(W/\prod_R r_x)$ in every dimension $d \ge 3$ with explicit $O(At^8)$ error and no inverse power of $\min_R r_x$; all-coupling compatible-patch lower bound; explicit area-law bases $(2d-3)\tanh\beta$ and $t/h_{\mathrm{a}}$; and transverse-circuit decoding extending $d=3$ control to $t < 1/36$.
2. **Eighth-Order Slabs & Noncommutativity Crossover (Theorem 1.7):** Complete degree-eight slab polynomial $Q(d_0)$ to uniform $O(At^{10})$ error whenever both depths $\ge 2$ or total depth $\le 3$ (recovering $-10t^8$ in bulk), and proof that the Taylor and area limits fail to commute in asymmetric slabs ($\min(a_{\mathrm{d}},c_{\mathrm{d}})=1$, $H_{\mathrm{d}}\ge 4$) across $mn t^8 \sim 2(m+n)\log(1/t)$.
3. **Weighted Variational Min-Cut Law & Sharp Error Order (Theorem 1.8):** Under arbitrary height-independent spatial disorder, a finite $s$-$t$ min-cut problem (requiring exterior cells) determines $L - Q(1)$ uniformly to optimal error order $At^8/\log(1/t)$, proved sharp by an exterior-detour counterexample and a staircase boundary-entropy floor $\ge (\log 2)/16$.
4. **Solvable Zero-Side Grid & Restricted Periodic-Strip Fifth-Order Spectrum (Theorem 1.9, Proposition 1.10):** Exact $16$-term logistic crossover profile $\log(1+e^v)$ on the four-layer periodic grid, and exact fifth-order spectral asymptotics $g_W = -\frac{1}{2}t^4 + \cos(\pi/(W+1))t^5 + O_W(t^6)$ of the symmetric $2W\times 2W$ two-row transfer matrix $K_{ab}$ on the $W$-pair periodic strip.
5. **Primary-Source Lattice & Hardware Benchmarks (Section 7):** Rigorous integer Collatz–Wielandt Perron–Frobenius infinite-tube upper bounds (up to $4\times\infty\times 4$, $65{,}536$ states, resolving the $(1,3)$ vs.\ $(2,2)$ plane gap) confronted against Caselle–Panero–Provero (`hep-lat/0205008v1`) and Hasenbusch–Pinn (`hep-lat/9209013v1`), $\mathrm{SU}(3)$ reflection ceilings against Athenodorou–Teper (`2007.06422v2`), and exact rational checkerboard certification of $0.01547791738 < \delta_* < 0.01547791740$ on the $31$-qubit Sycamore toric-code star grid (`2104.01180v1`, Fig. 1A).

## Requirements & Reproducibility

Python 3.10+ with `numpy`, `scipy`, `matplotlib`, and `python-flint`:

```bash
python code/verify_and_plot.py
cd tex
pdflatex main.tex
pdflatex main.tex
pdflatex main.tex
```

## Funding & Acknowledgements

The research presented in this paper was supported by the European Research Council (ERC) under the European Union's Horizon Europe research and innovation program (grant agreement No. 101041711). It was also supported by the Simons Foundation as part of the Collaboration on the Mathematical and Scientific Foundations of Deep Learning, by Convex Nexus Capital, by the Israel Science Foundation (grant number 2258/19 and ISF Grant 4101/25), and by Axia through the BRAG Research Partnership. Computational resources were provided in part by Google Cloud through its education credits program (credit 530550103). This work was carried out within the Math Brain program (`yspennstate/math-brain-public`) and the Brain framework (`yspennstate/brain-framework-public`).
