# Exotic Options Pricing: Monte Carlo, Deep-PPDE & PDGM

A quantitative finance study benchmarking closed-form analytical solutions against three numerical pricing methods—**Monte Carlo Simulation**, **Deep Path-Dependent PDEs (Deep-PPDE)**, and the **Path-Dependent Deep Galerkin Method (PDGM)**—across 10 path-dependent exotic options.

## Options Priced

* **Lookback Options (Fixed Strike):** Call, Put
* **Barrier Calls:** Down-and-Out, Down-and-In, Up-and-Out, Up-and-In
* **Barrier Puts:** Down-and-Out, Down-and-In, Up-and-Out, Up-and-In

## Methodology & Highlights

1. **Monte Carlo Simulation (`monte_carlo/`):**
   * Implements Geometric Brownian Motion path generation using **200,000 paths**, **1,000 daily time steps**, and **antithetic variates** for variance reduction.
   * Validates Black–Scholes vanilla prices (errors within ±0.002), put–call parity, and barrier in–out parity, while quantifying discrete-vs-continuous barrier monitoring bias.
2. **Deep Path-Dependent PDEs (`deep_ppde/`):**
   * Extends the PyTorch LSTM + path-signature BSDE framework (`msabvid/Deep-PPDE`) from lookback puts to lookback calls and all 8 barrier option variants via a custom `BarrierOption` payoff class in `lib/options.py`.
3. **Path-Dependent Deep Galerkin Method (`pdgm/`):**
   * Migrates the original TensorFlow 1 PDGM architecture (`zhaoyu-zhang/PDGM-Geometric_Asian`) to **TensorFlow 2**, and adapts the network and terminal/boundary conditions to price fixed-strike lookback and barrier options across dedicated notebooks.

## Repository Structure

```text
exotic-options-pricing/
├── monte_carlo/
│   └── part_a_monte_carlo.ipynb          # Closed-form benchmarks & antithetic Monte Carlo simulation
├── deep_ppde/
│   ├── ppde_BlackScholes_lookback.py     # Training & evaluation script (lookback & barrier options)
│   ├── lib/                              # BSDE solver, LSTM/signature modules, and extended option payoffs
│   └── LICENSE                           # Upstream repository license
├── pdgm/
│   ├── PDGM_geometric_asian_tf_v2.ipynb  # TensorFlow 2 baseline migration
│   ├── PDGM_Lookback Call (Fixed).ipynb  # Fixed-strike lookback call
│   ├── PDGM_Lookback Put (Fixed).ipynb   # Fixed-strike lookback put
│   └── PDGM_Barrier_*.ipynb              # 8 barrier option notebooks (Call/Put × Up/Down × In/Out)
└── README.md
```

## Tech Stack

* **Languages & Notebooks:** Python, Jupyter / Google Colab
* **Numerical & Scientific Computing:** NumPy, SciPy, Matplotlib
* **Deep Learning:** PyTorch (Deep-PPDE), TensorFlow 2 / Keras (PDGM)

## Quick Start

* **Monte Carlo & PDGM Notebooks:** Open any `.ipynb` file in `monte_carlo/` or `pdgm/` using Jupyter Lab or Google Colab (GPU runtime recommended for PDGM notebooks).
* **Deep-PPDE Script:**
  ```bash
  cd deep_ppde
  python ppde_BlackScholes_lookback.py --method bsde --max_updates 5000 --batch_size 500
  ```
  To switch between lookback and barrier option types (e.g., `down`/`up`, `in`/`out`, `call`/`put`), update the option instantiation in `ppde_BlackScholes_lookback.py`.

## References & Attribution

This project builds on and extends the following research papers and open-source implementations:

1. M. Sabate-Vidales, D. Šiška, and L. Szpruch, *"Solving path dependent PDEs with LSTM networks and path signatures,"* arXiv:2011.10630 (2020). Codebase: [msabvid/Deep-PPDE](https://github.com/msabvid/Deep-PPDE/).
2. Y. F. Saporito and Z. Zhang, *"Path-dependent deep Galerkin method: a neural network approach to solve path-dependent partial differential equations,"* SIAM Journal on Financial Mathematics, 12(3):912–940 (2021). Codebase: [zhaoyu-zhang/PDGM-Geometric_Asian](https://github.com/zhaoyu-zhang/PDGM-Geometric_Asian).
