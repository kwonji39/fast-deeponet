# FAST-DeepONet

Code for **"FAST-DeepONet: Factor-Augmented Branch Representations for High-Dimensional PDE Inputs in the Small-Sample Regime"** (Kwon, Kim, Lin).

A DeepONet branch reads a PDE input at a fixed sensor layout, so refining the discretization produces thousands of strongly dependent covariates while the number of affordable solves stays in the tens. FAST-DeepONet replaces the raw branch input with two paths: a **fixed spectral path** estimated from the training inputs, and a **learned projection of the orthogonal residual** regularized by a directional penalty on the row-normalized effective map. The trunk and the output construction are unchanged.

---

## What is here

```
fastnn/                      the library the reported fits import
  spectral_preprocessing_v2.py   uncentered thin SVD, numerical-rank safeguard, dp/rs matrices
  fast_pde_deeponet_effmap.py    effective residual map G, exact row normalization, clipped penalty
  fast_pde_deeponet_estimator.py FAST-DeepONet training loop
  fast_deeponet_estimator.py     shared estimator base
  plain_pde_deeponet_estimator.py plain DeepONet baseline
  models/                        network definitions
  data/                          operator-sample loading, sensor subsampling

data_generators/
  nse.py                         incompressible Navier-Stokes solver (pseudo-spectral, 2/3 dealiasing)
  generate_nse_data.py           Navier-Stokes benchmark streams
  gen_designed_benchmarks.py     Darcy and terminal-wave benchmarks (seeds 33 and 44)

scripts/
  run_nse.py                     one Navier-Stokes fit
  run_darcy_wave.py              one Darcy or terminal-wave fit

experiments/
  run_pn_sweep.py                sensor-resolution and sample-size sweep (Appendix K)
  sweep_worker.py                one sweep cell, with sensor subsampling
  generate_sweep_bank.py         fresh training banks for the sweep
  run_controls.py                random-basis and parameter-matched controls (Appendix C)
  control_worker.py              one control fit
  measure_scatterer_visibility.py  how many scatterers each sensor grid can see

figures/
  make_training_curves.py        Appendix I
  make_pn_sweep.py               Figure 5 and Table K.1
```

Paths resolve against the repository root. Set `NSE_DATA_ROOT` and `PYTHON` to override the data location and the interpreter.

---

## Install

```bash
git clone https://github.com/kwonji39/fast-deeponet.git
cd fast-deeponet
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

CPU is enough. Every reported fit was trained on CPU; one fit takes roughly 40 to 110 seconds at 300 epochs.

---

## Reproducing the paper

### 1. Generate the benchmarks

```bash
python data_generators/generate_nse_data.py            # Navier-Stokes
python data_generators/gen_designed_benchmarks.py      # Darcy and terminal wave
```

The designed benchmarks are one deterministic stream per case, seeded 33 for Darcy and 44 for wave. The ten candidate disk sites are drawn once at the start of each stream, so every split of a benchmark shares its sites.

### 2. Table 2, the main comparison

Five paired model seeds per benchmark. `--model plain` and `--model fast` differ only in the branch representation.

```bash
# Navier-Stokes, p = 8193, n = 60
for SEED in 64000000 64000001 64000002 64000003 64000004; do
  for MODEL in plain fast; do
    python scripts/run_nse.py --model $MODEL --seed $SEED \
      --stage dynamic --evaluation final --train_fields 60 --train_subset_seed 20260716 \
      --separate_scalar --target_mode increment --fourier_only --periodic_grid \
      --epochs 300 --batch_size 2048 --train_points 8192 --tune_points 4096 \
      --schedule_seed 20260715 --trunk_width 128 --latent_dim 128 --fourier_order 4 \
      $( [ $MODEL = fast ] && echo "--fast_lambda 0.01 --factor_scale_multiplier 1.0" )
  done
done

# Darcy, p = 4096, n = 60
for SEED in 50000000 50000001 50000002 50000003 50000004; do
  for MODEL in plain fast; do
    python scripts/run_darcy_wave.py --case darcy --model $MODEL --seed $SEED \
      --evaluation accuracy_v2 --target_centering train_mean --coord_mode raw_fourier \
      --branch_transform none --epochs 300 --batch_size 2048 --train_points 8192 \
      --tune_points 4096 --schedule_seed 20260715 --trunk_width 128 --latent_dim 128 \
      --fourier_order 4 --output_root runs/darcy/$MODEL \
      $( [ $MODEL = fast ] && echo "--fast_lambda 1 --factor_scale_multiplier 1" )
  done
done

# Terminal wave, p = 4096, n = 40
for SEED in 74010000 74010001 74010002 74010003 74010004; do
  for MODEL in plain fast; do
    python scripts/run_darcy_wave.py --case wave --model $MODEL --seed $SEED \
      --evaluation final --train_fields 40 --train_subset_seed 20260730 \
      --target_key terminal_u --coord_mode fourier --target_centering train_mean \
      --branch_transform wave_minus_one --epochs 300 --batch_size 2048 \
      --train_points 8192 --tune_points 4096 --schedule_seed 20260715 \
      --trunk_width 128 --latent_dim 128 --fourier_order 4 --output_root runs/wave/$MODEL \
      $( [ $MODEL = fast ] && echo "--fast_lambda 1 --factor_rank 6 --residual_width 16 --factor_scale_multiplier 8" )
  done
done
```

Settings per benchmark, as in Table 1:

| Benchmark | n | p | rank (requested/effective) | s | c_f | lambda |
|---|---|---|---|---|---|---|
| Navier–Stokes | 60 | 8193 | 8 / 6 | 8 | 1 | 0.01 |
| Darcy | 60 | 4096 | 16 / 16 | 16 | 1 | 1 |
| Terminal wave | 40 | 4096 | 6 / 6 | 16 | 8 | 1 |

### 3. Ablations and controls

The spectral-only reference of Appendix B is the same command with `--model factor --fast_lambda 0`. The penalty ablation of Appendix D is `--model fast --fast_lambda 0`.

```bash
python experiments/run_controls.py          # Appendix C: random basis, parameter-matched plain
```

### 4. Sensor-resolution and sample-size sweep

```bash
python experiments/generate_sweep_bank.py         # fresh 240-field banks
python experiments/run_pn_sweep.py --case darcy
python experiments/run_pn_sweep.py --case wave
python experiments/measure_scatterer_visibility.py
```

`sweep_worker.py` coarsens the branch by **point sampling**, which is what a coarser sensor layout means physically. A scatterer narrower than the sensor spacing can fall between sensors: at 8x8 only 30.9 percent of active Darcy disks and 8.5 percent of wave disks contain a sensor, while from 16x16 onward every disk does. That is why the paper's figure starts at 16x16 and the table keeps the 8x8 row.

### 5. Figures

```bash
python figures/make_training_curves.py      # Appendix I
python figures/make_pn_sweep.py             # Figure 5 and the sweep table
python figures/make_pn_sweep.py --all_grids # the same with the 8x8 column added
```

---

## Notes on the method

**Rank.** The requested rank `r` is a ceiling. The numerical-rank safeguard keeps only directions with `sigma_i > 1e-6 * sigma_1`, which is why Navier–Stokes requests 8 and retains 6 (five field directions plus one auxiliary coordinate for viscosity).

**Where the penalty acts.** A penalty on the projection matrix `Theta` would depend on how adjacent layers are scaled and would also act on components the orthogonal projector removes. The penalty is instead applied to the effective map `G = H_z Theta P_res` after each row is normalized exactly. This is invariant to `Theta -> C Theta, H_z -> H_z C^{-1}` and to positive rescalings of the first-layer units.

**Exact normalization, not epsilon.** No additive constant is used in the denominator. That makes the objective discontinuous on the set of zero rows, and the paper says so; adding an epsilon would restore continuity but destroy the invariance the construction exists to provide. Across every reported fit no row of `G` is exactly zero and the smallest row norm is 0.265.

**Two paths, different jobs.** The fixed spectral path carries the improvement on Navier–Stokes and Darcy. Terminal wave needs the residual path together with its penalty: at rank six the spectral path alone reaches 0.2557 against 0.2165 for a plain branch, and only the complete representation reaches 0.2063.

---

## Citation

```bibtex
@article{kwon2026fastdeeponet,
  author  = {Kwon, Jiyong and Kim, BongSeok and Lin, Guang},
  title   = {{FAST-DeepONet}: Factor-Augmented Branch Representations for
             High-Dimensional {PDE} Inputs in the Small-Sample Regime},
  journal = {arXiv preprint},
  year    = {2026}
}
```

The branch construction adapts the factor-augmented sparse-throughput idea of
Fan and Gu, *Factor Augmented Sparse Throughput Deep ReLU Neural Networks for
High Dimensional Regression*, JASA 119(548):2680–2694, 2024.
