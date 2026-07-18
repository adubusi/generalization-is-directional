# Generalization is directional

Research code, frozen protocols, processed results, and manuscript source for
**Generalization is directional: Support coverage and representation govern
neural-operator extrapolation**.

The study maps parameter, input, geometry, resolution, and rollout-horizon
generalization separately across four controlled PDE systems and public
CFDBench cavity flow. It compares U-Net, DeepONet, Fourier neural operator
(FNO), factorized FNO (F-FNO), and multigrid neural operator (MgNO) using three
training seeds.

## Reproducibility record

- 108 compute-matched four-system runs.
- 72 directional-intervention runs.
- 42 frozen wave support-width runs.
- 51 matched public CFDBench checkpoints: 15 official-split and 36 directional
  runs, plus five post-hoc U-Net property robustness seeds (56 total).
- 56/56 frozen CFDBench checkpoints evaluated for ten-step autoregressive
  rollout; the matched 51-checkpoint matrix produces 510 seed--horizon records.
- Seven main figures, one supplemental failure diagnostic, processed seed-level
  data, audit reports, and all frozen protocol amendments are included.

Raw CFDBench data and trained checkpoints are not stored in this repository.
The official source URL and SHA-256 digest are recorded in
`code/configs/cfdbench_cavity.json`.

## Repository layout

- `code/src/gpd/`: datasets, physical solvers, metrics, and model families.
- `code/scripts/`: data preparation, training, evaluation, audit, and plotting.
- `code/tests/`: deterministic solver, dataset, metric, model, and split tests.
- `code/configs/`, `code/protocol/`: self-contained frozen configurations.
- `data/`: processed seed-level and aggregate results underlying the paper.
- `figures/`: seven main figures and one supplemental figure in PDF/PNG form.
- `protocol/`, `notes/`: study records, amendments, and experiment summaries.
- `main.tex`, `references.bib`: Patterns manuscript source and bibliography.

## Environment and tests

Python 3.10 or newer and a compatible PyTorch installation are recommended.

```powershell
cd code
python -m pip install -r requirements.txt
python -m unittest discover -s tests -t . -v
```

CUDA is optional for tests and evaluation but recommended for training.

## Controlled PDE experiments

From `code/`, generate one declared dataset and train a model:

```powershell
python scripts/generate_dataset.py --system wave_1d --kind train `
  --diversity 8 --samples 96 --seed 0 --output data/generated/wave_m8_s0
python scripts/train_model.py --data data/generated/wave_m8_s0.npz `
  --model fno --seed 0 --epochs 100 --output results/wave_fno_m8_s0
```

Training supports and evaluation coordinates are defined in
`code/configs/supports.json`; the prospective study design is in
`code/protocol/study_protocol.md`.

## Public CFDBench reproduction

Download and verify the official interpolated cavity-flow archive described in
`code/configs/cfdbench_cavity.json`, then extract its `cavity/` directory.
From `code/`, prepare the four case-level protocols:

```powershell
python scripts/prepare_cfdbench_cavity.py --root PATH_TO_CAVITY `
  --output data/prepared/cfdbench_cavity/official --protocol official
python scripts/prepare_cfdbench_cavity.py --root PATH_TO_CAVITY `
  --output data/prepared/cfdbench_cavity/directional_bc `
  --protocol directional --subset bc
python scripts/prepare_cfdbench_cavity.py --root PATH_TO_CAVITY `
  --output data/prepared/cfdbench_cavity/directional_prop `
  --protocol directional --subset prop
python scripts/prepare_cfdbench_cavity.py --root PATH_TO_CAVITY `
  --output data/prepared/cfdbench_cavity/directional_geo `
  --protocol directional --subset geo
```

Train and aggregate the one-step matrix:

```powershell
python scripts/run_cfdbench_matrix.py --device cuda
python scripts/aggregate_cfdbench.py
```

Evaluate the existing checkpoints autoregressively and aggregate Figure 7:

```powershell
python scripts/run_cfdbench_rollout_matrix.py --device cuda --horizon 10
python scripts/aggregate_cfdbench_rollout.py
```

Run the post-hoc U-Net property seed robustness audit and Figure S1:

```powershell
python scripts/run_cfdbench_property_seed_extension.py --device cuda
python scripts/run_cfdbench_property_seed_rollout.py --device cuda --horizon 10
python scripts/analyze_cfdbench_property_unet_robustness.py
```

The rollout uses the same horizon-10-eligible start cohort at H1--H10. Complete
one-step and rollout-cohort H1 results must not be treated as identical cohorts;
coverage and endpoint summaries are provided in
`data/cfdbench_rollout/rollout_endpoints.csv`.

## Citation

Please use `CITATION.cff`. The manuscript is under review; journal, DOI, and
archival identifiers will be added when available.

## License

The original research code in this repository is released under the MIT
License. Third-party datasets and publisher template files remain subject to
their original terms.
