# Worfklow code for analysis on CCS location choice experiment

Snakemake pipeline for a discrete choice experiment on public preferences
for carbon capture and storage (CCS) site characteristics in Switzerland and
China. The pipeline preprocesses raw survey exports, fits a Bayesian hybrid
choice model (HCM) in PyMC, and produces postprocessed tables and figures.

## Setup

Create the conda environment:

```bash
conda env create -f environment.yml
conda activate ccs-location
```

`environment.yml` installs Python (PyMC, ArviZ, pandas, etc.) and R
(tidyverse, ggdist, ggtext, yaml) dependencies via conda, and Snakemake via
`pip` (the conda package does not reliably install on all platforms).

Raw survey exports go in `raw_data/`; the files used are set in
`config.yaml` under `raw_data:`.

## Running the pipeline

Run everything:

```bash
snakemake --cores 4
```

Run a specific output (and everything it depends on):

```bash
snakemake --cores 4 output/plots/supp_figs/partworths.png
```

Force-rerun a specific rule (e.g. after editing a plotting script, when
Snakemake thinks the output is already up to date):

```bash
snakemake --cores 4 -R plot_partworths
```

## Pipeline stages

1. **Preprocessing** (`scripts/preprocessing/`) — clean raw exports, build
   the three latent value indices from Likert items (`value_indices.py`),
   reshape the conjoint tasks to long format and assign framing conditions
   (`translate_conjoints.py`).
2. **Choice models** (`scripts/analysis/`) — fit in PyMC:
   - `basic_choice_model.py` — simple multinomial choice model (no latent
     traits), off by default (`run_basic_model: false`)
   - `main_hybrid_choice_model.py` — the model behind all main results: HCM
     (measurement model + value-moderated choice model) plus the proximity ×
     Source/Purpose × country three-way interaction, plus a per-person
     hierarchical left-choice positional bias (`alpha`). Always runs.
   - `full_interaction_choice_model.py` — all pairwise attribute-level
     interactions, no three-way term, also with the `alpha` left-choice
     bias term. Robustness check for the SI (`run_full_interaction_model`).
3. **Postprocessing** (`scripts/postprocessing/`) — extract posterior
   samples into tidy CSVs for plotting (partworths, country-specific
   utilities, value moderation effects, factor loadings, interaction
   effects).
4. **Visualisation** (`scripts/visualisation/`) — R/ggplot2 scripts, one per
   figure, reading the postprocessed CSVs.
5. **Tables** (`scripts/tables/`) — LaTeX tables for the SI: sample
   description, measurement invariance, country-specific vs pooled effects,
   design robustness, the H4 gap decomposition and full results (all
   population-level parameters with HDI, ESS and R-hat) for the main,
   pooled and full-interaction models (`results_table.py`).
   Value/demographic correlations: `scripts/analysis/value_correlations.py`.

## Configuration (`config.yaml`)

- `raw_data` — paths to the raw CH/CN survey export files.
- `run_basic_model` / `run_full_interaction_model` / `run_no_values_model`
  / `run_ecol_origin_model` / `country_specific_model.run` — toggle optional
  model variants on/off.
  `main_hybrid_choice_model` is not behind a flag — it always runs.
- `coding` — `"sum_to_zero"` or `"reference_level"`, controls how attribute
  levels are dummy-coded for `basic_choice_model.py` (see it for the
  baseline level chosen per attribute). `main_hybrid_choice_model.py` always uses reference-level
  coding, since the interaction terms need an unambiguous baseline.
- `mcmc` — sampler settings (`seed`, `draws`, `tune`, `chains`, `cores`),
  shared by all choice models.
- `plots` — shared visual settings (sizes, colours, alphas) read by every
  R script in `scripts/visualisation/`, so figure styling stays consistent
  without editing individual scripts.

## Outputs

- `output/data/` — posterior inference objects (`.nc`) and postprocessed
  posterior CSVs.
- `output/plots/` — figures. Core results live directly under
  `output/plots/`; diagnostic/supplementary figures (factor loadings, theta
  forest, general partworths, country totals, value distributions, robustness
  checks) are under `output/plots/supp_figs/`.
- `output/tables/` — LaTeX tables only (`.tex`, captions below the
  tables; longtables need `\usepackage{longtable}`).
