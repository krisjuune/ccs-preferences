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
(tidyverse, ggdist, ggtext, ggh4x, patchwork, lavaan, yaml, svglite)
dependencies via conda, and Snakemake via `pip` (the conda package does not
reliably install on all platforms).

Raw survey exports go in `raw_data/`; the files used are set in
`config.yaml` under `raw_data:`. The published data (Zenodo) contain the
same exports restricted to valid responses, without IP addresses, location
coordinates, open-ended answers and the justice items. They have the same
structure and work with the pipeline as is: point `raw_data:` to them.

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

Each choice model takes about 20–25 minutes to fit (4 cores). By default Snakemake also reruns a rule when its
script has changed, which refits a model after any edit to its script, even
a comment, and deletes the existing posterior first. To rerun only when
inputs are newer than outputs, add `--rerun-triggers mtime`. On a laptop,
run long fits under `caffeinate -i` (macOS) so the machine does not sleep:

```bash
caffeinate -i snakemake --cores 4 --rerun-triggers mtime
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
     (measurement model + value-moderated choice model) with country-specific
     framing (`delta`) and value moderation (`theta`), partially pooled
     across countries, the proximity × Source/Purpose × country three-way
     interaction, and a per-person hierarchical left-choice positional bias
     (`alpha`). Always runs. With `run_ecol_origin_model` the same script
     also fits an exploratory SI variant with a socio-ecological × proximity
     × CO<sub>2</sub>-origin interaction.
   - `country_specific_choice_model.py` — SI comparison: variant with a
     single `delta` and `theta` for both countries (`pooled`), fitted on the
     same respondents (`country_specific_model.run`).
   - `full_interaction_choice_model.py` — all pairwise attribute-level
     interactions, no three-way term, also with the `alpha` left-choice
     bias term. Robustness check for the SI (`run_full_interaction_model`).
   - `main_choice_model_no_values.py` — main model without value moderation
     or measurement model, for the H4 country-effect comparison; off by
     default (`run_no_values_model`).
   - Also here: `measurement_invariance.R` (multi-group CFA of the value
     scales, lavaan) and `value_correlations.py` (values vs demographics).
3. **Postprocessing** (`scripts/postprocessing/`) — extract posterior
   samples into tidy CSVs for plotting (partworths, country-specific
   utilities, value moderation effects, factor loadings, interaction
   effects; `postprocessing.py`, `postprocess_interactions.py`), compute
   posterior-predictive choice probabilities for the hypothesis scenarios
   (`predict_scenarios.py`) and the SI design robustness check
   (`predict_designs_country.py`), and sample the latent value
   distributions (`latent_distributions.py`).
4. **Visualisation** (`scripts/visualisation/`) — R/ggplot2 scripts, one per
   figure, reading the postprocessed CSVs. Shared code: `figure_helpers.R`
   (probability axis grid, country legend) and `proximity_figure.R` (main
   and SI proximity figures).
5. **Tables** (`scripts/tables/`) — LaTeX tables for the SI: sample
   description, measurement invariance, country-specific vs pooled effects,
   design robustness, the H4 gap decomposition and full results (all
   population-level parameters with HDI, ESS and R-hat) for the main,
   pooled and full-interaction models (`results_table.py`).
   Value/demographic correlations: `scripts/analysis/value_correlations.py`.

## Survey implementation (`scripts/qualtrics/`)

Custom code used in the Qualtrics survey; not part of the pipeline.

- `generate_attributes.js`: generates the conjoint design on page load. For
  each respondent it assigns either the source or the purpose framing of the
  CO<sub>2</sub> attribute, randomises the attribute order (proximity and
  siting rationale kept adjacent), and draws attribute levels at random for
  both plans in each of the six choice tasks. The sixth task repeats the
  first with the plans swapped, as a consistency check. Levels and attribute
  names are stored as embedded data (`c{task}_atr{k}_name`, `_p1`, `_p2`), in
  English, German or French depending on the survey language.
- `choice_table.html`: the choice task layout, a table with one row per
  attribute and one column per plan. It is filled from the embedded data via
  loop & merge fields (`${lm://Field/…}`).
- `delay_next.js`: hides the Next button for 3 seconds. Used on pages where
  participants needed to spend some time with the content, such as the
  introduction of the attributes and their levels.
- `lang_switch.js`: when a page is left, sets the survey's language
  selector to the language stored in the `SelectedLanguage` embedded data
  field, so the rest of the survey is shown in that language.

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
- `output/predictions/` — posterior-predictive scenario probabilities
  (hypotheses H1–H3, design robustness) used by the prediction figures.
- `output/plots/` — figures. The four main figures (`predictions_attributes`,
  `predictions_proximity`, `predictions_design`, `predictions_values`) live
  directly under `output/plots/`; supplementary figures (part-worths, country
  totals, theta forest, factor loadings, value distributions and
  correlations, design and proximity robustness checks) are under
  `output/plots/supp_figs/`.
- `output/tables/` — LaTeX tables only (`.tex`, captions below the
  tables; longtables need `\usepackage{longtable}`).
