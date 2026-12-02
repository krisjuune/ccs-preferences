"""
Comparator for H4: identical to main_hybrid_choice_model.py (same six
attributes, reference-level coding, framing/delta, country main effects
gamma, proximity x source x country three-way interaction, left-choice
positional bias alpha) but WITHOUT value moderation — no theta_lreco/
theta_galtan/theta_ecol terms, and no SEM measurement model (which becomes
statistically inert once nothing in the choice likelihood reads the latent
traits, so it is dropped rather than kept as dead weight).

Purpose: isolate how much the estimated country effect (gamma) changes when
individual-level political/ecological values are added to the model — a
cross-model test of H4's mediation claim ("country is partly a proxy for
values"), as opposed to the within-model Oaxaca-Blinder-style decomposition
in scripts/tables/country_gap_decomposition.py (which decomposes a single
fitted model's own implied country gap into direct + value-composition
components, a different and not necessarily equivalent question — see the
gap-decomposition table's caption for that comparison).

Optional, off by default (run_no_values_model in config.yaml) — kept only
for this H4 comparison, not used by any of the repo's main plots.
"""
import os

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm
import pytensor
import pytensor.tensor as pt

pytensor.config.cxx = "/usr/bin/clang++"

# ---- config ----

try:
    _mcmc   = snakemake.config["mcmc"]
    _seed   = _mcmc["seed"]
    _draws  = _mcmc["draws"]
    _tune   = _mcmc["tune"]
    _chains = _mcmc["chains"]
    _cores  = _mcmc["cores"]
    _output = snakemake.output[0]
except NameError:
    _seed = 42
    _draws, _tune, _chains, _cores = 250, 250, 4, 4
    _output = "output/data/inference_main_choice_no_values.nc"

_model_name = os.path.splitext(os.path.basename(_output))[0]
_out_data = os.path.join("output", "data", _model_name)
_out_ql   = os.path.join("output", "quick_look", _model_name)
os.makedirs("output/data", exist_ok=True)
os.makedirs("output/quick_look", exist_ok=True)

# ---- data ----

df = pd.read_csv("data/hcm_input.csv")

attributes = [
    "attr_engagement", "attr_vicinity", "attr_industry",
    "attr_costs", "attr_reason", "attr_source_purpose",
]
baseline_dict = {
    "attr_engagement":    "inform",
    "attr_vicinity":      "abroad",
    "attr_industry":      "waste incineration",
    "attr_costs":         "taxpayer",
    "attr_reason":        "sparsely-populated",
    "attr_source_purpose": "domestic",
}

# reference level coding (always — matches main_hybrid_choice_model.py, so
# gamma is comparable between the two models without a coding confound)
for attr in attributes:
    baseline = baseline_dict[attr]
    df[attr] = pd.Categorical(
        df[attr],
        categories=[baseline] + [l for l in df[attr].unique() if l != baseline],
        ordered=True,
    )

dummies = pd.get_dummies(df[attributes], drop_first=True)
ordered_columns = []
for attr in attributes:
    ordered_columns.extend([c for c in dummies.columns if c.startswith(attr)])
dummies = dummies[ordered_columns].loc[:, ~dummies.columns.duplicated()]

# framing mask: 1 for source_purpose non-baseline (foreign), 0 elsewhere
sp_mask = np.array(
    [1.0 if c.startswith("attr_source_purpose") else 0.0 for c in dummies.columns]
)

# ---- proximity x source/purpose interaction dummies (basis for the three-way) ----

prox_cols   = [c for c in dummies.columns if c.startswith("attr_vicinity")]
source_cols = [c for c in dummies.columns if c.startswith("attr_source_purpose")]

prox_source_cols = []
interact_parts = {}
for pc in prox_cols:
    for sc in source_cols:
        name = f"{pc}::{sc}"
        interact_parts[name] = dummies[pc] * dummies[sc]
        prox_source_cols.append(name)

interact_df = pd.DataFrame(interact_parts)

# ---- setup ----

df["framing"] = df["framing"].astype("category")
df["country"] = df["country"].astype("category")
df_left = df[df.package == 1].reset_index(drop=True)

unique_individuals = df["id"].unique()
id_to_index = {id_: i for i, id_ in enumerate(unique_individuals)}
df["individual_idx"] = df["id"].map(id_to_index)
individual_idx = df_left["id"].map(id_to_index).values

coords = {
    "level":               ordered_columns,
    "task":                np.arange(df_left.shape[0]),
    "country":             df["country"].cat.categories,
    "individual":          unique_individuals,
    "prox_source_interact": prox_source_cols,
}

# ---- model ----

with pm.Model(coords=coords) as model:

    # -- framing and country --
    f = pm.Data("f", df_left["framing"].cat.codes.values.astype("float32") - 0.5, dims="task")
    c = pm.Data("c", df_left["country"].cat.codes.values, dims="task")
    pm.Data("observed_choice_left", df_left["chosen"].values, dims="task")

    attribute_levels_left  = pm.Data("attribute_levels_left",  dummies[df.package == 1].values, dims=["task", "level"])
    attribute_levels_right = pm.Data("attribute_levels_right", dummies[df.package == 2].values, dims=["task", "level"])

    # prox x source interaction levels (used for both beta_interact and the
    # country-moderated three-way via gamma_interact)
    prox_source_left  = pm.Data("prox_source_left",  interact_df[df.package == 1].values, dims=["task", "prox_source_interact"])
    prox_source_right = pm.Data("prox_source_right", interact_df[df.package == 2].values, dims=["task", "prox_source_interact"])

    # -- main effects (reference level) --
    beta  = pm.Normal("beta",  mu=0, sigma=2, dims="level")
    delta = pm.Normal("delta", mu=0, sigma=1)

    # -- country main effects (zero-sum across countries) --
    gamma_raw = pm.Normal("gamma_raw", mu=0, sigma=1, dims=["country", "level"])
    gamma = pm.Deterministic(
        "gamma", gamma_raw - gamma_raw.mean(axis=0), dims=["country", "level"]
    )

    # -- proximity x source/purpose interaction (pooled) --
    beta_interact = pm.Normal("beta_interact", mu=0, sigma=0.5, dims="prox_source_interact")

    # -- three-way: country x proximity x source (zero-sum across countries) --
    gamma_interact_raw = pm.Normal(
        "gamma_interact_raw", mu=0, sigma=0.3, dims=["country", "prox_source_interact"]
    )
    gamma_interact = pm.Deterministic(
        "gamma_interact",
        gamma_interact_raw - gamma_interact_raw.mean(axis=0),
        dims=["country", "prox_source_interact"],
    )

    # -- left-choice positional bias (per-person, hierarchical) --
    alpha_mu    = pm.Normal("alpha_mu", mu=0, sigma=1)
    alpha_sigma = pm.HalfNormal("alpha_sigma", sigma=0.5)
    alpha_raw   = pm.Normal("alpha_raw", mu=0, sigma=1, dims="individual")
    alpha = pm.Deterministic(
        "alpha", alpha_mu + alpha_sigma * alpha_raw, dims="individual"
    )

    # -- modulated beta (main effects + framing + country — no value moderation) --
    beta_mod = (
        beta
        + delta * sp_mask * f[:, None]
        + gamma[c, :]
    )

    # -- utilities --
    utility_left = pm.Deterministic("utility_left", (
        pm.math.sum(attribute_levels_left * beta_mod, axis=1)
        + pm.math.sum(prox_source_left * beta_interact, axis=1)
        + pm.math.sum(prox_source_left * gamma_interact[c, :], axis=1)
        + alpha[individual_idx]
    ), dims="task")

    utility_right = pm.Deterministic("utility_right", (
        pm.math.sum(attribute_levels_right * beta_mod, axis=1)
        + pm.math.sum(prox_source_right * beta_interact, axis=1)
        + pm.math.sum(prox_source_right * gamma_interact[c, :], axis=1)
    ), dims="task")

    prob_left = pm.Deterministic(
        "probability_choice_left",
        pm.math.exp(utility_left) / (pm.math.exp(utility_left) + pm.math.exp(utility_right)),
        dims="task",
    )
    pm.Bernoulli("choice_distribution", p=prob_left, observed=df_left["chosen"].values)

# arviz 1.1 bug: az.summary with several variables that share a dimension
# mislabels rows (e.g. gamma[china, ...] gets other rows' values), so
# summarise one variable at a time and concatenate.
def summarise(data, var_names, **kwargs):
    import pandas as pd
    return pd.concat([az.summary(data, var_names=[v], **kwargs) for v in var_names])


# ---- prior check ----

priors = pm.sample_prior_predictive(draws=1000, model=model, random_seed=_seed)
summarise(priors, group="prior",
           var_names=["beta", "delta", "gamma", "beta_interact", "gamma_interact",
                      "alpha_mu", "alpha_sigma"]
           ).to_csv(f"{_out_data}_prior_summary.csv")

# ---- sample ----

inference_data = pm.sample(
    model=model, draws=_draws, tune=_tune, chains=_chains, cores=_cores,
    random_seed=_seed, return_inferencedata=True, target_accept=0.9,
)

# ---- diagnostics ----

_all_vars = ["beta", "delta", "gamma", "beta_interact", "gamma_interact",
             "alpha_mu", "alpha_sigma"]

summarise(inference_data, var_names=_all_vars).to_csv(f"{_out_data}_summary.csv")

for var in _all_vars:
    az.plot_trace(inference_data, var_names=[var])
    plt.savefig(f"{_out_ql}_trace_{var}.png", bbox_inches="tight")
    plt.close("all")

az.plot_forest(inference_data, var_names=["beta_interact", "gamma_interact"], combined=True)
plt.savefig(f"{_out_ql}_forest_interactions.png", bbox_inches="tight")
plt.close("all")

inference_data.to_netcdf(_output)
