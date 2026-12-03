"""
Main hybrid choice model: the HCM (measurement model + value-moderated
choice model) plus the proximity x Source/Purpose x country three-way
interaction. This is the model used for all of the repo's main results and
plots (partworths, country direct/total effects, theta, factor loadings),
since omitting a real interaction can bias the main-effect estimates.

Value moderation (theta) and the framing effect (delta) are country-specific
with partial pooling: theta_c = theta + 1/2 s_c theta_diff (s_c = -1 China,
+1 Switzerland), theta_diff ~ N(0, tau_theta[value]); delta_c = delta +
1/2 s_c delta_diff. A fully pooled variant (single theta and delta) is fitted
by country_specific_choice_model.py for the SI comparison.

Also includes a per-person, hierarchical left-choice positional bias (alpha):
the tendency to pick the left-hand alternative regardless of its attributes,
added only to utility_left (right is the reference).

Always uses reference level coding regardless of the global `coding` config
setting, because reference level gives clean, unambiguous interaction
estimates.

See base_hybrid_choice_model.py for the same model without the interaction
term (optional, for comparison; toggle via run_base_model in config.yaml).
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
    # exploratory variant: socio-ecological x CO2-origin interaction
    _ecol_origin = bool(getattr(snakemake.params, "ecol_origin", False))
except NameError:
    _seed = 42
    _draws, _tune, _chains, _cores = 250, 250, 4, 4
    _output = "output/data/inference_main_hybrid_choice.nc"
    _ecol_origin = False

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

# reference level coding (always for the main model)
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

# ---- HCM setup ----

df["framing"] = df["framing"].astype("category")
df["country"] = df["country"].astype("category")
df_left = df[df.package == 1].reset_index(drop=True)

unique_individuals = df["id"].unique()
id_to_index = {id_: i for i, id_ in enumerate(unique_individuals)}
df["individual_idx"] = df["id"].map(id_to_index)
individual_idx = df_left["id"].map(id_to_index).values

df_survey = (
    df.drop_duplicates("id").sort_values("individual_idx").reset_index(drop=True)
)

coords = {
    "level":               ordered_columns,
    "task":                np.arange(df_left.shape[0]),
    "country":             df["country"].cat.categories,
    "individual":          unique_individuals,
    "prox_source_interact": prox_source_cols,
    "value":               ["lreco", "galtan", "socio_ecol"],
}

# country contrast for the partially pooled country differences
assert list(df["country"].cat.categories) == ["china", "switzerland"]
country_sign = np.array([-1.0, 1.0])   # *_diff terms = switzerland - china

# ---- model ----

with pm.Model(coords=coords) as model:

    # -- measurement model (same as base HCM) --
    lreco_latent      = pm.Normal("lreco_latent",      mu=0, sigma=1, dims="individual")
    galtan_latent     = pm.Normal("galtan_latent",     mu=0, sigma=1, dims="individual")
    socio_ecol_latent = pm.Normal("socio_ecol_latent", mu=0, sigma=1, dims="individual")

    lambda_lreco  = pm.Normal("lambda_lreco",  mu=1, sigma=0.5, shape=2)
    lambda_galtan = pm.Normal("lambda_galtan", mu=1, sigma=0.5, shape=2)
    lambda_ecol   = pm.Normal("lambda_ecol",   mu=1, sigma=0.5, shape=2)
    likert_sigma  = pm.HalfNormal("likert_sigma", sigma=0.3)

    s = df_survey["individual_idx"].values
    pm.Normal("lreco_1", mu=lreco_latent[s], sigma=likert_sigma, observed=df_survey["lreco_1"].values)
    pm.Normal("lreco_2", mu=lambda_lreco[0] * lreco_latent[s], sigma=likert_sigma, observed=df_survey["lreco_2"].values)
    pm.Normal("lreco_3", mu=lambda_lreco[1] * lreco_latent[s], sigma=likert_sigma, observed=df_survey["lreco_3"].values)
    pm.Normal("galtan_1", mu=galtan_latent[s], sigma=likert_sigma, observed=df_survey["galtan_1"].values)
    pm.Normal("galtan_2", mu=lambda_galtan[0] * galtan_latent[s], sigma=likert_sigma, observed=df_survey["galtan_2"].values)
    pm.Normal("galtan_3", mu=lambda_galtan[1] * galtan_latent[s], sigma=likert_sigma, observed=df_survey["galtan_3"].values)
    pm.Normal("socio_ecological_1", mu=socio_ecol_latent[s], sigma=likert_sigma, observed=df_survey["socio_ecological_1"].values)
    pm.Normal("socio_ecological_2", mu=lambda_ecol[0] * socio_ecol_latent[s], sigma=likert_sigma, observed=df_survey["socio_ecological_2"].values)
    pm.Normal("socio_ecological_3", mu=lambda_ecol[1] * socio_ecol_latent[s], sigma=likert_sigma, observed=df_survey["socio_ecological_3"].values)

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

    # -- value moderation: country-specific, partially pooled --
    # theta_c[v, l] = theta[v, l] + 1/2 s_c theta_diff[v, l], s_c = -1 CN, +1 CH;
    # theta_diff[v, l] ~ N(0, tau_theta[v]), one shrinkage scale per value
    # dimension learned from its level differences
    theta = pm.Normal("theta", mu=0, sigma=1, dims=["value", "level"])
    tau_theta = pm.HalfNormal("tau_theta", sigma=0.5, dims="value")
    theta_diff_raw = pm.Normal("theta_diff_raw", mu=0, sigma=1, dims=["value", "level"])
    theta_diff = pm.Deterministic(
        "theta_diff", tau_theta[:, None] * theta_diff_raw, dims=["value", "level"]
    )
    theta_country = pm.Deterministic(
        "theta_country",
        theta[None, :, :] + 0.5 * country_sign[:, None, None] * theta_diff[None, :, :],
        dims=["country", "value", "level"],
    )
    # per-dimension names (country, level), used by postprocessing / tables
    pm.Deterministic("theta_lreco",  theta_country[:, 0, :], dims=["country", "level"])
    pm.Deterministic("theta_galtan", theta_country[:, 1, :], dims=["country", "level"])
    pm.Deterministic("theta_ecol",   theta_country[:, 2, :], dims=["country", "level"])

    # -- main effects (reference level) --
    beta  = pm.Normal("beta",  mu=0, sigma=2, dims="level")

    # -- framing: country-specific, delta_c = delta + 1/2 s_c delta_diff --
    delta = pm.Normal("delta", mu=0, sigma=1)
    delta_diff = pm.Normal("delta_diff", mu=0, sigma=0.5)
    delta_country = pm.Deterministic(
        "delta_country", delta + 0.5 * country_sign * delta_diff, dims="country"
    )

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
    # captures the tendency to pick the left-hand alternative regardless of
    # its attributes; right is the reference (no constant added there)
    alpha_mu    = pm.Normal("alpha_mu", mu=0, sigma=1)
    alpha_sigma = pm.HalfNormal("alpha_sigma", sigma=0.5)
    alpha_raw   = pm.Normal("alpha_raw", mu=0, sigma=1, dims="individual")
    alpha = pm.Deterministic(
        "alpha", alpha_mu + alpha_sigma * alpha_raw, dims="individual"
    )

    # -- modulated beta (main effects + framing + country + values) --
    # latents centred on the pooled (both-country) mean
    latent = pt.stack([lreco_latent, galtan_latent, socio_ecol_latent], axis=1)  # (individual, value)
    latent_c = latent - latent.mean(axis=0)
    value_shift = pt.sum(theta_country[c] * latent_c[individual_idx][:, :, None], axis=1)
    beta_mod = (
        beta
        + delta_country[c][:, None] * sp_mask * f[:, None]
        + gamma[c, :]
        + value_shift
    )

    # -- exploratory variant: socio-ecological values x proximity x CO2 origin --
    # theta_ecol_interact[c, k] moderates the proximity x foreign-CO2 term k by
    # the socio-ecological latent; country-specific with partial pooling, as
    # theta. Off in the main model (ecol_origin = False).
    if _ecol_origin:
        theta_eo = pm.Normal("theta_eo", mu=0, sigma=1, dims="prox_source_interact")
        tau_eo = pm.HalfNormal("tau_eo", sigma=0.5)
        theta_eo_diff_raw = pm.Normal("theta_eo_diff_raw", mu=0, sigma=1, dims="prox_source_interact")
        theta_eo_diff = pm.Deterministic(
            "theta_eo_diff", tau_eo * theta_eo_diff_raw, dims="prox_source_interact"
        )
        theta_ecol_interact = pm.Deterministic(
            "theta_ecol_interact",
            theta_eo[None, :] + 0.5 * country_sign[:, None] * theta_eo_diff[None, :],
            dims=["country", "prox_source_interact"],
        )
        z_ecol = latent_c[individual_idx, 2]                     # (task,)
        eo_left = pm.math.sum(prox_source_left * theta_ecol_interact[c, :], axis=1) * z_ecol
        eo_right = pm.math.sum(prox_source_right * theta_ecol_interact[c, :], axis=1) * z_ecol
    else:
        eo_left = eo_right = 0.0

    # -- utilities (not stored: cheap to recompute from the posterior) --
    utility_left = (
        pm.math.sum(attribute_levels_left * beta_mod, axis=1)
        + pm.math.sum(prox_source_left * beta_interact, axis=1)
        + pm.math.sum(prox_source_left * gamma_interact[c, :], axis=1)
        + eo_left
        + alpha[individual_idx]
    )
    utility_right = (
        pm.math.sum(attribute_levels_right * beta_mod, axis=1)
        + pm.math.sum(prox_source_right * beta_interact, axis=1)
        + pm.math.sum(prox_source_right * gamma_interact[c, :], axis=1)
        + eo_right
    )
    pm.Bernoulli(
        "choice_distribution",
        logit_p=utility_left - utility_right,
        observed=df_left["chosen"].values,
        dims="task",
    )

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

# choice log-likelihood (for the LOO comparison with the pooled variant, SI)
pm.compute_log_likelihood(
    inference_data, var_names=["choice_distribution"], model=model, extend_inferencedata=True
)

# ---- diagnostics ----

_main_vars     = ["beta", "delta", "delta_diff", "delta_country", "gamma",
                  "theta_lreco", "theta_galtan", "theta_ecol", "tau_theta",
                  "alpha_mu", "alpha_sigma"]
_interact_vars = ["beta_interact", "gamma_interact"]
if _ecol_origin:
    _interact_vars += ["theta_eo", "theta_eo_diff", "tau_eo", "theta_ecol_interact"]
_all_vars = _main_vars + _interact_vars

summarise(inference_data, var_names=_all_vars).to_csv(f"{_out_data}_summary.csv")

for var in _all_vars:
    az.plot_trace(inference_data, var_names=[var])
    plt.savefig(f"{_out_ql}_trace_{var}.png", bbox_inches="tight")
    plt.close("all")

az.plot_forest(inference_data, var_names=_interact_vars, combined=True)
plt.savefig(f"{_out_ql}_forest_interactions.png", bbox_inches="tight")
plt.close("all")

inference_data.to_netcdf(_output)
