"""
Country-specific framing (delta) and value-moderation (theta) variant of
main_hybrid_choice_model.py (revision item 1).

In the main model delta and theta are pooled across countries, so any
cross-country similarity in framing / value effects is imposed by the model.
Here both get a country difference with partial pooling:

    delta_c         = delta        + 0.5 * s_c * delta_diff
    theta_c[v, l]   = theta[v, l]  + 0.5 * s_c * theta_diff[v, l]

with s_c = -1 (china), +1 (switzerland), so *_diff = Switzerland - China.
With only two countries a between-country variance cannot be learned from
the countries themselves, so the shrinkage is shared across terms instead:
theta_diff[v, l] ~ Normal(0, tau_theta[v]), tau_theta[v] ~ HalfNormal(0.5),
i.e. one scale per value dimension learned from its ~10 level differences.
delta_diff (a single term) gets a fixed Normal(0, 0.5) prior.

Everything else (measurement model, beta, gamma, prox x source interaction
and its country three-way, left-choice bias alpha) is identical to the main
model.

Two variants, selected by the {variant} wildcard in the output path:
  * "country": country-specific delta and theta as above
  * "pooled":  delta_diff = theta_diff = 0 (the main model's choice part),
               fitted on the same (sub)sample for a like-for-like comparison

Latent values are centred on the pooled mean by default (config
country_specific_model.centring = "grand", as in the main model, so the
pooled variant has exactly the main model's specification); "within" centres
per country. Centring is only a reparameterisation of gamma, since gamma_c
absorbs theta_c * mean_c, so it doesn't change the fit, only what gamma means.
The per-country latent means are stored ("latent_country_mean").

Optional subsampling (country_specific_model.subsample_frac < 1) draws a
fixed fraction of respondents per country (same respondents for both
variants) for quick runs.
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
    _cs_cfg = snakemake.config.get("country_specific_model", {})
    _seed   = _mcmc["seed"]
    _draws  = _cs_cfg.get("draws", _mcmc["draws"])
    _tune   = _cs_cfg.get("tune",  _mcmc["tune"])
    _chains = _mcmc["chains"]
    _cores  = _mcmc["cores"]
    _output = snakemake.output[0]
    _variant = snakemake.wildcards.variant
except NameError:
    _cs_cfg = {"subsample_frac": 0.3, "centring": "grand"}
    _seed = 42
    _draws, _tune, _chains, _cores = 250, 250, 4, 4
    _variant = "country"
    _output = f"output/data/inference_country_specific_{_variant}.nc"

_subsample_frac = float(_cs_cfg.get("subsample_frac", 1.0))
_centring       = _cs_cfg.get("centring", "grand")
assert _variant in ("country", "pooled"), _variant
assert _centring in ("within", "grand"), _centring
_country_specific = _variant == "country"

_model_name = os.path.splitext(os.path.basename(_output))[0]
_out_data = os.path.join("output", "data", _model_name)
_out_ql   = os.path.join("output", "quick_look", _model_name)
os.makedirs("output/data", exist_ok=True)
os.makedirs("output/quick_look", exist_ok=True)

# ---- data ----

df = pd.read_csv("data/hcm_input.csv")

if _subsample_frac < 1.0:
    rng = np.random.default_rng(_seed)
    keep_ids = []
    for _, ids in df.drop_duplicates("id").groupby("country")["id"]:
        ids = ids.values
        keep_ids.extend(rng.choice(ids, size=int(round(len(ids) * _subsample_frac)), replace=False))
    df = df[df["id"].isin(keep_ids)].reset_index(drop=True)
print(f"[{_variant}] respondents: {df['id'].nunique()}, profiles: {len(df)}, "
      f"centring: {_centring}, subsample_frac: {_subsample_frac}")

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

sp_mask = np.array(
    [1.0 if c.startswith("attr_source_purpose") else 0.0 for c in dummies.columns]
)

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
countries = list(df["country"].cat.categories)
assert countries == ["china", "switzerland"], countries
country_sign = np.array([-1.0, 1.0])   # diff terms = switzerland - china

df_left = df[df.package == 1].reset_index(drop=True)

unique_individuals = df["id"].unique()
id_to_index = {id_: i for i, id_ in enumerate(unique_individuals)}
df["individual_idx"] = df["id"].map(id_to_index)
individual_idx = df_left["id"].map(id_to_index).values

df_survey = (
    df.drop_duplicates("id").sort_values("individual_idx").reset_index(drop=True)
)
ind_country = df_survey["country"].cat.codes.values          # (individual,)
country_onehot = np.eye(len(countries))[ind_country]           # (individual, country)
country_n = country_onehot.sum(axis=0)

values = ["lreco", "galtan", "socio_ecol"]

coords = {
    "level":                ordered_columns,
    "task":                 np.arange(df_left.shape[0]),
    "country":              countries,
    "individual":           unique_individuals,
    "prox_source_interact": prox_source_cols,
    "value":                values,
}

# ---- model ----

with pm.Model(coords=coords) as model:

    # -- measurement model (identical to main model) --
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

    latent = pt.stack([lreco_latent, galtan_latent, socio_ecol_latent], axis=1)  # (individual, value)

    # -- centring of the latent values --
    latent_country_mean = pm.Deterministic(
        "latent_country_mean",
        pt.dot(country_onehot.T, latent) / country_n[:, None],
        dims=["country", "value"],
    )
    if _centring == "within":
        latent_c = latent - latent_country_mean[ind_country]
    else:
        latent_c = latent - latent.mean(axis=0)

    # -- framing and country --
    f = pm.Data("f", df_left["framing"].cat.codes.values.astype("float32") - 0.5, dims="task")
    c = pm.Data("c", df_left["country"].cat.codes.values, dims="task")

    attribute_levels_left  = pm.Data("attribute_levels_left",  dummies[df.package == 1].values, dims=["task", "level"])
    attribute_levels_right = pm.Data("attribute_levels_right", dummies[df.package == 2].values, dims=["task", "level"])
    prox_source_left  = pm.Data("prox_source_left",  interact_df[df.package == 1].values, dims=["task", "prox_source_interact"])
    prox_source_right = pm.Data("prox_source_right", interact_df[df.package == 2].values, dims=["task", "prox_source_interact"])

    # -- value moderation: pooled mean + (optional) country difference --
    theta = pm.Normal("theta", mu=0, sigma=1, dims=["value", "level"])
    if _country_specific:
        tau_theta = pm.HalfNormal("tau_theta", sigma=0.5, dims="value")
        theta_diff_raw = pm.Normal("theta_diff_raw", mu=0, sigma=1, dims=["value", "level"])
        theta_diff = pm.Deterministic(
            "theta_diff", tau_theta[:, None] * theta_diff_raw, dims=["value", "level"]
        )
    else:
        theta_diff = pt.zeros((len(values), len(ordered_columns)))
    theta_country = pm.Deterministic(
        "theta_country",
        theta[None, :, :] + 0.5 * country_sign[:, None, None] * theta_diff[None, :, :],
        dims=["country", "value", "level"],
    )

    # -- framing: pooled mean + (optional) country difference --
    delta = pm.Normal("delta", mu=0, sigma=1)
    if _country_specific:
        delta_diff = pm.Normal("delta_diff", mu=0, sigma=0.5)
    else:
        delta_diff = pt.as_tensor(0.0)
    delta_country = pm.Deterministic(
        "delta_country", delta + 0.5 * country_sign * delta_diff, dims="country"
    )

    # -- main effects, country effects, interactions (identical to main model) --
    beta = pm.Normal("beta", mu=0, sigma=2, dims="level")

    gamma_raw = pm.Normal("gamma_raw", mu=0, sigma=1, dims=["country", "level"])
    gamma = pm.Deterministic(
        "gamma", gamma_raw - gamma_raw.mean(axis=0), dims=["country", "level"]
    )

    beta_interact = pm.Normal("beta_interact", mu=0, sigma=0.5, dims="prox_source_interact")
    gamma_interact_raw = pm.Normal(
        "gamma_interact_raw", mu=0, sigma=0.3, dims=["country", "prox_source_interact"]
    )
    gamma_interact = pm.Deterministic(
        "gamma_interact",
        gamma_interact_raw - gamma_interact_raw.mean(axis=0),
        dims=["country", "prox_source_interact"],
    )

    alpha_mu    = pm.Normal("alpha_mu", mu=0, sigma=1)
    alpha_sigma = pm.HalfNormal("alpha_sigma", sigma=0.5)
    alpha_raw   = pm.Normal("alpha_raw", mu=0, sigma=1, dims="individual")
    alpha = pm.Deterministic("alpha", alpha_mu + alpha_sigma * alpha_raw, dims="individual")

    # -- modulated beta (task, level) --
    value_shift = pt.sum(
        theta_country[c] * latent_c[individual_idx][:, :, None], axis=1
    )
    beta_mod = (
        beta
        + delta_country[c][:, None] * sp_mask * f[:, None]
        + gamma[c, :]
        + value_shift
    )

    # utilities are not stored as Deterministics (unlike the main model) to
    # keep the trace small; they are cheap to recompute from the posterior
    utility_left = (
        pm.math.sum(attribute_levels_left * beta_mod, axis=1)
        + pm.math.sum(prox_source_left * beta_interact, axis=1)
        + pm.math.sum(prox_source_left * gamma_interact[c, :], axis=1)
        + alpha[individual_idx]
    )
    utility_right = (
        pm.math.sum(attribute_levels_right * beta_mod, axis=1)
        + pm.math.sum(prox_source_right * beta_interact, axis=1)
        + pm.math.sum(prox_source_right * gamma_interact[c, :], axis=1)
    )
    pm.Bernoulli(
        "choice_distribution",
        logit_p=utility_left - utility_right,
        observed=df_left["chosen"].values,
        dims="task",
    )

# ---- sample ----

inference_data = pm.sample(
    model=model, draws=_draws, tune=_tune, chains=_chains, cores=_cores,
    random_seed=_seed, return_inferencedata=True, target_accept=0.9,
)

# choice log-likelihood only (for LOO between variants)
pm.compute_log_likelihood(
    inference_data, var_names=["choice_distribution"], model=model, extend_inferencedata=True
)

# arviz 1.1 bug: az.summary with several variables that share a dimension
# mislabels rows (e.g. gamma[china, ...] gets other rows' values), so
# summarise one variable at a time and concatenate.
def summarise(data, var_names, **kwargs):
    import pandas as pd
    return pd.concat([az.summary(data, var_names=[v], **kwargs) for v in var_names])


# ---- diagnostics ----

_vars = ["beta", "delta", "delta_country", "theta", "theta_country", "gamma",
         "beta_interact", "gamma_interact", "alpha_mu", "alpha_sigma",
         "latent_country_mean"]
if _country_specific:
    _vars += ["delta_diff", "theta_diff", "tau_theta"]

summarise(inference_data, var_names=_vars).to_csv(f"{_out_data}_summary.csv")

for var in ["delta_country", "tau_theta", "alpha_sigma"] if _country_specific else ["delta", "alpha_sigma"]:
    az.plot_trace(inference_data, var_names=[var])
    plt.savefig(f"{_out_ql}_trace_{var}.png", bbox_inches="tight")
    plt.close("all")

inference_data.attrs["subsample_frac"] = _subsample_frac
inference_data.attrs["centring"] = _centring
inference_data.attrs["variant"] = _variant
inference_data.to_netcdf(_output)
