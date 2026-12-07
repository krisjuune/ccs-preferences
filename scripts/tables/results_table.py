"""
SI full-results table for one fitted model: every population-level parameter
with posterior mean, SD, HDI, bulk and tail ESS and R-hat, as a LaTeX
longtable (caption below the table).

Models (Snakemake wildcard {model}):
  main             — main hybrid choice model (country-specific delta and
                     theta, partially pooled)
  pooled           — variant with a single delta and theta for both countries
  full_interaction — all two-way attribute interactions

Not listed, but summarised in the caption: individual-level parameters
(latent values, positional-bias offsets) and imputed missing item responses.
Auxiliary non-centred parameters (*_raw) are not listed either; their
transformed versions are.

Run via Snakemake (rule results_table) or
    python scripts/tables/results_table.py main
Output: output/tables/results_{model}.tex
"""
import os
import sys

import arviz as az
import numpy as np
import yaml

try:
    _model      = snakemake.wildcards.model
    _idata_path = snakemake.input[0]
    _out_path   = snakemake.output[0]
    _config     = snakemake.config
except NameError:
    _model = sys.argv[1] if len(sys.argv) > 1 else "main"
    _idata_path = {
        "main":             "output/data/inference_main_hybrid_choice.nc",
        "pooled":           "output/data/inference_country_specific_pooled.nc",
        "full_interaction": "output/data/inference_full_interaction_choice.nc",
    }[_model]
    _out_path = f"output/tables/results_{_model}.tex"
    with open("config.yaml") as fh:
        _config = yaml.safe_load(fh)

PROB = _config["plots"]["ci_width"]
RHAT_FLAG = 1.01
os.makedirs(os.path.dirname(_out_path), exist_ok=True)

MODEL_CAPTION = {
    "main": "the main hybrid choice model (country-specific framing and value "
            "moderation, partially pooled across countries)",
    "pooled": "the model variant with a single framing effect and value "
              "moderation for both countries (robustness check; the main "
              "model, with country-specific framing and value moderation, is "
              "reported in Supplementary Table~\\ref{tab:results-main})",
    "full_interaction": "the model with all two-way attribute interactions "
                        "(single framing effect and value moderation for both "
                        "countries; country deviations on the main effects only)",
}

# ---- display labels ----

ATTR_LABEL = _config["plots"]["attr_labels"]      # attr_* -> display name
LEVEL_TEXT = {
    "metal and cement production": "Metal \\& cement",
    "gas with CCS": "Gas with CCS",
}
COUNTRY = {"china": "China", "switzerland": "Switzerland"}
VALUE = {"lreco": "Socio-economic", "galtan": "Socio-cultural",
         "socio_ecol": "Socio-ecological", "ecol": "Socio-ecological"}


def level_label(name):
    """attr_engagement_consult -> 'Engagement: Consult'; a::b -> 'A × B'."""
    if "::" in name:
        return " $\\times$ ".join(level_label(p) for p in name.split("::"))
    attr = max((a for a in ATTR_LABEL if name.startswith(a + "_")), key=len)
    lvl = name[len(attr) + 1:]
    lvl = LEVEL_TEXT.get(lvl, lvl[:1].upper() + lvl[1:])
    return f"{ATTR_LABEL[attr]}: {lvl}"


# ---- load ----

idata = az.from_netcdf(_idata_path)
post = idata.posterior.to_dataset()
n_chains, n_draws = post.sizes["chain"], post.sizes["draw"]
n_div = int(idata.sample_stats.to_dataset()["diverging"].sum())


def stats(da):
    """Per-element statistics of a DataArray (chain, draw, *dims)."""
    hdi = az.hdi(da, prob=PROB)
    return {
        "mean":  da.mean(("chain", "draw")),
        "sd":    da.std(("chain", "draw")),
        "lo":    hdi.sel(ci_bound="lower"),
        "hi":    hdi.sel(ci_bound="upper"),
        "ess_b": az.ess(da, method="bulk"),
        "ess_t": az.ess(da, method="tail"),
        "rhat":  az.rhat(da),
    }


def num(x):
    return f"{x:.2f}".replace("-", "$-$")


listed_rhat, listed_ess = [], []   # over the listed parameters, for the caption


def row(label, s, idx):
    v = {k: float(a.values[idx]) if a.ndim else float(a.values) for k, a in s.items()}
    listed_rhat.append(v["rhat"])
    listed_ess.append(v["ess_b"])
    rhat = f"{v['rhat']:.3f}"
    if v["rhat"] > RHAT_FLAG:
        rhat = f"\\textbf{{{rhat}}}"
    return (f"\\quad {label} & {num(v['mean'])} & {v['sd']:.2f} & "
            f"[{num(v['lo'])}, {num(v['hi'])}] & {v['ess_b']:.0f} & "
            f"{v['ess_t']:.0f} & {rhat} \\\\")


def rows_by_level(var, sel=None, label_dim="level"):
    """Rows for a variable indexed by one label dimension (after sel)."""
    da = post[var] if sel is None else post[var].sel(sel)
    s = stats(da)
    return [row(level_label(str(l)), s, (i,)) for i, l in enumerate(da[label_dim].values)]


def scalar_rows(items):
    """items: list of (label, DataArray without extra dims)."""
    return [row(label, stats(da), ()) for label, da in items]


# ---- groups (title, rows); variables absent from a model are skipped ----

groups = []
has = lambda v: v in post
country_specific = has("theta_diff")              # main model only
interact_dim = "prox_source_interact" if has("gamma_interact") else "interact"

groups.append(("Attribute effects, cross-country average ($\\beta$)", rows_by_level("beta")))
for c in post["gamma"].country.values:
    groups.append((f"Country deviation, {COUNTRY[str(c)]} ($\\gamma_c$)",
                   rows_by_level("gamma", {"country": c})))

if has("beta_interact"):
    title = ("Proximity $\\times$ source/purpose interaction ($\\beta^{\\text{int}}$)"
             if interact_dim == "prox_source_interact"
             else "Two-way attribute interactions ($\\beta^{\\text{int}}$)")
    groups.append((title, rows_by_level("beta_interact", label_dim=interact_dim)))
if has("gamma_interact"):
    for c in post["gamma_interact"].country.values:
        groups.append((f"Interaction, country deviation, {COUNTRY[str(c)]} ($\\gamma^{{\\text{{int}}}}_c$)",
                       rows_by_level("gamma_interact", {"country": c}, label_dim=interact_dim)))

# framing
if country_specific:
    groups.append(("Framing ($\\delta$)", scalar_rows(
        [("Cross-country average ($\\delta$)", post["delta"]),
         ("Switzerland $-$ China ($\\Delta\\delta$)", post["delta_diff"])]
        + [(f"{COUNTRY[str(c)]} ($\\delta_c$)", post["delta_country"].sel(country=c))
           for c in post["delta_country"].country.values])))
else:
    groups.append(("Framing ($\\delta$)", scalar_rows([("Framing effect ($\\delta$)", post["delta"])])))

# value moderation
if has("theta"):                                    # main and pooled: (value, level)
    for v in post["theta"].value.values:
        name = VALUE[str(v)]
        if country_specific:
            groups.append((f"Value moderation, {name.lower()}, cross-country average ($\\theta$)",
                           rows_by_level("theta", {"value": v})))
            groups.append((f"Value moderation, {name.lower()}, Switzerland $-$ China ($\\Delta\\theta$)",
                           rows_by_level("theta_diff", {"value": v})))
            for c in post["theta_country"].country.values:
                groups.append((f"Value moderation, {name.lower()}, {COUNTRY[str(c)]} ($\\theta_c$)",
                               rows_by_level("theta_country", {"country": c, "value": v})))
        else:
            groups.append((f"Value moderation, {name.lower()} ($\\theta$)",
                           rows_by_level("theta", {"value": v})))
else:                                               # full interaction: theta_<dim>(level)
    for v in ("lreco", "galtan", "ecol"):
        groups.append((f"Value moderation, {VALUE[v].lower()} ($\\theta$)",
                       rows_by_level(f"theta_{v}")))
if has("tau_theta"):
    groups.append(("Scale of country differences in value moderation ($\\tau$)", scalar_rows(
        [(VALUE[str(v)], post["tau_theta"].sel(value=v)) for v in post["tau_theta"].value.values])))

# positional bias and measurement model
groups.append(("Left-choice positional bias ($\\alpha_i$)", scalar_rows(
    [("Mean ($\\alpha_\\mu$)", post["alpha_mu"]), ("SD ($\\alpha_\\sigma$)", post["alpha_sigma"])])))
meas = []
for v, var in (("lreco", "lambda_lreco"), ("galtan", "lambda_galtan"), ("ecol", "lambda_ecol")):
    for k in range(post[var].shape[-1]):
        meas.append((f"{VALUE[v]}, item {k + 2} ($\\lambda$)", post[var].isel({post[var].dims[-1]: k})))
meas.append(("Residual SD ($\\sigma$)", post["likert_sigma"]))
groups.append(("Measurement model", scalar_rows(meas)))

# ---- individual-level parameters and imputations: caption summary ----

hidden = [v for v in post.data_vars
          if v.endswith("_latent") or v == "alpha_raw" or v.endswith("_unobserved")]
max_rhat = max(float(az.rhat(post[v]).max()) for v in hidden)
min_ess = min(float(az.ess(post[v], method="bulk").min()) for v in hidden)
print(f"{_model}: individual-level max R-hat {max_rhat:.3f}, min bulk ESS {min_ess:.0f}; "
      f"{n_div} divergences")

# ---- LaTeX ----

pct = f"{PROB:.0%}".replace("%", "\\%")
# mention the bold flag only when a listed value actually exceeds it
flag_note = (f" (values $>{RHAT_FLAG}$ in bold)"
             if any(r > RHAT_FLAG for r in listed_rhat) else "")
header = ("Parameter & Mean & SD & " + pct + " HDI & ESS$_\\text{bulk}$ & "
          "ESS$_\\text{tail}$ & $\\hat{R}$ \\\\")
caption = (
    f"\\caption{{Full results for {MODEL_CAPTION[_model]}. Effects are on the "
    "utility (log-odds) scale, relative to each attribute's reference level. "
    f"Posterior mean, SD and {pct} highest-density interval; ESS: bulk and tail "
    "effective sample size; $\\hat{R}$: rank-normalised split $\\hat{R}$"
    f"{flag_note}. Across the listed parameters, $\\hat{{R}} \\leq {max(listed_rhat):.3f}$ "
    f"and bulk ESS $\\geq {min(listed_ess):.0f}$. "
    "Not listed: individual-level parameters "
    "(latent values, positional-bias offsets) and imputed missing item "
    f"responses; across these, $\\hat{{R}} \\leq {max_rhat:.3f}$ and bulk "
    f"ESS $\\geq {min_ess:.0f}$. {n_chains} chains of {n_draws:,} draws; "
    f"{n_div} divergent transitions.}}"
)
label = f"\\label{{tab:results-{_model.replace('_', '-')}}}"   # e.g. tab:results-full-interaction

L = [
    f"% Generated by scripts/tables/results_table.py ({_model})",
    "% Requires: booktabs, longtable",
    "",
    "{\\footnotesize",
    "\\setlength{\\tabcolsep}{4pt}",
    "\\setlength{\\LTcapwidth}{\\textwidth}",   # full-width caption (default 4in)
    "\\begin{longtable}{lrrlrrr}",
    "\\toprule", header, "\\midrule", "\\endfirsthead", "",
    "\\multicolumn{7}{l}{\\textit{\\small Table~\\thetable\\ continued}} \\\\[2pt]",
    "\\toprule", header, "\\midrule", "\\endhead", "",
    "\\midrule",
    "\\multicolumn{7}{r}{\\textit{\\small Continued on next page}} \\\\",
    "\\endfoot", "",
    "\\bottomrule",
    "\\addlinespace[8pt]",                    # space between table and caption
    "% caption below the table: in the last-page foot, so it is printed once",
    caption, label,
    "\\endlastfoot",
]
for i, (title, rows) in enumerate(groups):
    if i:
        L.append("\\addlinespace[6pt]")
    L.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{title}}}}} \\\\*")
    L.append("\\addlinespace[2pt]")
    L.extend(rows)
L += ["", "\\end{longtable}", "}"]

with open(_out_path, "w") as fh:
    fh.write("\n".join(L) + "\n")
print(f"Saved: {_out_path} ({sum(len(r) for _, r in groups)} parameters)")
