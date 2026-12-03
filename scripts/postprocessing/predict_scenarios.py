"""
Scenario-based predictions from the main model posterior.

For each declared scenario, every posterior draw is propagated through the
utility formula (computed directly with xarray; no new MCMC). Value
dimensions are evaluated at each country's own mean, and a varied dimension
at the country's own 10th / 90th percentile (revision item 2: the earlier
z = +/-1.5 on the latent scale was ~7-9 within-sample SDs). Each
scenario is a contrast between two "options" (dicts of non-baseline
attribute -> level; omitted attributes are at their reference level, which
contributes 0 to utility by construction under reference-level coding),
optionally varied across low/high values of one latent value dimension.

Scenarios map onto the paper's four hypotheses:
  H1 (design_{inclusive,neutral,extractive}_vs_{abroad,region}) — can an
      inclusive-design package (cost responsibility on the polluter, high
      engagement, an honest siting rationale) offset local-siting aversion,
      independent of individual values? Three bundles: inclusive (favorable
      on every manipulable attribute), extractive (unfavorable on every
      manipulable attribute — a designed worst case, not a claim about
      real-world prevalence), and neutral (all attributes but vicinity at
      their reference level, i.e. proximity alone with no other design
      intervention). "Locally sited" is a single pooled quantity: P(choose
      your municipality OR your region over the comparator), computed as
      the equal-weight average of the two per-level sigmoid probabilities
      (a card can only realize one vicinity level at a time, so this is a
      mixture over which local level is shown, not a joint attribute
      combination). Two comparators: abroad (the model's reference level)
      and another region (a non-baseline level, also domestic but not
      local to the respondent).
  H2 (proximity_ecol_vs_abroad / proximity_ecol_vs_region, and the
      *_foreign versions) — does proximity aversion narrow as ecological
      orientation increases? Same pooled "locally sited" quantity and two
      comparators as H1, varied across low/high ecological orientation
      instead of design bundle. Computed separately for domestic CO2 and for
      foreign CO2 (foreign CO2 in both options, so each is local vs distant
      siting for that CO2 origin), because of the strong proximity x
      source/purpose interaction. Values do not interact with CO2 origin in
      the model, so the low-high shift is similar for both; the level differs.
  H3 (costs_lreco / costs_galtan / costs_ecol / source_lreco /
      source_galtan / source_ecol / reason_costefficient_lreco /
      reason_costefficient_galtan / reason_costefficient_ecol /
      reason_closesource_lreco / reason_closesource_galtan /
      reason_closesource_ecol) — does each value dimension moderate its
      matching attribute domain (economic/cultural values <-> cost
      responsibility; all three <-> CO2 source/purpose; none <-> siting
      rationale)? costs_ecol is included as a specificity check: H3
      predicts ecol should NOT move cost responsibility (unlike
      lreco/galtan), so a near-null costs_ecol alongside a real source_ecol
      effect is itself evidence for the domain-matching claim, not just a
      completeness addition. reason_* scenarios test both non-baseline
      siting-rationale levels (vs. reference "sparsely-populated"): per the
      theta_reason posteriors, only galtan x "close to source" clearly
      excludes zero — cost-efficient is null-ish for all three dimensions,
      close-to-source is borderline for lreco/galtan and null for ecol — so
      these scenarios are expected to look mostly null throughout,
      consistent with reason not being value-structured. source_* scenarios
      report P(choose domestic CO2 over foreign) — domestic as option A,
      foreign as option B — so that "higher value -> higher P" points the
      same direction as every other H2/H3 panel, and use the "average"
      framing (f=0, pooled across the source/purpose survey conditions —
      see FRAMING_VALUES) since the framing-split version was tried and
      reverted: it added two columns to predictions_values.png without a
      strong enough substantive payoff to justify the added complexity.
  H4 is addressed separately by scripts/tables/country_gap_decomposition.py,
      not by posterior-predictive scenarios.

Positional bias (alpha) is dropped throughout — it is a survey-mechanics
effect (tendency to click the left option) that is not meaningful for
attribute-based predictions.

Run via Snakemake (rule predict_scenarios) or
    python scripts/postprocessing/predict_scenarios.py
Output: output/predictions/prediction_scenarios.txt
        output/predictions/prediction_scenarios.csv
        output/predictions/evaluation_points.csv
"""
import os
import numpy as np
import pandas as pd
import xarray as xr
from datetime import datetime

try:
    idata_path     = snakemake.input.idata
    hcm_input_path = snakemake.input.hcm_input
    out_txt        = snakemake.output.txt
    out_csv        = snakemake.output.csv
    out_points     = snakemake.output.points
except NameError:
    idata_path     = "output/data/inference_main_hybrid_choice.nc"
    hcm_input_path = "data/hcm_input.csv"
    out_txt        = "output/predictions/prediction_scenarios.txt"
    out_csv        = "output/predictions/prediction_scenarios.csv"
    out_points     = "output/predictions/evaluation_points.csv"

os.makedirs(os.path.dirname(out_txt), exist_ok=True)

# ---- scenario declarations ----
# option_a / option_b: dict of attribute -> non-baseline level name (suffix
# only, e.g. "your municipality" for attr_vicinity). Omitted attributes are
# at their reference level (0 contribution). vary_dim in {"lreco", "galtan",
# "ecol", None}; None means a single fixed point (all values at the
# country's own mean), not a low/high contrast.
#
# A scenario's "components" is a list of {option_a, option_b, weight}
# dicts; its P is the weight-average of the per-component sigmoid(delta U).
# Most scenarios have a single component (weight 1.0). H1's "locally sited"
# scenarios pool two components (your municipality / your region, weight
# 0.5 each) to express "choose A over B, where A is whichever local level
# is shown."

ATTR_PREFIX = {
    "engagement":    "attr_engagement",
    "vicinity":      "attr_vicinity",
    "industry":      "attr_industry",
    "costs":         "attr_costs",
    "reason":        "attr_reason",
    "source_purpose": "attr_source_purpose",
}


def levels_of(option):
    """Map {short_attr: level} -> [full dummy-column names]."""
    return [f"{ATTR_PREFIX[attr]}_{level}" for attr, level in option.items()]


def single(option_a, option_b=None):
    return [{"option_a": option_a, "option_b": option_b or {}, "weight": 1.0}]


LOCAL_LEVELS = ["your municipality", "your region"]

# Bundles are benchmarked on the pooled part-worths (main model beta, i.e.
# the cross-country average; revision item 6): the inclusive bundle sets every
# non-location attribute to its most preferred level, the extractive bundle to
# its least preferred level. Omitted attributes are at their reference level,
# which happens to be the most preferred level for industry (waste
# incineration), source/purpose (domestic) and siting rationale (sparsely
# populated), and the least preferred for engagement (inform) and cost
# responsibility (taxpayer):
#   engagement   vote (+0.27)               vs inform (0)
#   costs        polluting industry (+0.65) vs taxpayer (0)
#   industry     waste incineration (0)     vs gas with CCS (-0.08)
#   source       domestic (0)               vs foreign (-0.34)
#   reason       sparsely populated (0)     vs close to source (-0.21)
# The neutral bundle changes nothing but vicinity (all reference levels),
# isolating the pure proximity effect at the country mean.
INCLUSIVE_BUNDLE  = {"costs": "polluting industry", "engagement": "vote"}
EXTRACTIVE_BUNDLE = {"source_purpose": "foreign", "industry": "gas with CCS",
                      "reason": "close to source"}
NEUTRAL_BUNDLE    = {}


def local_components(bundle_extra, option_b):
    """Equal-weight components pooling your municipality / your region as
    the locally-sited option, against a shared comparator option_b."""
    return [
        {"option_a": {"vicinity": lvl, **bundle_extra}, "option_b": option_b, "weight": 0.5}
        for lvl in LOCAL_LEVELS
    ]


SCENARIOS = [
    dict(
        name="proximity_ecol_vs_abroad", hypothesis="H2",
        components=local_components(NEUTRAL_BUNDLE, {}),
        vary_dim="ecol",
    ),
    dict(
        name="proximity_ecol_vs_region", hypothesis="H2",
        components=local_components(NEUTRAL_BUNDLE, {"vicinity": "another region"}),
        vary_dim="ecol",
    ),
    # same with foreign CO2 in BOTH options, so the contrast is local vs
    # distant siting for foreign CO2 (proximity x source/purpose interaction)
    dict(
        name="proximity_ecol_vs_abroad_foreign", hypothesis="H2",
        components=local_components({"source_purpose": "foreign"},
                                    {"source_purpose": "foreign"}),
        vary_dim="ecol",
    ),
    dict(
        name="proximity_ecol_vs_region_foreign", hypothesis="H2",
        components=local_components({"source_purpose": "foreign"},
                                    {"vicinity": "another region", "source_purpose": "foreign"}),
        vary_dim="ecol",
    ),
    dict(
        name="design_inclusive_vs_abroad", hypothesis="H1",
        components=local_components(INCLUSIVE_BUNDLE, {}),
        vary_dim=None,
    ),
    dict(
        name="design_neutral_vs_abroad", hypothesis="H1",
        components=local_components(NEUTRAL_BUNDLE, {}),
        vary_dim=None,
    ),
    dict(
        name="design_extractive_vs_abroad", hypothesis="H1",
        components=local_components(EXTRACTIVE_BUNDLE, {}),
        vary_dim=None,
    ),
    dict(
        name="design_inclusive_vs_region", hypothesis="H1",
        components=local_components(INCLUSIVE_BUNDLE, {"vicinity": "another region"}),
        vary_dim=None,
    ),
    dict(
        name="design_neutral_vs_region", hypothesis="H1",
        components=local_components(NEUTRAL_BUNDLE, {"vicinity": "another region"}),
        vary_dim=None,
    ),
    dict(
        name="design_extractive_vs_region", hypothesis="H1",
        components=local_components(EXTRACTIVE_BUNDLE, {"vicinity": "another region"}),
        vary_dim=None,
    ),
    dict(
        name="costs_lreco", hypothesis="H3",
        components=single({"costs": "polluting industry"}),
        vary_dim="lreco",
    ),
    dict(
        name="costs_galtan", hypothesis="H3",
        components=single({"costs": "polluting industry"}),
        vary_dim="galtan",
    ),
    dict(
        name="costs_ecol", hypothesis="H3",
        components=single({"costs": "polluting industry"}),
        vary_dim="ecol",
    ),
    dict(
        name="source_lreco", hypothesis="H3",
        components=single({}, {"source_purpose": "foreign"}),
        vary_dim="lreco",
    ),
    dict(
        name="source_galtan", hypothesis="H3",
        components=single({}, {"source_purpose": "foreign"}),
        vary_dim="galtan",
    ),
    dict(
        name="source_ecol", hypothesis="H3",
        components=single({}, {"source_purpose": "foreign"}),
        vary_dim="ecol",
    ),
    dict(
        name="reason_costefficient_lreco", hypothesis="H3",
        components=single({"reason": "cost-efficient"}),
        vary_dim="lreco",
    ),
    dict(
        name="reason_costefficient_galtan", hypothesis="H3",
        components=single({"reason": "cost-efficient"}),
        vary_dim="galtan",
    ),
    dict(
        name="reason_costefficient_ecol", hypothesis="H3",
        components=single({"reason": "cost-efficient"}),
        vary_dim="ecol",
    ),
    dict(
        name="reason_closesource_lreco", hypothesis="H3",
        components=single({"reason": "close to source"}),
        vary_dim="lreco",
    ),
    dict(
        name="reason_closesource_galtan", hypothesis="H3",
        components=single({"reason": "close to source"}),
        vary_dim="galtan",
    ),
    dict(
        name="reason_closesource_ecol", hypothesis="H3",
        components=single({"reason": "close to source"}),
        vary_dim="ecol",
    ),
]

Q_LOW, Q_HIGH = 0.10, 0.90  # within-country percentiles of the latent value
FRAMING_F = 0.0             # "average" framing (no source/purpose split)

VALUE_DIMS = {   # short name -> (latent variable, theta variable)
    "lreco":  ("lreco_latent",      "theta_lreco"),
    "galtan": ("galtan_latent",     "theta_galtan"),
    "ecol":   ("socio_ecol_latent", "theta_ecol"),
}

# ---- load posterior ----

print("Loading posterior...")
_vars = (["beta", "gamma", "delta", "delta_country", "beta_interact", "gamma_interact"]
         + [t for _, t in VALUE_DIMS.values()] + [l for l, _ in VALUE_DIMS.values()])
_ds = xr.open_dataset(idata_path, group="posterior")
# optional: socio-ecological x proximity x CO2-origin term (ecol_origin variant)
_vars += [v for v in ("theta_ecol_interact",) if v in _ds]
posterior = _ds[_vars].load()

country_coords = [str(c) for c in posterior["gamma"].country.values]
interact_coords = {str(i) for i in posterior["beta_interact"].prox_source_interact.values}

# country of each respondent (the "individual" coord holds respondent ids)
_country_of = (pd.read_csv(hcm_input_path, usecols=["id", "country"])
               .drop_duplicates("id").set_index("id")["country"])
ind_country = _country_of.loc[posterior["individual"].values].values

# ---- evaluation points ----
# The model centres each latent on its pooled (both-country) mean, per draw:
# z_i = eta_i - mean(eta). Predictions are evaluated at each country's own
# mean of z, and the varied dimension at that country's 10th / 90th
# percentile of z, all computed per posterior draw (so the points carry
# posterior uncertainty about respondents' latent values).

eval_points = {}   # (dim, country) -> {"mean"/"low"/"high": DataArray(chain, draw)}
for dim, (lat, _) in VALUE_DIMS.items():
    z = posterior[lat] - posterior[lat].mean("individual")
    for country in country_coords:
        zc = z.isel(individual=np.where(ind_country == country)[0])
        q = zc.quantile([Q_LOW, Q_HIGH], dim="individual")
        eval_points[(dim, country)] = {
            "mean": zc.mean("individual"),
            "low":  q.sel(quantile=Q_LOW, drop=True),
            "high": q.sel(quantile=Q_HIGH, drop=True),
            "sd":   zc.std("individual"),
        }

# ---- utilities and probabilities ----

def option_utility(levels, country, zpt):
    """Utility of one option relative to the all-baseline reference, for one
    country, with value dimension d at point zpt[d] (DataArray(chain, draw))."""
    u = xr.zeros_like(posterior["delta"])
    prox_level = source_level = None
    for lvl in levels:
        u = u + posterior["beta"].sel(level=lvl) + posterior["gamma"].sel(country=country, level=lvl)
        for dim, (_, th) in VALUE_DIMS.items():
            theta_l = posterior[th].sel(level=lvl)
            if "country" in theta_l.dims:            # country-specific theta
                theta_l = theta_l.sel(country=country)
            u = u + theta_l * zpt[dim]
        if lvl.startswith("attr_vicinity"):
            prox_level = lvl
        if lvl.startswith("attr_source_purpose"):
            source_level = lvl
            u = u + posterior["delta_country"].sel(country=country) * FRAMING_F
    if prox_level and source_level:
        name = f"{prox_level}::{source_level}"
        assert name in interact_coords, name
        u = u + (posterior["beta_interact"].sel(prox_source_interact=name)
                 + posterior["gamma_interact"].sel(country=country, prox_source_interact=name))
        if "theta_ecol_interact" in posterior:   # ecol_origin variant only
            u = u + (posterior["theta_ecol_interact"].sel(country=country, prox_source_interact=name)
                     * zpt["ecol"])
    return u


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


print("Computing scenario probabilities...")
dfs = []
for sc in SCENARIOS:
    z_labels = ("low", "high") if sc["vary_dim"] else ("fixed",)
    for country in country_coords:
        for z_label in z_labels:
            zpt = {d: eval_points[(d, country)]["mean"] for d in VALUE_DIMS}
            if sc["vary_dim"]:
                zpt[sc["vary_dim"]] = eval_points[(sc["vary_dim"], country)][z_label]
            p_total = 0.0
            for comp in sc["components"]:
                du = (option_utility(levels_of(comp["option_a"]), country, zpt)
                      - option_utility(levels_of(comp["option_b"]), country, zpt))
                p_total = p_total + comp["weight"] * sigmoid(du)
            vals = np.asarray(p_total)            # (chain, draw)
            n_chains, n_draws = vals.shape
            dfs.append(pd.DataFrame({
                "chain":      np.repeat(np.arange(n_chains), n_draws),
                "draw":       np.tile(np.arange(n_draws), n_chains),
                "scenario":   sc["name"],
                "hypothesis": sc["hypothesis"],
                "country":    country,
                "z_level":    z_label,
                "prob":       vals.ravel(),
            }))
pred_df = pd.concat(dfs, ignore_index=True)
pred_df.to_csv(out_csv, index=False)
print(f"Saved CSV: {out_csv}")

# evaluation points: posterior medians, in latent units (relative to the
# pooled mean, as in the model) and in within-country SDs from the country mean
ep_rows = []
for (dim, country), pts in eval_points.items():
    for label in ("low", "mean", "high"):
        ep_rows.append({
            "dim": dim, "country": country, "point": label,
            "quantile": {"low": Q_LOW, "mean": np.nan, "high": Q_HIGH}[label],
            "z_latent": float(pts[label].median()),
            "within_country_sd": float(((pts[label] - pts["mean"]) / pts["sd"]).median()),
        })
ep_df = pd.DataFrame(ep_rows)
ep_df.to_csv(out_points, index=False)
print(f"Saved evaluation points: {out_points}")

# ---- helpers ----

def hdi_1d(arr, prob=0.89):
    arr = np.sort(arr)
    n   = len(arr)
    k   = int(np.floor(prob * n))
    widths = arr[k:] - arr[:n - k]
    i = int(np.argmin(widths))
    return float(arr[i]), float(arr[i + k])


def fmt_p(draws, label):
    med    = float(np.median(draws))
    lo, hi = hdi_1d(draws)
    return f"    {label:<36s}  median: {med:.3f}  89% HDI: [{lo:.3f}, {hi:.3f}]"


def fmt_dp(draws, label):
    med    = float(np.median(draws))
    lo, hi = hdi_1d(draws)
    p_pos  = float(np.mean(draws > 0))
    return (
        f"    {label:<36s}  median: {med:+.3f}  89% HDI: [{lo:+.3f}, {hi:+.3f}]"
        f"  P(ΔP > 0): {p_pos:.3f}"
    )


# ---- format output ----

L = []

def hr(char="-"): L.append(char * 70)
def h1(text):     hr("="); L.append(text); hr("=")
def h2(text):     hr("-"); L.append(text); hr("-")
def blank():      L.append("")

h1("Prediction (posterior predictive): scenario probabilities by hypothesis")
L.append(f"Generated : {datetime.now().strftime('%Y-%m-%d %H:%M')}")
L.append(f"Posterior : {idata_path}")
blank()
L.append("Method")
L.append("  Each posterior draw is forwarded through the utility formula (no new MCMC).")
L.append("  Positional bias (alpha) dropped — survey mechanics, not attribute-driven.")
L.append("  Evaluation point: all value dimensions at the country's own mean (per draw).")
L.append(f"  Varied dimension: country's own {Q_LOW:.0%} (low) and {Q_HIGH:.0%} (high) percentile,")
L.append("  other dimensions at the country mean.")
blank()
L.append("Evaluation points (posterior median; z = latent relative to pooled mean;")
L.append("  sd = within-country SDs from the country mean)")
for _, r in ep_df.iterrows():
    L.append(f"    {r.dim:<7}{r.country:<12}{r.point:<5}  z = {r.z_latent:+.3f}   sd = {r.within_country_sd:+.2f}")
blank()

for hyp in sorted({sc["hypothesis"] for sc in SCENARIOS}):
    h1(f"Hypothesis {hyp}")
    blank()
    for sc in [s for s in SCENARIOS if s["hypothesis"] == hyp]:
        h2(f"Scenario: {sc['name']}")
        if len(sc["components"]) == 1:
            comp = sc["components"][0]
            L.append(f"  Option A: {comp['option_a'] or '(all reference levels)'}")
            L.append(f"  Option B: {comp['option_b'] or '(all reference levels)'}")
        else:
            L.append("  Option A (pooled, equal weight):")
            for comp in sc["components"]:
                L.append(
                    f"    weight {comp['weight']:.2f}: "
                    f"A={comp['option_a']}  B={comp['option_b'] or '(all reference levels)'}"
                )
        if sc["vary_dim"]:
            L.append(f"  Varying  : {sc['vary_dim']} (low = country {Q_LOW:.0%} pct, high = {Q_HIGH:.0%} pct)")
        else:
            L.append("  Varying  : none (all values at the country mean)")
        blank()

        for country in country_coords:
            L.append(f"  {country.capitalize()}")
            sub = pred_df[(pred_df.scenario == sc["name"]) & (pred_df.country == country)]
            if sc["vary_dim"]:
                p_lo = sub[sub.z_level == "low"]["prob"].values
                p_hi = sub[sub.z_level == "high"]["prob"].values
                L.append(fmt_p(p_lo, f"P(choose A over B) | {Q_LOW:.0%} pct (low)"))
                L.append(fmt_p(p_hi, f"P(choose A over B) | {Q_HIGH:.0%} pct (high)"))
                L.append(fmt_dp(p_hi - p_lo, "ΔP (high − low)"))
            else:
                p_fixed = sub[sub.z_level == "fixed"]["prob"].values
                L.append(fmt_p(p_fixed, "P(choose A over B)"))
            blank()

hr("=")

output = "\n".join(L)
print(output)
with open(out_txt, "w") as f:
    f.write(output + "\n")
print(f"Saved text summary: {out_txt}")
