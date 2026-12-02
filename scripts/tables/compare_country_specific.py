"""
Compare the pooled and country-specific variants of
country_specific_choice_model.py (revision item 1).

Reports:
  1. Framing: delta per country and delta_diff (CH - CN); implied
     foreign-vs-domestic part-worth under source vs purpose framing per
     country, for both variants.
  2. Values: tau_theta, and every theta_diff[value, level] whose 89% HDI
     excludes 0; theta per country expressed per within-country SD of the
     latent value, for both variants.
  3. How much the shared parameters (beta, gamma) move between the variants.
  4. PSIS-LOO comparison of the two variants.

Writes a plain-text report plus a long CSV of the per-country theta effects.
"""
import os

import arviz as az
import numpy as np
import pandas as pd

try:
    _in_pooled  = snakemake.input.pooled
    _in_country = snakemake.input.country
    _out_txt    = snakemake.output.txt
    _out_csv    = snakemake.output.csv
    _hdi_prob   = snakemake.config["plots"]["ci_width"]
except NameError:
    _in_pooled  = "output/data/inference_country_specific_pooled.nc"
    _in_country = "output/data/inference_country_specific_country.nc"
    _out_txt    = "output/tables/compare_country_specific.txt"
    _out_csv    = "output/tables/compare_country_specific_theta.csv"
    _hdi_prob   = 0.89

os.makedirs(os.path.dirname(_out_txt), exist_ok=True)

idata = {
    "pooled":  az.from_netcdf(_in_pooled),
    "country": az.from_netcdf(_in_country),
}
post = {k: v.posterior for k, v in idata.items()}

lines = []
def out(s=""):
    lines.append(s)
    print(s)

def summ(da):
    """mean and HDI of a 0-d (chain, draw) DataArray -> formatted string"""
    x = da.values.ravel()
    lo, hi = az.hdi(x, prob=_hdi_prob)
    return f"{x.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"

def hdi_excludes_zero(x):
    lo, hi = az.hdi(np.asarray(x).ravel(), prob=_hdi_prob)
    return lo > 0 or hi < 0

attrs = idata["country"].attrs
out(f"Country-specific vs pooled delta/theta  (HDI {_hdi_prob:.0%})")
out(f"subsample_frac={attrs.get('subsample_frac')}, centring={attrs.get('centring')}, "
    f"respondents={post['country'].sizes['individual']}, "
    f"draws={post['country'].sizes['chain']}x{post['country'].sizes['draw']}")
out()

# ---- 1. framing ----
out("== 1. Framing (delta) ==")
pc = post["country"]
out(f"delta (mean of countries)  pooled : {summ(post['pooled']['delta'])}")
out(f"delta (mean of countries)  country: {summ(pc['delta'])}")
for cty in pc["country"].values:
    out(f"delta[{cty:<11}]          country: {summ(pc['delta_country'].sel(country=cty))}")
out(f"delta_diff (CH - CN)                : {summ(pc['delta_diff'])}")
out()

# foreign vs domestic part-worth: beta + gamma_c + delta_c * f, f = +0.5
# source framing, -0.5 purpose framing (framing categories: purpose, source).
# Evaluated at the proximity baseline (abroad), i.e. no prox x source terms.
lvl = "attr_source_purpose_foreign"
out(f"Foreign vs domestic part-worth (at proximity = abroad, values at country mean):")
out(f"{'':<14}{'framing':<9}{'pooled':<28}{'country':<28}")
for cty in pc["country"].values:
    for fr, fval in (("source", 0.5), ("purpose", -0.5)):
        row = []
        for v in ("pooled", "country"):
            p = post[v]
            pw = (p["beta"].sel(level=lvl) + p["gamma"].sel(country=cty, level=lvl)
                  + p["delta_country"].sel(country=cty) * fval)
            row.append(summ(pw))
        out(f"{cty:<14}{fr:<9}{row[0]:<28}{row[1]:<28}")
out()

# ---- 2. values ----
out("== 2. Value moderation (theta) ==")
for v in pc["value"].values:
    out(f"tau_theta[{v:<10}]: {summ(pc['tau_theta'].sel(value=v))}")
out()

td = pc["theta_diff"]
flagged = []
for v in td.value.values:
    for l in td.level.values:
        x = td.sel(value=v, level=l)
        if hdi_excludes_zero(x.values):
            flagged.append((v, l, summ(x)))
out(f"theta_diff (CH - CN) with HDI excluding 0: {len(flagged)} of {td.sizes['value'] * td.sizes['level']}")
for v, l, s in flagged:
    out(f"  {v:<11}{l:<50}{s}")
out()

# per-country theta in units of the within-country SD of the latent value,
# so effects are comparable between countries with different value spreads
# country membership of each individual is not stored in the trace; look it
# up from the input data by respondent id
df = pd.read_csv("data/hcm_input.csv").drop_duplicates("id").set_index("id")["country"]

rows = []
for variant, p in post.items():
    ind_country = df.loc[p["individual"].values].values
    for cty in p["country"].values:
        sel = ind_country == cty
        for v, lat in zip(("lreco", "galtan", "socio_ecol"),
                          ("lreco_latent", "galtan_latent", "socio_ecol_latent")):
            sd = p[lat].isel(individual=np.where(sel)[0]).std("individual")
            eff = p["theta_country"].sel(country=cty, value=v) * sd
            for l in p["level"].values:
                x = eff.sel(level=l).values.ravel()
                lo, hi = az.hdi(x, prob=_hdi_prob)
                rows.append(dict(variant=variant, country=cty, value=v, level=l,
                                 mean=x.mean(), hdi_low=lo, hdi_high=hi))
theta_df = pd.DataFrame(rows)
theta_df.to_csv(_out_csv, index=False)

wide = theta_df.pivot_table(index=["value", "level"], columns=["variant", "country"], values="mean")
_abbr = {"china": "CN", "switzerland": "CH"}
wide.columns = [f"{a}_{_abbr[b]}" for a, b in wide.columns]
out("theta per 1 within-country SD (posterior mean):")
out(wide.round(3).to_string())
out()

# ---- 3. shared parameter shifts ----
out("== 3. Shift in shared parameters (country - pooled posterior mean) ==")
for name in ("beta", "gamma"):
    d = post["country"][name].mean(("chain", "draw")) - post["pooled"][name].mean(("chain", "draw"))
    sd = post["pooled"][name].std(("chain", "draw"))
    z = (d / sd).values.ravel()
    out(f"{name:<6} max |shift| = {np.abs(d.values).max():.3f}  "
        f"(max |shift| / pooled posterior SD = {np.abs(z).max():.2f})")
    top = (abs(d) / sd).to_series().sort_values(ascending=False).head(5)
    for idx, val in top.items():
        out(f"    {str(idx):<70} shift/SD = {val:.2f}")
out()

# ---- 4. LOO ----
out("== 4. PSIS-LOO (choice likelihood) ==")
try:
    cmp = az.compare({k: v for k, v in idata.items()}, var_name="choice_distribution")
    out(cmp.round(2).to_string())
except Exception as e:  # noqa: BLE001
    out(f"LOO failed: {e}")

with open(_out_txt, "w") as fh:
    fh.write("\n".join(lines) + "\n")
