"""
Design-levels robustness check (revision item 6).

The main design predictions (predict_scenarios.py) build the most / least
preferred designs from the POOLED part-worths. The two countries do not rank
every attribute's levels the same way, so this script rebuilds the designs
from each country's OWN most / least preferred levels and checks whether the
China-Switzerland difference in the design effect survives.

Utilities come from the per-country total effects already used by the
figures (direct + value composition, i.e. at each country's mean value
profile, as in the main predictions):
  * posteriors_country_total.csv        — every non-vicinity level
  * posteriors_interact_conditional.csv — vicinity x CO2 origin (totals,
                                          relative to abroad with domestic CO2)
A design option A = locally sited (your municipality / your region, equal
weight) + design levels; option B = comparator (abroad / another region),
all other attributes at reference levels. P = mean over the two local levels
of logistic(U_A - U_B), per posterior draw. Average framing (f = 0).

Check: the pooled designs rebuilt this way must reproduce the main
predictions (prediction_scenarios.csv).

Outputs:
  output/predictions/design_robustness_scenarios.csv  (same format as
      prediction_scenarios.csv, H1 scenarios with country-specific designs)
  output/predictions/design_robustness_levels.csv     (levels chosen per
      country and design)
  output/tables/design_robustness.tex                 (SI table: design
      effects per country and the Switzerland - China difference)
"""
import os

import numpy as np
import pandas as pd

try:
    total_path  = snakemake.input.country_total
    cond_path   = snakemake.input.interact_cond
    main_path   = snakemake.input.main_predictions
    out_csv     = snakemake.output.scenarios
    out_levels  = snakemake.output.levels
    out_tex     = snakemake.output.table
    hdi_prob    = snakemake.config["plots"]["ci_width"]
except NameError:
    total_path  = "output/data/posteriors_country_total.csv"
    cond_path   = "output/data/posteriors_interact_conditional.csv"
    main_path   = "output/predictions/prediction_scenarios.csv"
    out_csv     = "output/predictions/design_robustness_scenarios.csv"
    out_levels  = "output/predictions/design_robustness_levels.csv"
    out_tex     = "output/tables/design_robustness.tex"
    hdi_prob    = 0.89

for path in (out_csv, out_levels, out_tex):
    os.makedirs(os.path.dirname(path), exist_ok=True)

COUNTRIES = ["china", "switzerland"]
LOCAL = ["attr_vicinity_your municipality", "attr_vicinity_your region"]
COMPARATORS = {"abroad": "attr_vicinity_abroad", "region": "attr_vicinity_another region"}

# design attributes: reference level first (utility 0 by construction)
ATTRIBUTES = {
    "engagement":     ["attr_engagement_inform", "attr_engagement_consult", "attr_engagement_vote"],
    "costs":          ["attr_costs_taxpayer", "attr_costs_polluting industry"],
    "industry":       ["attr_industry_waste incineration", "attr_industry_metal and cement production",
                       "attr_industry_gas with CCS"],
    "source_purpose": ["attr_source_purpose_domestic", "attr_source_purpose_foreign"],
    "reason":         ["attr_reason_sparsely-populated", "attr_reason_close to source",
                       "attr_reason_cost-efficient"],
}
# pooled designs as in predict_scenarios.py (omitted attributes = reference)
POOLED = {
    "inclusive":  {"engagement": "attr_engagement_vote", "costs": "attr_costs_polluting industry"},
    "neutral":    {},
    "extractive": {"source_purpose": "attr_source_purpose_foreign",
                   "industry": "attr_industry_gas with CCS",
                   "reason": "attr_reason_close to source"},
}

# ---- load utilities: dict[country][level] -> np.ndarray over (chain, draw) ----

tot = pd.read_csv(total_path)
tot = tot[(tot["model"] == "hybrid") & (tot["framing"] == "average")]
tot = tot.sort_values(["country", "level", "chain", "draw"])
U = {c: {lvl: g["value"].to_numpy() for lvl, g in tot[tot["country"] == c].groupby("level")}
     for c in COUNTRIES}
n_draws = len(next(iter(U["china"].values())))
for c in COUNTRIES:
    for levels in ATTRIBUTES.values():
        U[c][levels[0]] = np.zeros(n_draws)       # reference levels

cond = pd.read_csv(cond_path)
cond = cond[(cond["interaction"] == "prox_source") & (cond["country"].isin(COUNTRIES))]
cond = cond.sort_values(["country", "framing", "conditioning_level", "chain", "draw"])
# vicinity utility by CO2 origin, relative to abroad with domestic CO2
V = {(c, f, lvl): g["value"].to_numpy()
     for (c, f, lvl), g in cond.groupby(["country", "framing", "conditioning_level"])}

draw_index = tot[tot["country"] == "china"].drop_duplicates(["chain", "draw"])[["chain", "draw"]]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def design_prob(country, design, comparator):
    """P(choose locally sited design over the comparator), per draw."""
    foreign = design.get("source_purpose") == "attr_source_purpose_foreign"
    u_rest = sum((U[country][lvl] for att, lvl in design.items() if att != "source_purpose"),
                 np.zeros(n_draws))
    u_b = V[(country, "domestic", COMPARATORS[comparator])]
    p = np.zeros(n_draws)
    for loc in LOCAL:
        # vicinity + CO2 origin (incl. their interaction) for option A
        u_a = V[(country, "foreign" if foreign else "domestic", loc)] + u_rest
        p += 0.5 * sigmoid(u_a - u_b)
    return p


# ---- country-specific designs: each country's own most / least preferred ----

def own_design(country, best):
    design, rows = {}, []
    for att, levels in ATTRIBUTES.items():
        med = {lvl: np.median(U[country][lvl]) for lvl in levels}
        pick = max(med, key=med.get) if best else min(med, key=med.get)
        if pick != levels[0]:
            design[att] = pick
        rows.append({"country": country, "design": "inclusive" if best else "extractive",
                     "attribute": att, "level": pick, "median_utility": round(med[pick], 3)})
    return design, rows

COUNTRY_DESIGNS, level_rows = {}, []
for c in COUNTRIES:
    best, r1 = own_design(c, True)
    worst, r2 = own_design(c, False)
    COUNTRY_DESIGNS[c] = {"inclusive": best, "neutral": {}, "extractive": worst}
    level_rows += r1 + r2
pd.DataFrame(level_rows).to_csv(out_levels, index=False)

# ---- check against the main predictions (pooled designs) ----

main = pd.read_csv(main_path)
for c in COUNTRIES:
    for name, design in POOLED.items():
        for comp in COMPARATORS:
            p = design_prob(c, design, comp)
            ref = main[(main["scenario"] == f"design_{name}_vs_{comp}") & (main["country"] == c)]
            ref = ref.sort_values(["chain", "draw"])["prob"].to_numpy()
            assert np.allclose(p, ref, atol=1e-6), (c, name, comp, np.abs(p - ref).max())
print("Pooled designs reproduce prediction_scenarios.csv")

# ---- country-specific predictions ----

rows = []
for c in COUNTRIES:
    for name, design in COUNTRY_DESIGNS[c].items():
        for comp in COMPARATORS:
            p = design_prob(c, design, comp)
            rows.append(pd.DataFrame({
                "chain": draw_index["chain"].to_numpy(), "draw": draw_index["draw"].to_numpy(),
                "scenario": f"design_{name}_vs_{comp}", "hypothesis": "H1",
                "country": c, "z_level": "fixed", "prob": p,
            }))
robust = pd.concat(rows, ignore_index=True)
robust.to_csv(out_csv, index=False)

# ---- design effects and the Switzerland - China difference ----

def hdi(x, prob=hdi_prob):
    x = np.sort(x); n = len(x); k = int(np.floor(prob * n))
    i = int(np.argmin(x[k:] - x[:n - k]))
    return x[i], x[i + k]

def fmt(x):
    m = np.median(x); lo, hi = hdi(x)
    s = f"{100*m:.1f} [{100*lo:.1f}, {100*hi:.1f}]"
    return s.replace("-", "$-$")

def probs(source, c, name, comp):
    if source == "pooled":
        return design_prob(c, POOLED[name], comp)
    return design_prob(c, COUNTRY_DESIGNS[c][name], comp)

effects = []   # (definition, comparison, effect label, per-country arrays)
for source in ("pooled", "country"):
    for comp in COMPARATORS:
        p = {c: {n: probs(source, c, n, comp) for n in POOLED} for c in COUNTRIES}
        for label, f in (("Favourable $-$ baseline", lambda d: d["inclusive"] - d["neutral"]),
                         ("Baseline $-$ unfavourable", lambda d: d["neutral"] - d["extractive"])):
            eff = {c: f(p[c]) for c in COUNTRIES}
            effects.append((source, comp, label, eff))

comp_label = {"abroad": "vs siting abroad", "region": "vs another domestic region"}
src_label = {"pooled": "Pooled design levels (main text)",
             "country": "Country-specific design levels"}

L = [
    "% Generated by scripts/postprocessing/predict_designs_country.py",
    "% Requires: booktabs",
    "\\begin{table}[ht]",
    "\\centering",
    "\\small",
    "\\begin{tabular}{llccc}",
    "\\toprule",
    "Comparison & Effect & China & Switzerland & Switzerland $-$ China \\\\",
    "\\midrule",
]
for source in ("pooled", "country"):
    L.append(f"\\multicolumn{{5}}{{l}}{{\\textit{{{src_label[source]}}}}} \\\\")
    for s_, comp, label, eff in effects:
        if s_ != source:
            continue
        L.append(" & ".join([
            f"\\quad {comp_label[comp]}", label,
            fmt(eff["china"]), fmt(eff["switzerland"]),
            fmt(eff["switzerland"] - eff["china"]),
        ]) + " \\\\")
    if source == "pooled":
        L.append("\\addlinespace[4pt]")
L += ["\\bottomrule", "\\end{tabular}",
    "\\caption{Design-levels robustness check. Effect of the favourable and unfavourable "
    "designs (most and least preferred level of each attribute) on the probability of choosing local siting (percentage points), with "
    "designs built from the pooled part-worths (as in the main text) or from each "
    "country's own most and least preferred levels. Effects are relative to the "
    "baseline design (all reference levels); probabilities at each country's mean "
    "value profile. Median and " + f"{hdi_prob:.0%}".replace("%", "\\%") + " HDI.}",
    "\\label{tab:design_robustness}",
    "\\end{table}"]
with open(out_tex, "w") as fh:
    fh.write("\n".join(L) + "\n")

# ---- console summary ----
print("\nCountry-specific design levels:")
print(pd.DataFrame(level_rows).pivot_table(index=["design", "attribute"], columns="country",
                                           values="level", aggfunc="first").to_string())
print("\nDesign effects (pp), median [HDI]:")
for s_, comp, label, eff in effects:
    print(f"  {s_:<8}{comp:<7}{label.replace('$-$', '-'):<30}"
          f"CN {fmt(eff['china']).replace('$-$','-'):<22}CH {fmt(eff['switzerland']).replace('$-$','-'):<22}"
          f"CH-CN {fmt(eff['switzerland'] - eff['china']).replace('$-$','-')}")
print(f"\nSaved {out_csv}, {out_levels}, {out_tex}")
