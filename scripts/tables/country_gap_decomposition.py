"""
H4 country-gap decomposition table.

Quantifies how much of the Switzerland-China gap in preference is
compositional (explained by the two countries having different distributions
of latent values) versus residual/direct, for every attribute level where H3
found credible value-moderation (proximity/ecol; cost responsibility/lreco+
galtan; CO2 origin/all three) plus siting rationale as a specificity check
(H3 found no credible moderation there, so little compositional explanation
is the expected result, not a null finding to explain away).

For each level, per posterior draw:
  gap_direct = value_switzerland - value_china   (posteriors_country.csv:
               beta + gamma, i.e. the direct country effect only)
  gap_total  = value_switzerland - value_china   (posteriors_country_total.csv:
               beta + gamma + indirect, i.e. direct + value-composition effect)
  pct_explained = 1 - gap_total / gap_direct     (how much the indirect/
               value-composition term narrows the direct gap)

Reports median + 89% HDI for gap_direct, gap_total, and pct_explained (the
per-draw ratio, which propagates uncertainty properly).

Run: python scripts/tables/country_gap_decomposition.py
Output: output/tables/country_gap_decomposition.tex
"""
import os
import numpy as np
import pandas as pd

try:
    direct_path = snakemake.input.country
    total_path  = snakemake.input.country_total
    cond_path   = snakemake.input.interact_cond
    out_path    = snakemake.output[0]
except NameError:
    direct_path = "output/data/posteriors_country.csv"
    total_path  = "output/data/posteriors_country_total.csv"
    cond_path   = "output/data/posteriors_interact_conditional.csv"
    out_path    = "output/tables/country_gap_decomposition.tex"

os.makedirs(os.path.dirname(out_path), exist_ok=True)

GROUPS = [
    ("Proximity, domestic CO\\textsubscript{2}", {
        "attr_vicinity_another region":    "Another region",
        "attr_vicinity_your region":       "Your region",
        "attr_vicinity_your municipality": "Your municipality",
    }),
    ("Cost responsibility", {
        "attr_costs_polluting industry": "Polluting industry",
    }),
    ("Source / Purpose", {
        "attr_source_purpose_foreign": "Foreign",
    }),
    ("Siting rationale", {
        "attr_reason_close to source": "Close to source",
        "attr_reason_cost-efficient":  "Cost-efficient",
    }),
]
LEVEL_DISPLAY = {lvl: lbl for _, levels in GROUPS for lvl, lbl in levels.items()}
LEVEL_ORDER   = list(LEVEL_DISPLAY.keys())


def hdi_1d(arr, prob=0.89):
    arr = np.sort(arr)
    n   = len(arr)
    k   = int(np.floor(prob * n))
    widths = arr[k:] - arr[:n - k]
    i = int(np.argmin(widths))
    return float(arr[i]), float(arr[i + k])


def load_gap(path):
    """Return {level: np.ndarray of gap draws (switzerland - china)}."""
    df = pd.read_csv(path)
    df = df[
        (df["model"] == "hybrid")
        & (df["framing"] == "average")
        & (df["level"].isin(LEVEL_ORDER))
    ]
    wide = df.pivot_table(
        index=["level", "chain", "draw"], columns="country", values="value"
    ).reset_index()
    gaps = {}
    for level in LEVEL_ORDER:
        sub = wide[wide["level"] == level]
        gaps[level] = (sub["switzerland"] - sub["china"]).to_numpy()
    return gaps


print("Loading posteriors...")
direct_gaps = load_gap(direct_path)
total_gaps  = load_gap(total_path)

# ---- proximity with foreign CO2 ----
# With reference coding, the proximity part-worths above (beta + gamma) are
# the effects for domestic CO2. For foreign CO2 the proximity effect relative
# to siting abroad (also foreign CO2) adds the proximity x source/purpose
# interaction. posteriors_interact_conditional.csv holds TOTAL effects
# (direct + value composition, relative to abroad with domestic CO2), so the
# foreign total gap is level_foreign - abroad_foreign (the source/purpose
# terms cancel). The value-composition term for proximity is the same for
# both CO2 origins (theta has no interaction with CO2 origin), so
# direct = total - (total - direct)_domestic.

PROX_LEVELS = list(GROUPS[0][1].keys())

cond = pd.read_csv(cond_path)
cond = cond[(cond["interaction"] == "prox_source") & (cond["country"] != "pooled")]
cond_wide = cond.pivot_table(
    index=["chain", "draw"], columns=["framing", "conditioning_level", "country"], values="value"
).sort_index()

def cond_gap(framing, level, relative_to_abroad):
    v = {c: cond_wide[(framing, level, c)] for c in ("china", "switzerland")}
    if relative_to_abroad:
        v = {c: v[c] - cond_wide[(framing, "attr_vicinity_abroad", c)] for c in v}
    return (v["switzerland"] - v["china"]).to_numpy()

for level in PROX_LEVELS:
    # check: domestic rows of the interaction file = total effects above
    assert np.allclose(cond_gap("domestic", level, False), total_gaps[level], atol=1e-6), level
    indirect = total_gaps[level] - direct_gaps[level]
    key = level + "::foreign"
    total_gaps[key]  = cond_gap("foreign", level, True)
    direct_gaps[key] = total_gaps[key] - indirect

GROUPS.insert(1, ("Proximity, foreign CO\\textsubscript{2}",
                  {lvl + "::foreign": lbl for lvl, lbl in GROUPS[0][1].items()}))

# ---- build LaTeX ----

def fmt(x, dec=2):
    return f"{x:.{dec}f}"


def fmt_hdi(draws, dec=2):
    med    = np.median(draws)
    lo, hi = hdi_1d(draws)
    return f"{fmt(med, dec)} [{fmt(lo, dec)}, {fmt(hi, dec)}]"


L = []
L.append("% Generated by scripts/tables/country_gap_decomposition.py")
L.append("% Requires: booktabs")
L.append("")
CAPTION = []  # placed below the table
CAPTION.append("\\caption{H4: Switzerland--China gap (Switzerland $-$ China), direct vs.\\ "
                "total (direct + value-composition) effect, for the attribute levels H3 "
                "identifies as credibly value-moderated, plus siting rationale as a "
                "specificity check. Gaps are on the utility scale, relative to each "
                "attribute's reference level; proximity is relative to siting abroad "
                "with the same CO\\textsubscript{2} origin. Median and 89\\% HDI across "
                "posterior draws. \\% explained is the per-draw reduction "
                "$1 - \\text{gap}_\\text{total} / \\text{gap}_\\text{direct}$, shown "
                "only where the direct gap's HDI excludes zero (otherwise the ratio is "
                "unstable).}")
CAPTION.append("\\label{tab:country_gap_decomposition}")

L.append("\\begin{table}")
L.append("\\centering")
L.append("\\small")
L.append("\\begin{tabular}{lccc}")
L.append("\\toprule")
L.append("Level & Direct gap & Total gap & \\% explained \\\\")
L.append("\\midrule")

first_group = True
for title, levels in GROUPS:
    if not first_group:
        L.append("\\addlinespace[3pt]")
    first_group = False
    L.append(f"\\multicolumn{{4}}{{l}}{{\\textit{{{title}}}}} \\\\")
    for level, label in levels.items():
        g_direct = direct_gaps[level]
        g_total  = total_gaps[level]
        d_lo, d_hi = hdi_1d(g_direct)
        if d_lo <= 0 <= d_hi:
            # no credible direct gap: the ratio is unstable and not meaningful
            pct_cell = "---"
        else:
            pct_draws = 1.0 - (g_total / g_direct)
            pct_med   = np.median(pct_draws)
            pct_lo, pct_hi = hdi_1d(pct_draws)
            pct_cell = f"{fmt(100 * pct_med, 1)}\\% [{fmt(100 * pct_lo, 1)}, {fmt(100 * pct_hi, 1)}]"
        L.append(" & ".join([
            f"\\quad {label}",
            fmt_hdi(g_direct).replace("-", "$-$"),
            fmt_hdi(g_total).replace("-", "$-$"),
            pct_cell.replace("-", "$-$") if pct_cell != "---" else pct_cell,
        ]) + " \\\\")

L.append("\\bottomrule")
L.append("\\end{tabular}")
L.extend(CAPTION)
L.append("\\end{table}")

output = "\n".join(L)
with open(out_path, "w") as f:
    f.write(output + "\n")
print(f"Saved: {out_path}")
