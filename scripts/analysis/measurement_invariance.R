# Cross-national measurement invariance of the three value dimensions
# (revision item 3).
#
# Multi-group CFA (China vs Switzerland) on the nine items used by the HCM
# measurement model (data/hcm_input.csv, one row per respondent, items on the
# 0-1 scale, reverse-coding already applied):
#   lreco      =~ lreco_3 + lreco_1 + lreco_2   # lreco_3 first: marker item (lreco_1 is a poor marker)
#   galtan     =~ galtan_1 + galtan_2 + galtan_3            (galtan_3 = net-zero question)
#   socio_ecol =~ socio_ecological_1 + _2 + _3              (_3 = climate worry)
#
# Steps: configural -> metric (equal loadings) -> scalar (equal loadings and
# intercepts). If scalar fails, score tests on the scalar model identify the
# intercept constraints to release (partial scalar invariance).
#
# Main estimator: MLR with FIML for missing item responses (same respondents
# as the HCM). Robustness: items as ordered categorical, WLSMV (pairwise).
#
# Decision rule (Chen 2007): a step holds if dCFI >= -0.010 and
# dRMSEA <= +0.015 (and dSRMR <= +0.030 for metric, +0.010 for scalar).
#
# Outputs:
#   output/tables/measurement_invariance.txt  (full report)
#   output/tables/measurement_invariance.tex  (SI table: fit by step)

suppressPackageStartupMessages(library(lavaan))

dir.create("output/tables", showWarnings = FALSE, recursive = TRUE)
out_txt <- "output/tables/measurement_invariance.txt"
out_tex <- "output/tables/measurement_invariance.tex"

# ---- data ----

d <- read.csv("data/hcm_input.csv")
items <- c(
  "lreco_1", "lreco_2", "lreco_3",
  "galtan_1", "galtan_2", "galtan_3",
  "socio_ecological_1", "socio_ecological_2", "socio_ecological_3"
)
d <- d[!duplicated(d$id), c("id", "country", items)]
d$country <- factor(d$country, levels = c("china", "switzerland"))

model <- "
  lreco      =~ lreco_3 + lreco_1 + lreco_2   # lreco_3 first: marker item (lreco_1 is a poor marker)
  galtan     =~ galtan_1 + galtan_2 + galtan_3
  socio_ecol =~ socio_ecological_1 + socio_ecological_2 + socio_ecological_3
"

sink(out_txt, split = TRUE)
cat("Measurement invariance: China vs Switzerland\n")
cat("Respondents:", nrow(d), "\n")
print(table(d$country))
cat("\nMissing item responses per item:\n")
print(colSums(is.na(d[items])))

# ---- MLR / FIML ----

fit_step <- function(equal, ...) {
  cfa(model, data = d, group = "country", estimator = "MLR",
      missing = "ml", group.equal = equal, ...)
}

fits <- list(
  configural = fit_step(character(0)),
  metric     = fit_step("loadings"),
  scalar     = fit_step(c("loadings", "intercepts"))
)

fit_measures <- c("chisq.scaled", "df.scaled", "pvalue.scaled",
                  "cfi.robust", "tli.robust", "rmsea.robust", "srmr")
fit_tab <- function(fits) {
  t(sapply(fits, function(f) fitMeasures(f, fit_measures)))
}

cat("\n== Fit by step (MLR, FIML) ==\n")
tab_mlr <- fit_tab(fits)
print(round(tab_mlr, 3))

cat("\nScaled chi-square difference tests:\n")
print(lavTestLRT(fits$configural, fits$metric, fits$scalar))

delta <- function(tab, a, b) {
  c(dCFI   = tab[b, "cfi.robust"]   - tab[a, "cfi.robust"],
    dRMSEA = tab[b, "rmsea.robust"] - tab[a, "rmsea.robust"],
    dSRMR  = tab[b, "srmr"]         - tab[a, "srmr"])
}
cat("\nChanges in fit:\n")
cat("metric - configural:", round(delta(tab_mlr, "configural", "metric"), 3), "\n")
cat("scalar - metric:    ", round(delta(tab_mlr, "metric", "scalar"), 3), "\n")

# ---- partial scalar: release intercepts flagged by score tests ----

score_intercepts <- function(fit) {
  st <- lavTestScore(fit)$uni
  pt <- parTable(fit)
  # map constraint labels (.pX. == .pY.) back to the item intercept
  lhs_ids <- as.integer(sub("^\\.p(\\d+)\\.$", "\\1", st$lhs))
  st$item <- pt$lhs[lhs_ids]
  st$op   <- pt$op[lhs_ids]
  st <- st[st$op == "~1", ]
  st[order(-st$X2), c("item", "X2", "df", "p.value")]
}

cat("\n== Score tests for intercept equality constraints (scalar model) ==\n")
sc <- score_intercepts(fits$scalar)
print(sc, row.names = FALSE)

# release intercepts one at a time (largest score first) until the
# scalar-vs-metric change meets the cutoffs, keeping at least two
# invariant intercepts per factor
released <- character(0)
partial <- fits$scalar
factor_of <- function(item) sub("_\\d+$", "", sub("socio_ecological", "socio_ecol", item))
tab_partial <- NULL
repeat {
  tab_tmp <- fit_tab(list(metric = fits$metric, partial = partial))
  dl <- delta(tab_tmp, "metric", "partial")
  if (dl["dCFI"] >= -0.010 && dl["dRMSEA"] <= 0.015 && dl["dSRMR"] <= 0.010) break
  sc_now <- score_intercepts(partial)
  sc_now <- sc_now[!(sc_now$item %in% released), ]
  can_release <- sapply(sc_now$item, function(it) {
    f <- factor_of(it)
    sum(factor_of(items) == f) - sum(factor_of(released) == f) - 1 >= 2
  })
  sc_now <- sc_now[can_release, ]
  if (nrow(sc_now) == 0) break
  released <- c(released, sc_now$item[1])
  partial <- fit_step(c("loadings", "intercepts"),
                      group.partial = paste0(released, " ~ 1"))
}
fits$partial_scalar <- partial
tab_mlr <- fit_tab(fits)

cat("\nPartial scalar model: released intercepts:",
    if (length(released)) paste(released, collapse = ", ") else "(none)", "\n")
cat("partial scalar - metric:",
    round(delta(tab_mlr, "metric", "partial_scalar"), 3), "\n")

# ---- loadings, intercepts, reliability per country (configural) ----

cat("\n== Standardised loadings by country (configural) ==\n")
ss <- standardizedSolution(fits$configural)
lam <- ss[ss$op == "=~", c("group", "lhs", "rhs", "est.std")]
lam$country <- levels(d$country)[lam$group]
print(reshape(lam[, c("country", "lhs", "rhs", "est.std")], idvar = c("lhs", "rhs"),
              timevar = "country", direction = "wide"), row.names = FALSE, digits = 3)

cat("\n== Item intercepts by country (configural, 0-1 item scale) ==\n")
pe <- parameterEstimates(fits$configural)
nu <- pe[pe$op == "~1" & pe$lhs %in% items, c("group", "lhs", "est")]
nu$country <- levels(d$country)[nu$group]
print(reshape(nu[, c("country", "lhs", "est")], idvar = "lhs",
              timevar = "country", direction = "wide"), row.names = FALSE, digits = 3)

cat("\n== Composite reliability (omega) by country (configural) ==\n")
omega <- function(fit) {
  ss <- standardizedSolution(fit)
  res <- list()
  for (g in unique(ss$group)) {
    for (f in c("lreco", "galtan", "socio_ecol")) {
      l <- ss$est.std[ss$group == g & ss$op == "=~" & ss$lhs == f]
      res[[length(res) + 1]] <- data.frame(
        country = levels(d$country)[g], factor = f,
        omega = sum(l)^2 / (sum(l)^2 + sum(1 - l^2)))
    }
  }
  do.call(rbind, res)
}
print(omega(fits$configural), row.names = FALSE, digits = 3)

cat("\n== Latent means (Switzerland relative to China = 0), partial scalar model ==\n")
pe_p <- parameterEstimates(fits$partial_scalar, standardized = TRUE)
lm_p <- pe_p[pe_p$op == "~1" & pe_p$lhs %in% c("lreco", "galtan", "socio_ecol") & pe_p$group == 2,
             c("lhs", "est", "se", "pvalue")]
print(lm_p, row.names = FALSE, digits = 3)
lv_p <- pe_p[pe_p$op == "~~" & pe_p$lhs == pe_p$rhs & pe_p$lhs %in% c("lreco", "galtan", "socio_ecol"),
             c("group", "lhs", "est")]
lv_p$country <- levels(d$country)[lv_p$group]
cat("Latent variances:\n")
print(lv_p[, c("country", "lhs", "est")], row.names = FALSE, digits = 3)

# ---- robustness: ordinal items, WLSMV ----

cat("\n== Robustness: ordered items, WLSMV (pairwise deletion) ==\n")
d_ord <- d
for (it in items) d_ord[[it]] <- ordered(round(d_ord[[it]], 2))
fit_ord <- function(equal) {
  cfa(model, data = d_ord, group = "country", estimator = "WLSMV",
      ordered = items, missing = "pairwise", parameterization = "theta",
      group.equal = equal)
}
fits_ord <- tryCatch(list(
  configural = fit_ord(character(0)),
  metric     = fit_ord("loadings"),
  scalar     = fit_ord(c("loadings", "thresholds"))
), error = function(e) { cat("WLSMV failed:", conditionMessage(e), "\n"); NULL })
tab_ord <- NULL
if (!is.null(fits_ord)) {
  ord_measures <- c("chisq.scaled", "df.scaled", "pvalue.scaled",
                    "cfi.scaled", "tli.scaled", "rmsea.scaled", "srmr")
  tab_ord <- t(sapply(fits_ord, function(f) fitMeasures(f, ord_measures)))
  print(round(tab_ord, 3))
  cat("metric - configural: dCFI", round(tab_ord["metric", "cfi.scaled"] - tab_ord["configural", "cfi.scaled"], 3),
      " dRMSEA", round(tab_ord["metric", "rmsea.scaled"] - tab_ord["configural", "rmsea.scaled"], 3), "\n")
  cat("scalar - metric:     dCFI", round(tab_ord["scalar", "cfi.scaled"] - tab_ord["metric", "cfi.scaled"], 3),
      " dRMSEA", round(tab_ord["scalar", "rmsea.scaled"] - tab_ord["metric", "rmsea.scaled"], 3), "\n")
}
sink()

# ---- SI table ----

fmt <- function(x, d = 3) {
  out <- formatC(x, format = "f", digits = d)
  gsub("-", "$-$", out, fixed = TRUE)
}
step_labels <- c(configural = "Configural",
                 metric     = "Metric (equal loadings)",
                 scalar     = "Scalar (equal loadings and intercepts)")
step_labels_ord <- c(configural = "Configural",
                     metric     = "Metric (equal loadings)",
                     scalar     = "Scalar (equal loadings and thresholds)")
prev <- c(configural = NA, metric = "configural", scalar = "metric")

panel_rows <- function(tab, labels, cfi, rmsea) {
  rows <- character(0)
  for (s in names(labels)) {
    r <- tab[s, ]
    if (is.na(prev[s])) {
      dl <- rep("---", 3)
    } else {
      dl <- fmt(c(r[cfi] - tab[prev[s], cfi],
                  r[rmsea] - tab[prev[s], rmsea],
                  r["srmr"] - tab[prev[s], "srmr"]))
    }
    rows <- c(rows, paste0(
      "\\quad ", labels[s], " & ", formatC(r["chisq.scaled"], format = "f", digits = 1),
      " & ", round(r["df.scaled"]),
      " & ", fmt(r[cfi]), " & ", fmt(r[rmsea]), " & ", fmt(r["srmr"]),
      " & ", paste(dl, collapse = " & "), " \\\\"))
  }
  rows
}

released_txt <- if (length(released)) {
  gsub("_", "\\\\_", paste(released, collapse = ", "))
} else "none"
dpart <- delta(tab_mlr, "metric", "partial_scalar")

L <- c(
  "% Generated by scripts/analysis/measurement_invariance.R",
  "% Requires: booktabs",
  "\\begin{table}[ht]",
  "\\centering",
  "\\footnotesize",
  paste0(
    "\\caption{Cross-national measurement invariance of the three value dimensions ",
    "(multi-group CFA, China vs.\\ Switzerland, all nine items; three correlated factors). ",
    "Panel A: items treated as continuous, MLR estimation with FIML for missing responses ",
    "(robust CFI and RMSEA). Panel B: items treated as ordinal, WLSMV estimation with ",
    "pairwise deletion (scaled CFI and RMSEA). $\\Delta$: change from the previous step. ",
    "A step is commonly taken to hold if $\\Delta$CFI $\\geq -0.010$ and ",
    "$\\Delta$RMSEA $\\leq 0.015$ \\citep{chen2007}. ",
    "Releasing the intercepts with the largest score tests (", released_txt, ") ",
    "does not establish partial scalar invariance ($\\Delta$CFI relative to metric $= ",
    sprintf("%.3f", dpart["dCFI"]), "$).}"),
  "\\label{tab:measurement_invariance}",
  "\\begin{tabular}{lrrrrrrrr}",
  "\\toprule",
  "Model & $\\chi^2$ & df & CFI & RMSEA & SRMR & $\\Delta$CFI & $\\Delta$RMSEA & $\\Delta$SRMR \\\\",
  "\\midrule",
  "\\multicolumn{9}{l}{\\textit{A. Continuous items (MLR, FIML)}} \\\\",
  panel_rows(tab_mlr, step_labels, "cfi.robust", "rmsea.robust")
)
if (!is.null(tab_ord)) {
  L <- c(L,
    "\\addlinespace[4pt]",
    "\\multicolumn{9}{l}{\\textit{B. Ordinal items (WLSMV)}} \\\\",
    panel_rows(tab_ord, step_labels_ord, "cfi.scaled", "rmsea.scaled"))
}
L <- c(L, "\\bottomrule", "\\end{tabular}", "\\end{table}")
writeLines(L, out_tex)
cat("Saved:", out_txt, "and", out_tex, "\n")
