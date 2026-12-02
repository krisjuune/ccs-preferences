library(tidyverse)
library(patchwork)
library(ggdist)
library(yaml)

config        <- read_yaml("config.yaml")
plt           <- config$plots
value_colours <- unlist(plt$value_colours)
design_colours <- unlist(plt$design_colours)
country_shapes <- unlist(plt$country_shapes)   # China filled, Switzerland hollow
slab_alpha   <- plt$slab_alpha
slab_alpha_f <- plt$slab_alpha_framing
point_size   <- plt$point_size
point_alpha  <- plt$point_alpha
ci_width     <- plt$ci_width
base_size    <- plt$base_size
fig_width    <- plt$fig_width
fig_width_w  <- plt$fig_width_wide
dpi_val      <- plt$dpi

# save the current plot as .png and, if plots$save_svg is on, also as .svg
save_svg <- isTRUE(plt$save_svg)
save_fig <- function(png_path, width, height, svg = save_svg) {
  ggsave(png_path, width = width, height = height, dpi = dpi_val, bg = "white")
  if (svg) {
    ggsave(sub("\\.png$", ".svg", png_path), width = width, height = height, bg = "white")
  }
}

# ---- load data ----

pred_data <- read_csv(
  "output/predictions/prediction_scenarios.csv",
  show_col_types = FALSE
) |>
  mutate(
    country_label = factor(
      recode(country, china = "China", switzerland = "Switzerland"),
      levels = c("China", "Switzerland")
    )
  )

country_order <- rev(levels(pred_data$country_label))

dim_display <- c(
  "lreco"  = "Socio-economic",
  "galtan" = "Socio-cultural",
  "ecol"   = "Socio-ecological"
)

# One base hue per value dimension (consistent with plot_value_distributions.R):
# lreco = blue, galtan = orange, ecol = green. Higher z is always plotted
# opaque (full slab_alpha) and lower z faded (slab_alpha_framing) — this
# already lines up with "more left" (lreco), "more GAL/alternative"
# (galtan), and "more ecological" (ecol) for this model's latent-variable
# sign convention, so no per-dimension flipping is needed. Points/intervals
# use the same full-saturation colour and point_alpha at both z-levels —
# only the slab (density) fades, so the summary stats stay legible.
dim_base_colour <- c(
  "lreco"  = value_colours[["lreco"]],
  "galtan" = value_colours[["galtan"]],
  "ecol"   = value_colours[["socio_ecol"]]
)

comparison_labels <- c(
  "vs_abroad" = "Local siting vs siting abroad",
  "vs_region" = "Local siting vs siting in another domestic region"
)
comparison_order <- unname(comparison_labels)

comparison_label_from_scenario <- function(scenario) {
  factor(
    if_else(str_detect(scenario, "_vs_abroad$"),
            comparison_labels[["vs_abroad"]], comparison_labels[["vs_region"]]),
    levels = comparison_order
  )
}

# ---- shared halfeye-by-z-level plot (used by H2 and H3 figures) ----
# Two overlapping distributions per row: low z (faded slab) vs high z
# (opaque slab), same full-saturation colour and point_alpha for both so
# the point/interval summary is never faded. `data` must have a `dim`
# column (one of "lreco", "galtan", "ecol") so each row's hue is looked up
# from dim_base_colour — this is what lets H3's multi-dimension figures
# show a different hue per facet.
#
# The real fill/colour is rendered via scale_*_identity() (no legend,
# since a single legend can't represent multiple facet hues at once — the
# facet strip / caption explain hue). A separate dummy layer with a fixed
# neutral grey provides the Low/High legend, which is about opacity only.

z_labels <- c("Low (10th percentile)", "High (90th percentile)")

plot_by_z <- function(data, x_lab, facet_var = NULL, facet_ncol = 1, legend_title = NULL,
                       facet_rows = NULL, facet_cols = NULL,
                       x_breaks = c(0, 0.25, 0.5, 0.75, 1), x_limits = c(0, 1),
                       x_limits_by_col = NULL) {
  # x_limits applies to every panel; x_limits_by_col (named list: facet_cols
  # level -> c(lo, hi)) overrides it per column. Draws outside the window
  # are kept for the density estimate and only clipped when drawn.
  data <- data |>
    mutate(fill_hex = dim_base_colour[dim])

  # low / high = 10th / 90th percentile of the value within each country
  # (other values at the country mean); see predict_scenarios.py
  legend_data <- tibble(
    z_label = factor(z_labels, levels = z_labels),
    x = -1,
    y = country_order[1]
  )

  p <- ggplot(
    data,
    aes(x = prob, y = country_label, group = interaction(country_label, z_level),
        shape = country_label)
  ) +
    stat_halfeye(
      data           = \(d) filter(d, z_level == "low"),
      mapping        = aes(fill = fill_hex, colour = fill_hex),
      point_fill     = "white",   # hollow marker for Switzerland (shape 21)
      stroke         = 1.3,
      slab_alpha     = slab_alpha_f,
      scale          = 0.45,
      point_alpha    = point_alpha,
      interval_alpha = point_alpha,
      point_size     = point_size,
      .width         = ci_width,
      point_interval = median_hdi,
      slab_colour    = NA
    ) +
    stat_halfeye(
      data           = \(d) filter(d, z_level == "high"),
      mapping        = aes(fill = fill_hex, colour = fill_hex),
      point_fill     = "white",   # hollow marker for Switzerland (shape 21)
      stroke         = 1.3,
      slab_alpha     = slab_alpha,
      scale          = 0.45,
      point_alpha    = point_alpha,
      interval_alpha = point_alpha,
      point_size     = point_size,
      .width         = ci_width,
      point_interval = median_hdi,
      slab_colour    = NA
    ) +
    geom_vline(xintercept = 0.5, linetype = "dashed", colour = "grey40", linewidth = 0.5) +
    scale_fill_identity(guide = "none") +
    scale_colour_identity(guide = "none") +
    scale_shape_manual(values = country_shapes, guide = "none") +
    geom_point(
      data        = legend_data,
      mapping     = aes(x = x, y = y, alpha = z_label),
      inherit.aes = FALSE,
      colour      = "grey30",
      size        = point_size,
      na.rm       = TRUE
    ) +
    scale_alpha_manual(
      name   = legend_title,
      values = setNames(c(slab_alpha_f, 1), z_labels),
      guide  = guide_legend(override.aes = list(size = 5))
    ) +
    scale_y_discrete(limits = country_order) +
    labs(x = x_lab, y = NULL) +
    theme_classic(base_size = base_size) +
    theme(
      panel.grid.major.x   = element_line(colour = "grey92", linewidth = 0.4),
      strip.text           = ggtext::element_markdown(face = "bold", size = base_size,
                                                      halign = 0.5, lineheight = 1.1),
      strip.background     = element_blank(),
      legend.position      = "bottom",
      legend.justification = "center",
      plot.margin          = margin(10, 20, 10, 10)
    )

  x_scale <- function(limits) {
    scale_x_continuous(
      limits = limits,
      breaks = x_breaks,
      labels = scales::percent_format(accuracy = 1),
      oob    = scales::oob_keep    # keep draws outside the window
    )
  }

  if (!is.null(facet_rows) || !is.null(facet_cols)) {
    p <- p + facet_grid(
      rows     = if (!is.null(facet_rows)) vars(.data[[facet_rows]]) else NULL,
      cols     = if (!is.null(facet_cols)) vars(.data[[facet_cols]]) else NULL,
      # wrap long strip labels; markdown strips need <br> rather than \n
      # (CO<sub>2</sub> markup is shortened while wrapping so it counts as "CO2")
      labeller = as_labeller(function(x) {
        x |>
          str_replace_all(fixed("CO<sub>2</sub>"), "CO\u2082") |>
          str_wrap(18) |>
          str_replace_all(fixed("CO\u2082"), "CO<sub>2</sub>") |>
          str_replace_all(fixed("\n"), "<br>")
      }),
      scales   = if (!is.null(x_limits_by_col)) "free_x" else "fixed"
    )
  } else if (!is.null(facet_var)) {
    p <- p + facet_wrap(vars(.data[[facet_var]]), ncol = facet_ncol)
  }

  if (!is.null(x_limits_by_col)) {
    # one scale per facet column (free_x facet_grid indexes x scales by column)
    col_levels <- levels(factor(data[[facet_cols]]))
    p <- p + x_scale(x_limits) +
      ggh4x::facetted_pos_scales(x = lapply(col_levels, function(lv) {
        x_scale(if (!is.null(x_limits_by_col[[lv]])) x_limits_by_col[[lv]] else x_limits)
      }))
  } else {
    p <- p + x_scale(x_limits)
  }
  p
}

# ==== H2: proximity x ecological orientation ====
# Pooled "locally sited" quantity (your municipality or your region, equal
# weight), same as H1. Two panels: vs. abroad and vs. another region.
# (A vicinity x source_purpose x country crossed version — domestic vs.
# foreign CO2 as rows — was tried and reverted: the ecol-conditioning effect
# was essentially identical either way, a null result not directly relevant
# to H2. See predict_scenarios.py's H2 docstring note.)

h2_data <- pred_data |>
  filter(scenario %in% c("proximity_ecol_vs_abroad", "proximity_ecol_vs_region")) |>
  mutate(
    dim               = "ecol",
    comparison_label  = comparison_label_from_scenario(scenario)
  )

plot_by_z(h2_data, "Predicted probability of choosing local siting",
          facet_var = "comparison_label", facet_ncol = 2,
          legend_title = "Socio-ecological values",
          x_breaks = c(0.25, 0.5, 0.75), x_limits = c(0.25, 0.75)) +
  theme(panel.spacing.x = unit(1.5, "lines"))

save_fig("output/plots/predictions_proximity.png", width = fig_width_w, height = 4)

# ==== H1: inclusive design (inclusive / neutral / extractive bundle) ====
# Forest-plot layout: rows = bundles (labelled on the left of panel a), two
# panels (vs abroad / vs another domestic region) and each bundle's
# attribute levels in a table on the right sharing the rows. Within a row,
# China (filled marker) and Switzerland (hollow marker) sit side by side
# and are labelled directly, so nothing depends on colour. The comparison
# option is described in the figure caption. Single pooled P per country and bundle, at
# the country mean of all values; "locally sited" pools your municipality /
# your region (predict_scenarios.py's local_components()).

bundle_colours <- c(
  # display labels; scenario names and colour keys keep inclusive /
  # neutral / extractive (favourable / baseline / unfavourable = most / least preferred level of each attribute)
  "Favourable"  = design_colours[["inclusive"]],
  "Baseline"        = design_colours[["neutral"]],
  "Unfavourable" = design_colours[["extractive"]]
)
bundle_order   <- names(bundle_colours)                       # top to bottom
bundle_y       <- setNames(rev(seq_along(bundle_order)), bundle_order)
country_offset <- c("China" = 0.17, "Switzerland" = -0.17)
y_lim          <- c(0.45, 3.7)
row_labels     <- paste0("<span style='color:", bundle_colours[bundle_order], "'><b>",
                         bundle_order, "</b></span>")

design_cols <- unname(unlist(plt$attr_labels)[c("attr_engagement", "attr_costs",
                                                "attr_industry", "attr_source_purpose",
                                                "attr_reason")])

# make_design_figure(): panels (a) vs abroad, (b) vs another domestic region,
# (c) table of design levels. `pred` has the H1 scenario rows (format of
# prediction_scenarios.csv); `design_table` has columns row + design_cols
# (one row per design; cells may contain "\n" for country-specific levels).
x_window <- c(0.15, 0.85)   # design figures: zoomed probability axis

make_design_figure <- function(pred, design_table, out_path, table_width = 1.6,
                               svg = save_svg) {

  h1_data <- pred |>
    filter(hypothesis == "H1", z_level == "fixed") |>
    mutate(
      country_label = factor(recode(country, china = "China", switzerland = "Switzerland"),
                             levels = c("China", "Switzerland")),
      bundle = factor(
        case_when(
          str_detect(scenario, "^design_inclusive")  ~ "Favourable",
          str_detect(scenario, "^design_neutral")    ~ "Baseline",
          str_detect(scenario, "^design_extractive") ~ "Unfavourable"
        ),
        levels = bundle_order
      ),
      comparison_label = comparison_label_from_scenario(scenario),
      y = bundle_y[as.character(bundle)] + country_offset[as.character(country_label)]
    )

  h1_summary <- h1_data |>
    group_by(bundle, country_label, comparison_label, y) |>
    median_hdi(prob, .width = ci_width) |>
    ungroup()

  design_panel <- function(comp, tag, show_rows = FALSE) {
    d <- filter(h1_data, comparison_label == comp)
    s <- filter(h1_summary, comparison_label == comp) |>
      mutate(
        # country label left of the interval, unless it would run past the
        # left edge of the window (~0.9 pp per character at this size)
        on_right = .lower - 0.015 - 0.009 * nchar(as.character(country_label)) < x_window[1],
        label_x  = if_else(on_right, .upper + 0.015, .lower - 0.015),
        label_hj = if_else(on_right, 0, 1)
      )
    ggplot(d, aes(x = prob, y = y)) +
      geom_vline(xintercept = 0.5, linetype = "dashed", colour = "grey40", linewidth = 0.5) +
      stat_slab(
        aes(fill = bundle, group = interaction(bundle, country_label)),
        orientation = "horizontal", slab_alpha = slab_alpha_f, colour = NA
      ) +
      # ggdist point-interval (as in the other figures) so marker and line
      # sizes match; linewidth 6 = top of interval_size_domain -> drawn at 1.4
      geom_pointinterval(
        data = s,
        aes(x = prob, xmin = .lower, xmax = .upper, y = y,
            colour = bundle, shape = country_label),
        point_size = point_size, point_fill = "white", stroke = 1.3,
        linewidth = 6, inherit.aes = FALSE
      ) +
      # white background so the label stays legible over the 50% line
      geom_label(
        data = s, aes(x = label_x, y = y, label = country_label, hjust = label_hj),
        size = base_size * 0.22, colour = "grey30", fill = "white",
        linewidth = 0, label.padding = unit(0.1, "lines"), label.r = unit(0, "lines"),
        inherit.aes = FALSE
      ) +
      scale_fill_manual(values = bundle_colours, guide = "none") +
      scale_colour_manual(values = bundle_colours, guide = "none") +
      scale_shape_manual(values = country_shapes, guide = "none") +
      scale_x_continuous(
        breaks = c(0.25, 0.5, 0.75),
        labels = scales::percent_format(accuracy = 1)
      ) +
      # zoom without dropping draws from the densities
      coord_cartesian(xlim = x_window, expand = FALSE) +
      scale_y_continuous(
        limits = y_lim, expand = c(0, 0),
        breaks = if (show_rows) bundle_y[bundle_order] else NULL,
        labels = if (show_rows) row_labels else NULL
      ) +
      labs(title = paste0("(", tag, ") ", str_remove(comp, "^Local siting ")),
           x = "Predicted probability of choosing local siting", y = NULL) +
      theme_classic(base_size = base_size) +
      theme(
        panel.grid.major.x = element_line(colour = "grey92", linewidth = 0.4),
        axis.line.y        = element_blank(),
        axis.ticks.y       = element_blank(),
        axis.text.y        = ggtext::element_markdown(size = base_size * 0.9, hjust = 1,
                                                      margin = margin(r = 8)),
        plot.title         = element_text(face = "bold", size = base_size, hjust = 0.5),
        plot.margin        = margin(5, 10, 5, 5)
      )
  }

  p_abroad <- design_panel(comparison_labels[["vs_abroad"]], "a", show_rows = TRUE)
  p_region <- design_panel(comparison_labels[["vs_region"]], "b")

  table_long <- design_table |>
    pivot_longer(-row, names_to = "column", values_to = "value") |>
    mutate(
      column = factor(column, levels = design_cols),
      y      = bundle_y[row],
      # pre-wrapped (country-specific) cells keep their own line breaks
      label  = if_else(str_detect(value, "\n"), value, str_wrap(value, 12))
    )

  p_table <- ggplot(table_long, aes(x = column, y = y)) +
    geom_text(aes(label = label), colour = "grey15",
              size = base_size * 0.24, lineheight = 0.9) +
    scale_x_discrete(position = "top", labels = function(x) str_wrap(x, 12)) +
    scale_y_continuous(limits = y_lim, expand = c(0, 0), breaks = NULL) +
    labs(title = "(c) Design attributes") +
    theme_void(base_size = base_size) +
    theme(
      plot.title      = element_text(face = "bold", size = base_size, hjust = 0.5,
                                     margin = margin(b = 8)),
      axis.text.x.top = element_text(face = "bold", size = base_size * 0.8,
                                     margin = margin(b = 6), vjust = 0),
      plot.margin     = margin(5, 5, 5, 20)
    )

  p_abroad + p_region + p_table +
    plot_layout(widths = c(1, 1, table_width), axis_titles = "collect")

  save_fig(out_path, width = fig_width_w * (1 + 0.15 * table_width / 1.6),
           height = 5.5, svg = svg)
}

# ---- main figure: designs from the pooled part-worths ----
# Must match INCLUSIVE_BUNDLE / EXTRACTIVE_BUNDLE in predict_scenarios.py
# (omitted attributes at their reference level). Location is given by the
# panel titles; the comparison option is described in the figure caption.

design_table <- tribble(
  ~row,              ~v1,      ~v2,                  ~v3,                  ~v4,        ~v5,
  "Favourable",  "Vote",   "Polluting industry", "Waste incineration", "Domestic", "Sparsely populated",
  "Baseline",        "Inform", "Taxpayer",           "Waste incineration", "Domestic", "Sparsely populated",
  "Unfavourable", "Inform", "Taxpayer",           "Gas with CCS",       "Foreign",  "Close to source"
) |>
  rename_with(~ design_cols, starts_with("v"))

make_design_figure(pred_data, design_table, "output/plots/predictions_design.png")

# ---- SI: design-levels robustness (each country's own most / least
# preferred levels; predict_designs_country.py) ----

level_display <- c(
  "attr_engagement_inform"                    = "Inform",
  "attr_engagement_consult"                   = "Consult",
  "attr_engagement_vote"                      = "Vote",
  "attr_costs_taxpayer"                       = "Taxpayer",
  "attr_costs_polluting industry"             = "Polluting industry",
  "attr_industry_waste incineration"          = "Waste incineration",
  "attr_industry_metal and cement production" = "Metal & cement",
  "attr_industry_gas with CCS"                = "Gas with CCS",
  "attr_source_purpose_domestic"              = "Domestic",
  "attr_source_purpose_foreign"               = "Foreign",
  "attr_reason_sparsely-populated"            = "Sparsely populated",
  "attr_reason_close to source"               = "Close to source",
  "attr_reason_cost-efficient"                = "Cost-efficient"
)
attr_col <- setNames(design_cols, c("engagement", "costs", "industry", "source_purpose", "reason"))

robust_levels <- read_csv("output/predictions/design_robustness_levels.csv",
                          show_col_types = FALSE) |>
  mutate(level = level_display[level]) |>
  pivot_wider(names_from = country, values_from = c(level, median_utility)) |>
  mutate(
    row   = recode(design, inclusive = "Favourable", extractive = "Unfavourable"),
    value = if_else(level_china == level_switzerland, level_china,
                    paste0("China: ", level_china, "\nSwitzerland: ", level_switzerland)),
    column = attr_col[attribute]
  ) |>
  select(row, column, value)

robust_table <- bind_rows(
  robust_levels,
  design_table |> filter(row == "Baseline") |>
    pivot_longer(-row, names_to = "column", values_to = "value")
) |>
  pivot_wider(names_from = column, values_from = value) |>
  select(row, all_of(design_cols))

robust_pred <- read_csv("output/predictions/design_robustness_scenarios.csv",
                        show_col_types = FALSE)

make_design_figure(robust_pred, robust_table,
                   "output/plots/supp_figs/predictions_design_robustness.png",
                   table_width = 2.1, svg = FALSE)   # SI figure: png only

# ==== H3: domain-matching — CO2 origin, cost responsibility & siting ====
# rationale (both non-baseline levels) x all three value dimensions,
# combined into one grid (rows = value dimension, columns = the specific
# level being tested). Cost responsibility and both siting-rationale levels
# have all three dimensions tested (costs_ecol and the reason_* scenarios
# are specificity checks: H3 predicts ecol should NOT move cost
# responsibility, and no dimension should move siting rationale), so every
# column lines up for a direct side-by-side comparison — the domain-
# matching pattern (each attribute moves only with its hypothesised
# dimension(s), or not at all) is visible at a glance. Column titles name
# the level being compared (vs. reference), not the attribute, since that's
# more informative at a glance. Domestic CO2 is pooled across the
# source/purpose framing survey condition (a framing-split version was
# tried and reverted — see predict_scenarios.py's H3 docstring note). Per
# the theta_reason posteriors neither reason level is credibly non-zero for
# any dimension except galtan x close-to-source (borderline), so both
# reason columns are expected to look mostly null — that's the expected
# result, not a bug.

h3_data <- bind_rows(
  pred_data |>
    filter(scenario %in% c("source_lreco", "source_galtan", "source_ecol")) |>
    mutate(dim = str_remove(scenario, "^source_"), attribute = "Domestic CO<sub>2</sub> source"),
  pred_data |>
    filter(scenario %in% c("costs_lreco", "costs_galtan", "costs_ecol")) |>
    mutate(dim = str_remove(scenario, "^costs_"), attribute = "Cost responsibility on polluters"),
  pred_data |>
    filter(scenario %in% c("reason_costefficient_lreco", "reason_costefficient_galtan", "reason_costefficient_ecol")) |>
    mutate(dim = str_remove(scenario, "^reason_costefficient_"), attribute = "Cost-efficiency siting rationale"),
  pred_data |>
    filter(scenario %in% c("reason_closesource_lreco", "reason_closesource_galtan", "reason_closesource_ecol")) |>
    mutate(dim = str_remove(scenario, "^reason_closesource_"), attribute = "Close-to-source siting rationale")
) |>
  mutate(
    dim_label = factor(dim_display[dim], levels = unname(dim_display[c("lreco", "galtan", "ecol")])),
    attribute = factor(attribute, levels = c(
      "Domestic CO<sub>2</sub> source", "Cost responsibility on polluters",
      "Cost-efficiency siting rationale", "Close-to-source siting rationale"
    ))
  )

plot_by_z(h3_data, "Predicted probability of choosing the given level",
          facet_rows = "dim_label", facet_cols = "attribute", legend_title = "Value level",
          x_breaks = c(0.25, 0.5, 0.75), x_limits = c(0.25, 0.75),
          x_limits_by_col = list("Cost responsibility on polluters" = c(0.3, 0.8))) +
  theme(plot.margin = margin(10, 30, 10, 10), panel.spacing.x = unit(1.5, "lines"))

save_fig("output/plots/predictions_values.png", width = fig_width_w, height = 10)
