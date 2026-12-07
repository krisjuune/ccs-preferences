library(tidyverse)
library(ggdist)
library(ggtext)
library(yaml)

config       <- read_yaml("config.yaml")
coding       <- config$coding
plt          <- config$plots
country_shapes <- unlist(plt$country_shapes)   # China filled, Switzerland hollow
attr_colours <- unlist(plt$attr_colours)
slab_alpha   <- plt$slab_alpha
slab_alpha_f <- plt$slab_alpha_framing
point_size   <- plt$point_size
point_alpha  <- plt$point_alpha
ci_width     <- plt$ci_width
base_size    <- plt$base_size
fig_width_w  <- plt$fig_width_wide
dpi_val      <- plt$dpi

# save the current plot as .png and, if plots$save_svg is on, also as .svg
save_svg <- isTRUE(plt$save_svg)
save_fig <- function(png_path, width, height, svg = save_svg, plot = ggplot2::last_plot()) {
  ggsave(png_path, plot = plot, width = width, height = height, dpi = dpi_val, bg = "white")
  if (svg) {
    ggsave(sub("\\.png$", ".svg", png_path), plot = plot, width = width, height = height, bg = "white")
  }
}
sp_light     <- plt$sp_source_light

source("scripts/visualisation/figure_helpers.R")   # probability axis, country legend

baseline_level_names <- c(
  "attr_engagement_inform",
  "attr_vicinity_abroad",
  "attr_industry_waste incineration",
  "attr_costs_taxpayer",
  "attr_reason_sparsely-populated",
  "attr_source_purpose_domestic"
)

# ---- load data ----

country_data  <- read_csv("output/data/posteriors_country_total.csv", show_col_types = FALSE)
interact_cond <- read_csv("output/data/posteriors_interact_conditional.csv", show_col_types = FALSE)

# ---- attribute ordering and display ----

attr_order <- c(
  "attr_vicinity",
  "attr_source_purpose",
  "attr_industry",
  "attr_costs",
  "attr_reason",
  "attr_engagement"
)

# attribute display names: shared, from config.yaml (plots$attr_labels)
attr_display <- unlist(plt$attr_labels)

level_display <- c(
  "attr_engagement_inform"                     = "Inform",
  "attr_engagement_consult"                    = "Consult",
  "attr_engagement_vote"                       = "Vote",
  "attr_vicinity_abroad"                       = "Abroad",
  "attr_vicinity_another region"               = "Another region",
  "attr_vicinity_your region"                  = "Your region",
  "attr_vicinity_your municipality"            = "Your municipality",
  "attr_industry_waste incineration"           = "Waste incineration",
  "attr_industry_metal and cement production"  = "Metal & cement",
  "attr_industry_gas with CCS"                 = "Gas with CCS",
  "attr_costs_taxpayer"                        = "Taxpayer",
  "attr_costs_polluting industry"              = "Polluting industry",
  "attr_reason_sparsely-populated"             = "Sparsely populated",
  "attr_reason_close to source"                = "Close to source",
  "attr_reason_cost-efficient"                 = "Cost-efficient",
  "attr_source_purpose_domestic"               = "Domestic",
  "attr_source_purpose_foreign"                = "Foreign"
)

get_attribute <- function(level) {
  for (attr in attr_order) {
    if (startsWith(level, attr)) return(attr)
  }
  NA_character_
}

# ---- y-axis structure ----

build_y_structure <- function() {
  y_levels <- c()
  y_labels <- setNames(character(0), character(0))

  for (attr in attr_order) {
    header_key <- paste0("header_", attr)
    y_levels   <- c(y_levels, header_key)
    y_labels[header_key] <- paste0("**", attr_display[[attr]], "**")

    attr_levels <- names(level_display)[startsWith(names(level_display), attr)]
    for (lvl in attr_levels) {
      y_levels      <- c(y_levels, lvl)
      y_labels[lvl] <- paste0("  ", level_display[[lvl]])
    }
  }

  list(levels = y_levels, labels = y_labels)
}

y_struct <- build_y_structure()

# ---- country labels for facets ----

country_labels <- c("china" = "China", "switzerland" = "Switzerland")

# ---- proximity data (from interaction conditional CSV) ----
# Two overlapping distributions per proximity level:
#   domestic CO2 (opaque) vs foreign CO2 (faded), matching source/purpose framing pattern.
# Domestic "Abroad" = model reference = 0, shown as baseline dot only.
# NOTE: these are TOTAL effects (beta + gamma + interaction terms + the value-
#       composition term theta * (country mean - pooled mean)), i.e. utilities
#       at each country's own mean value profile — as are the other attributes
#       below (posteriors_country_total.csv).

prox_data <- interact_cond |>
  filter(
    interaction == "prox_source",
    country     != "pooled",
    !(framing == "domestic" & conditioning_level == "attr_vicinity_abroad")
  ) |>
  mutate(
    level_base    = factor(conditioning_level, levels = y_struct$levels),
    attribute     = "attr_vicinity",
    fill_group    = if_else(framing == "domestic", "prox_domestic", "prox_foreign"),
    framing_data  = framing,
    country_label = country_labels[country]
  ) |>
  select(level_base, value, attribute, fill_group, framing_data, country, country_label, chain, draw)

# ---- other attribute data (from country total CSV, excluding proximity) ----

other_data <- country_data |>
  filter(model == "hybrid", !grepl("^attr_vicinity", level)) |>
  filter(
    (framing == "average" & !grepl("source_purpose", level)) |
    (framing %in% c("source", "purpose") & grepl("source_purpose", level))
  ) |>
  mutate(
    level_base = factor(
      gsub("_(source|purpose)$", "", level),
      levels = y_struct$levels
    ),
    attribute  = sapply(gsub("_(source|purpose)$", "", level), get_attribute),
    fill_group = case_when(
      framing == "source" & grepl("source_purpose", level) ~ "sp_source",
      grepl("source_purpose", level)                       ~ "sp_purpose",
      TRUE ~ attribute
    ),
    framing_data  = framing,
    country_label = country_labels[country]
  ) |>
  filter(!is.na(level_base)) |>
  select(level_base, value, attribute, fill_group, framing_data, country, country_label, chain, draw)

# ---- header rows ----

header_rows <- crossing(
  tibble(
    level_base   = factor(grep("^header_", y_struct$levels, value = TRUE), levels = y_struct$levels),
    value        = NA_real_,
    attribute    = NA_character_,
    fill_group   = NA_character_,
    framing_data = "average",
    chain        = 1L,
    draw         = 1L
  ),
  tibble(
    country       = names(country_labels),
    country_label = unname(country_labels)
  )
)

# ---- combine ----

# Utility scale (SI figure): each draw's utility difference vs the attribute's
# reference level, at the country's mean value profile.
plot_data <- bind_rows(prox_data, other_data, header_rows) |>
  mutate(level_base = factor(level_base, levels = y_struct$levels))

# Probability scale (main figure): P(choose a profile with this level over an
# otherwise identical profile with the reference level) = logistic(difference).
# Reference levels sit at 50%. Same posterior draws, only transformed.
plot_data_prob <- plot_data |> mutate(value = plogis(value))

# ---- legend setup ----

# Light orange for the foreign-proximity swatch (mirrors sp_light for source/purpose)
prox_light <- colorRampPalette(c(attr_colours[["attr_vicinity"]], "white"))(10)[8]

# Row 1: proximity (domestic=full, foreign=light) + source/purpose framing split
# source framing (full/dark colour) listed first, matching the prox convention
row1_breaks <- c("prox_domestic", "prox_foreign", "sp_source", "sp_purpose")
row1_values <- c(
  "prox_domestic" = attr_colours[["attr_vicinity"]],
  "prox_foreign"  = attr_colours[["attr_vicinity"]],
  "sp_source"     = attr_colours[["attr_source_purpose"]],
  "sp_purpose"    = "#b07aa1"
)
row1_labels <- c(
  "prox_domestic" = paste(attr_display[["attr_vicinity"]], "(domestic CO<sub>2</sub>)"),
  "prox_foreign"  = paste(attr_display[["attr_vicinity"]], "(foreign CO<sub>2</sub>)"),
  "sp_source"     = paste(attr_display[["attr_source_purpose"]], "(source framing)"),
  "sp_purpose"    = paste(attr_display[["attr_source_purpose"]], "(purpose framing)")
)

# Row 2: remaining four attributes
row2_breaks <- c("attr_industry", "attr_costs", "attr_reason", "attr_engagement")
row2_values <- attr_colours[row2_breaks]
row2_labels <- attr_display[row2_breaks]

# ---- baseline dots ----

baseline_df <- if (coding == "reference_level") {
  crossing(
    tibble(
      level_base = factor(baseline_level_names, levels = y_struct$levels),
      fill_group = case_when(
        grepl("source_purpose", baseline_level_names) ~ "sp_source",
        grepl("attr_vicinity",  baseline_level_names) ~ "prox_domestic",
        TRUE ~ sapply(baseline_level_names, get_attribute)
      )
    ),
    tibble(
      country       = names(country_labels),
      country_label = unname(country_labels)
    )
  )
} else NULL

# ---- plot ----

# make_attr_plot(): the attribute-level figure for a given scale.
# pd: plot data; ref_x: position of the reference levels / dashed line;
# x_layers: x scale (and zoom); x_lab: axis title (markdown).
make_attr_plot <- function(pd, ref_x, x_layers, x_lab) {
  ggplot(
  pd,
  aes(
    x      = value,
    y      = level_base,
    group  = interaction(level_base, framing_data),
    fill   = fill_group,
    colour = fill_group,
    shape  = country_label    # China filled, Switzerland hollow
  )
) +
  # other attributes: single distribution per row, full scale
  stat_halfeye(
    data           = \(d) filter(d, framing_data == "average"),
    slab_alpha     = slab_alpha_f,
    scale          = 0.9,
    point_alpha    = point_alpha,
    interval_alpha = point_alpha,
    point_size     = point_size,
    .width         = ci_width,
    point_interval = median_hdi,
    slab_colour    = NA,
    point_fill     = "white",
    stroke         = 1.3,
    na.rm          = TRUE,
    show.legend    = c(shape = FALSE, size = FALSE, linewidth = FALSE)
  ) +
  # faded half-scale layer: foreign proximity + purpose-framing sp
  # Half scale (0.45) so two overlapping distributions match the visual weight of one full-scale row
  stat_halfeye(
    data           = \(d) filter(d, framing_data %in% c("foreign", "purpose")),
    slab_alpha     = slab_alpha_f,
    scale          = 0.45,
    point_alpha    = point_alpha,
    interval_alpha = point_alpha,
    point_size     = point_size,
    .width         = ci_width,
    point_interval = median_hdi,
    slab_colour    = NA,
    point_fill     = "white",
    stroke         = 1.3,
    na.rm          = TRUE,
    show.legend    = c(shape = FALSE, size = FALSE, linewidth = FALSE)
  ) +
  # opaque half-scale layer: domestic proximity + source-framing sp
  stat_halfeye(
    data           = \(d) filter(d, framing_data %in% c("domestic", "source")),
    slab_alpha     = slab_alpha,
    scale          = 0.45,
    point_alpha    = point_alpha,
    interval_alpha = point_alpha,
    point_size     = point_size,
    .width         = ci_width,
    point_interval = median_hdi,
    slab_colour    = NA,
    point_fill     = "white",
    stroke         = 1.3,
    na.rm          = TRUE,
    show.legend    = c(shape = FALSE, size = FALSE, linewidth = FALSE)
  ) +
  geom_vline(xintercept = ref_x, linetype = "dashed", color = "grey40", linewidth = 0.5) +
  {if (!is.null(baseline_df))
    geom_point(
      data  = baseline_df,
      aes(x = ref_x, y = level_base, colour = fill_group, shape = country_label),
      size  = point_size, fill = "white", stroke = 1.3, na.rm = TRUE,
      inherit.aes = FALSE, show.legend = c(shape = FALSE)
    )} +
  country_key_layer(y_struct$levels[1]) +
  scale_y_discrete(
    labels = y_struct$labels,
    limits = rev(y_struct$levels),
    drop   = FALSE
  ) +
  scale_fill_manual(
    name     = NULL,
    values   = c(row1_values, row2_values),
    breaks   = row1_breaks,
    labels   = row1_labels,
    na.value = NA,
    guide    = guide_legend(
      nrow         = 1,
      override.aes = list(
        fill   = c(
          attr_colours["attr_vicinity"], prox_light,
          attr_colours["attr_source_purpose"], sp_light
        ),
        alpha  = c(0.7, 1.0, 0.7, 1.0),
        colour = NA,
        size   = 5
      ),
      order = 1
    )
  ) +
  scale_colour_manual(
    name     = NULL,
    values   = c(row1_values, row2_values),
    breaks   = row2_breaks,
    labels   = row2_labels,
    na.value = NA,
    guide    = guide_legend(
      nrow         = 1,
      override.aes = list(
        fill   = unname(row2_values),
        colour = NA,
        alpha  = rep(0.7, 4),
        size   = 5
      ),
      order = 2
    )
  ) +
  country_shape_scale(order = 3) +   # third legend row
  # panel tags in the strips; country_label itself stays "China" /
  # "Switzerland" because it keys the shape scale
  facet_wrap(~ country_label, ncol = 2,
             labeller = as_labeller(c("China" = "(a) China", "Switzerland" = "(b) Switzerland"))) +
  x_layers +
  labs(x = x_lab, y = NULL) +
  theme_classic(base_size = base_size) +
  theme(
    axis.text.y          = element_markdown(lineheight = 1.2),
    axis.title.x         = element_markdown(lineheight = 1.4, halign = 0.5),
    legend.text          = element_markdown(),   # CO<sub>2</sub> in legend labels
    panel.grid.major.x   = element_line(color = "grey92", linewidth = 0.4),
    strip.text           = element_text(face = "bold", size = base_size),
    strip.background     = element_blank(),
    plot.margin          = margin(10, 20, 10, 10),
    legend.position      = "bottom",
    legend.justification = "center",
    legend.box           = "vertical",
    legend.box.just      = "center",
    legend.spacing.y     = unit(2, "pt")
  )
}

# ---- main figure: probability scale ----
p_prob <- make_attr_plot(
  plot_data_prob, ref_x = 0.5,
  x_layers = list(
    scale_x_continuous(labels = scales::percent_format(accuracy = 1),
                       breaks = prob_breaks, minor_breaks = prob_minor_breaks,
                       guide = prob_axis_guide),
    coord_cartesian(xlim = c(0.25, 0.75))
  ),
  x_lab = "Probability of choosing a profile with this level over the reference level"
) + prob_grid_theme
save_fig("output/plots/predictions_attributes.png", width = fig_width_w, height = 10.5,
         plot = p_prob)

# ---- SI figure: utility scale, with the parameters behind each value ----
# c = country; z_c = the country's mean value profile (relative to the pooled
# mean); interaction / framing terms only on the proximity x CO2-origin and
# source / purpose rows.
make_attr_plot(
  plot_data, ref_x = 0,
  x_layers = list(scale_x_continuous(breaks = seq(-1, 1, by = 0.5)),
                  coord_cartesian(xlim = c(-1, 1))),
  x_lab = paste0(
    "Preferences per country (\u03b2 + \u03b3<sub>c</sub> + \u03b8<sub>c</sub> z<sub>c</sub>)<br>",
    "<span style='font-size:", round(base_size * 0.85), "pt'>",
    "plus proximity \u00d7 CO<sub>2</sub> origin terms (\u03b2<sub>\u00d7</sub> + \u03b3<sub>\u00d7,c</sub>) ",
    "and framing (\u03b4<sub>c</sub>) where shown",
    "</span>"
  )
)
save_fig("output/plots/supp_figs/country_total.png", width = fig_width_w, height = 10, svg = FALSE)
