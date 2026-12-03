library(tidyverse)
library(ggdist)
library(ggtext)
library(yaml)

# ---- coding setting ----

config       <- read_yaml("config.yaml")
coding       <- config$coding
plt          <- config$plots
value_colours <- unlist(plt$value_colours)
# value dimension -> colour (config key for ecol is socio_ecol)
dim_colours <- c(lreco = value_colours[["lreco"]], galtan = value_colours[["galtan"]],
                 ecol = value_colours[["socio_ecol"]])
slab_alpha   <- plt$slab_alpha_framing
point_size   <- plt$point_size
point_alpha  <- plt$point_alpha
ci_width     <- plt$ci_width
base_size    <- plt$base_size
fig_width_w  <- plt$fig_width_wide
dpi_val      <- plt$dpi

baseline_level_names <- c(
  "attr_engagement_inform",
  "attr_vicinity_abroad",
  "attr_industry_waste incineration",
  "attr_costs_taxpayer",
  "attr_reason_sparsely-populated",
  "attr_source_purpose_domestic"
)

# ---- load data ----

theta <- read_csv("output/data/posteriors_theta.csv", show_col_types = FALSE)
# per-country total utilities (at the country's mean values) and the
# within-country evaluation points used for the predictions
country_u <- read_csv("output/data/posteriors_country_total.csv", show_col_types = FALSE) |>
  filter(model == "hybrid", framing == "average") |>
  select(country, level, chain, draw, u = value)
eval_pts <- read_csv("output/predictions/evaluation_points.csv", show_col_types = FALSE) |>
  select(dim, country, point, z_latent) |>
  pivot_wider(names_from = point, values_from = z_latent)
country_shapes <- unlist(plt$country_shapes)   # China filled, Switzerland hollow
country_labels <- c(china = "China", switzerland = "Switzerland")

# ---- attribute setup (shared with other plot scripts) ----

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

# ---- value dimension labels and ordering ----

dim_order <- c("lreco", "galtan", "ecol")

dim_labels <- c(
  "lreco"  = "Socio-economic",
  "galtan" = "Socio-cultural",
  "ecol"   = "Socio-ecological"
)

# ---- prepare data ----

# Probability scale: for each country, level and value dimension (per draw),
# the change in P(choose a profile with this level over an otherwise
# identical profile with the reference level) between a respondent at the
# country's 10th and 90th percentile of the value, other values at the
# country mean:
#   dP = logistic(u + theta * (z_90 - z_mean)) - logistic(u + theta * (z_10 - z_mean))
# u = the level's total utility at the country mean (as in the attribute
# figure); evaluation points = posterior medians (evaluation_points.csv).
# Vicinity levels are for domestic CO2 (reference coding).
plot_data <- theta |>
  filter(model == "hybrid", level %in% names(level_display),
         !level %in% baseline_level_names) |>
  rename(theta = value) |>
  inner_join(country_u, by = c("country", "level", "chain", "draw")) |>   # country-specific theta
  left_join(eval_pts, by = c("dim", "country")) |>
  mutate(
    value         = 100 * (plogis(u + theta * (high - mean)) - plogis(u + theta * (low - mean))),
    level_base    = factor(level, levels = y_struct$levels),
    attribute     = sapply(level, get_attribute),
    dim           = factor(dim, levels = dim_order),
    dim_label     = factor(dim_labels[dim], levels = unname(dim_labels)),
    country_label = factor(country_labels[country], levels = unname(country_labels))
  ) |>
  select(level_base, attribute, dim, dim_label, country_label, chain, draw, value)

header_rows <- crossing(
  tibble(
    level_base = factor(
      grep("^header_", y_struct$levels, value = TRUE),
      levels = y_struct$levels
    ),
    value     = NA_real_,
    model     = "hybrid",
    chain     = 1L,
    draw      = 1L,
    attribute = NA_character_
  ),
  dim       = factor(dim_order, levels = dim_order),
  dim_label = factor(unname(dim_labels), levels = unname(dim_labels))
) |>
  mutate(country_label = factor("China", levels = unname(country_labels)))

plot_data <- bind_rows(plot_data, header_rows) |>
  mutate(level_base = factor(level_base, levels = y_struct$levels))

# baseline rows (reference_level only): dot at x=0 per value dimension
baseline_df <- if (coding == "reference_level") {
  crossing(
    tibble(
      level_base = factor(baseline_level_names, levels = y_struct$levels),
      attribute  = sapply(baseline_level_names, get_attribute)
    ),
    tibble(
      dim       = factor(dim_order, levels = dim_order),
      dim_label = factor(unname(dim_labels), levels = unname(dim_labels))
    ),
    tibble(country_label = factor(unname(country_labels), levels = unname(country_labels)))
  )
} else NULL

# ---- plot ----

dodge <- position_dodgejust(width = 0.7)
# one x range for all three columns, fitted to the data: wide enough for
# every interval shown (ci_width), plus a margin for the slab tails
interval_ends <- plot_data |>
  filter(!is.na(value)) |>
  group_by(dim, country_label, level_base) |>
  summarise(lo = quantile(value, (1 - ci_width) / 2),
            hi = quantile(value, 1 - (1 - ci_width) / 2), .groups = "drop")
x_lim <- c(min(interval_ends$lo), max(interval_ends$hi)) + c(-3, 3)

ggplot(plot_data, aes(x = value, y = level_base, fill = dim, colour = dim,
                      shape = country_label, group = fct_rev(country_label))) +
  geom_vline(xintercept = 0, linetype = "dashed", color = "grey40", linewidth = 0.5) +
  stat_halfeye(
    slab_alpha     = slab_alpha,
    point_size     = point_size,
    point_fill     = "white",
    stroke         = 1.3,
    .width         = ci_width,
    point_interval = median_hdi,
    slab_colour    = NA,
    scale          = 0.45,
    position       = dodge,
    na.rm          = TRUE
  ) +
  {if (!is.null(baseline_df))
    geom_point(
      data  = baseline_df,
      aes(x = 0, y = level_base, colour = dim, shape = country_label,
          group = fct_rev(country_label)),   # China above Switzerland, as elsewhere
      size  = point_size, fill = "white", stroke = 1.3, na.rm = TRUE,
      position = dodge, inherit.aes = FALSE
    )} +
  scale_y_discrete(
    labels = y_struct$labels,
    limits = rev(y_struct$levels),
    drop   = FALSE
  ) +
  # one colour per value dimension (matches the facets), so no colour legend
  scale_fill_manual(values = dim_colours, na.value = NA, guide = "none") +
  scale_colour_manual(values = dim_colours, na.value = NA, guide = "none") +
  scale_shape_manual(
    name = NULL, values = country_shapes,
    guide = guide_legend(override.aes = list(colour = "grey30", fill = "white", size = 4))
  ) +
  # ticks symmetric around 0; same range (x_lim) in every column
  scale_x_continuous(breaks = seq(-20, 20, by = 10)) +
  coord_cartesian(xlim = x_lim) +
  facet_wrap(~ dim_label, ncol = 3) +
  labs(x = "Change in choice probability from the 10th to the 90th percentile of the value (pp)",
       y = NULL) +
  theme_classic(base_size = base_size) +
  theme(
    axis.text.y          = element_markdown(lineheight = 1.2),
    panel.grid.major.x   = element_line(color = "grey92", linewidth = 0.4),
    strip.text           = element_text(face = "bold", size = base_size),
    strip.background     = element_blank(),
    plot.margin          = margin(10, 20, 10, 10),
    panel.spacing.x      = unit(1.5, "lines"),
    legend.position      = "bottom"
  )

ggsave(
  "output/plots/supp_figs/theta_forest.png",
  # taller than the other forest plots: two countries per row need the room
  width = fig_width_w, height = 15, dpi = dpi_val, bg = "white"
)
