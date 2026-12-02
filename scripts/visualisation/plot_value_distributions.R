library(tidyverse)
library(ggdist)
library(yaml)

# Value distributions (Fig. 3): the main model's latent values per country,
# one panel per value dimension. Slabs: pooled posterior draws of all
# respondents' latent values (centred on the pooled mean, as in the model).
# Below each slab: the evaluation points used for the predictions — line
# from the country's 10th to 90th percentile, marker at the country mean
# (output/predictions/evaluation_points.csv).
#
# Scalar invariance fails across countries (measurement_invariance.R), so
# this describes each country's own distribution and the evaluation points;
# it is not a comparison of value levels between countries.

# ---- settings ----

config         <- read_yaml("config.yaml")
plt            <- config$plots
base_size      <- plt$base_size
fig_width_w    <- plt$fig_width_wide
dpi_val        <- plt$dpi
slab_alpha     <- plt$slab_alpha_framing
point_size     <- plt$point_size
value_colours  <- unlist(plt$value_colours)
country_shapes <- unlist(plt$country_shapes)   # China filled, Switzerland hollow

dim_colours <- c(lreco = value_colours[["lreco"]], galtan = value_colours[["galtan"]],
                 ecol = value_colours[["socio_ecol"]])
dim_labels  <- c(lreco = "Socio-economic", galtan = "Socio-cultural", ecol = "Socio-ecological")
country_labels <- c(china = "China", switzerland = "Switzerland")

# ---- data ----

samples <- read_csv("output/data/latent_values_sample.csv", show_col_types = FALSE) |>
  mutate(
    dim_label     = factor(dim_labels[dim], levels = unname(dim_labels)),
    country_label = factor(country_labels[country], levels = rev(unname(country_labels)))
  )

points <- read_csv("output/predictions/evaluation_points.csv", show_col_types = FALSE) |>
  select(dim, country, point, z_latent) |>
  pivot_wider(names_from = point, values_from = z_latent) |>
  mutate(
    dim_label     = factor(dim_labels[dim], levels = unname(dim_labels)),
    country_label = factor(country_labels[country], levels = levels(samples$country_label))
  )

# ---- plot ----

ggplot(samples, aes(x = value, y = country_label)) +
  stat_slab(
    aes(fill = dim),
    slab_alpha = slab_alpha, scale = 0.8, colour = NA, normalize = "panels"
  ) +
  geom_vline(xintercept = 0, linetype = "dashed", colour = "grey40", linewidth = 0.5) +
  # ggdist's point-interval geom (as in the other figures) so marker and
  # line sizes match them
  geom_pointinterval(
    data = points,
    aes(x = mean, xmin = low, xmax = high, y = country_label,
        colour = dim, shape = country_label),
    point_size = point_size, point_fill = "white", stroke = 1.3,
    linewidth = 6,     # top of interval_size_domain (1-6) -> drawn at 1.4, as the halfeyes elsewhere
    inherit.aes = FALSE
  ) +
  scale_fill_manual(values = dim_colours, guide = "none") +
  scale_colour_manual(values = dim_colours, guide = "none") +
  scale_shape_manual(values = country_shapes, guide = "none") +
  # zoom to where 99.8% of the values lie; coord_cartesian keeps all draws
  # in the density estimate (a few extreme draws reach about +/-3)
  scale_x_continuous(breaks = seq(-1, 1, by = 0.5)) +
  coord_cartesian(xlim = c(-1, 1)) +
  facet_wrap(~ dim_label, ncol = 3) +
  labs(x = "Latent value (centred on the pooled mean)", y = NULL) +
  theme_classic(base_size = base_size) +
  theme(
    panel.grid.major.x = element_line(colour = "grey92", linewidth = 0.4),
    strip.text         = element_text(face = "bold", size = base_size),
    strip.background   = element_blank(),
    plot.margin        = margin(10, 20, 10, 10)
  )

ggsave(
  "output/plots/supp_figs/value_distributions.png",
  width = fig_width_w, height = 4.5, dpi = dpi_val, bg = "white"
)
