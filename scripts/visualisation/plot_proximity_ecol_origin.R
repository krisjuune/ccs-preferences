library(tidyverse)
library(patchwork)
library(ggdist)
library(yaml)

# SI figure: proximity x socio-ecological values by CO2 origin, from the
# exploratory model variant with a socio-ecological x CO2-origin interaction
# (main_hybrid_choice_model.py with ecol_origin = TRUE). Same figure code as
# the main proximity figure (proximity_figure.R).

config         <- read_yaml("config.yaml")
plt            <- config$plots
value_colours  <- unlist(plt$value_colours)
country_shapes <- unlist(plt$country_shapes)   # China filled, Switzerland hollow
slab_alpha     <- plt$slab_alpha
slab_alpha_f   <- plt$slab_alpha_framing
point_size     <- plt$point_size
ci_width       <- plt$ci_width
base_size      <- plt$base_size
fig_width_w    <- plt$fig_width_wide
dpi_val        <- plt$dpi

save_svg <- FALSE   # SI figure: png only
save_fig <- function(png_path, width, height, svg = save_svg, plot = ggplot2::last_plot()) {
  ggsave(png_path, plot = plot, width = width, height = height, dpi = dpi_val, bg = "white")
  if (svg) {
    ggsave(sub("\\.png$", ".svg", png_path), plot = plot, width = width, height = height, bg = "white")
  }
}

dim_base_colour <- c(
  "lreco"  = value_colours[["lreco"]],
  "galtan" = value_colours[["galtan"]],
  "ecol"   = value_colours[["socio_ecol"]]
)

pred_data <- read_csv("output/predictions/ecol_origin/prediction_scenarios.csv",
                      show_col_types = FALSE) |>
  mutate(country_label = factor(recode(country, china = "China", switzerland = "Switzerland"),
                                levels = c("China", "Switzerland")))

source("scripts/visualisation/figure_helpers.R")
source("scripts/visualisation/proximity_figure.R")
make_proximity_figure(pred_data, "output/plots/supp_figs/predictions_proximity_ecol_robustness.png")
