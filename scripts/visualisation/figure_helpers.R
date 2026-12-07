# Shared pieces for the main prediction figures (sourced by
# plot_predictions.R, plot_predictions_attributes.R and
# plot_proximity_ecol_origin.R). Expects ggplot2 / tibble loaded and the
# caller's point_size and country_shapes defined.

# probability axes: labels at 30 / 50 / 70%, symmetric around the 50%
# indifference line, plus unlabelled ticks and light grid lines every 10
# percentage points
prob_breaks       <- c(0.3, 0.5, 0.7)
prob_minor_breaks <- seq(0, 1, by = 0.1)
prob_axis_guide   <- guide_axis(minor.ticks = TRUE)
prob_grid_theme   <- theme(
  panel.grid.major.x = element_line(colour = "grey88", linewidth = 0.4),
  panel.grid.minor.x = element_line(colour = "grey94", linewidth = 0.3)
)

# "Country" legend row (China filled, Switzerland hollow), drawn from a dummy
# layer placed outside the visible x range; data layers that map shape set
# show.legend = FALSE (or c(shape = FALSE)) so only these keys appear
country_key_layer <- function(y) {
  geom_point(
    data = tibble(x = -10, y = y,
                  country_label = factor(c("China", "Switzerland"),
                                         levels = c("China", "Switzerland"))),
    aes(x = x, y = y, shape = country_label),
    inherit.aes = FALSE, colour = "grey30", fill = "white",
    size = point_size, stroke = 1.3
  )
}
country_shape_scale <- function(order = 2) {
  scale_shape_manual(name = "Country", values = country_shapes,
                     guide = guide_legend(order = order,
                                          override.aes = list(size = 5)))   # as the value-level keys
}

# wrap a panel title at `width` characters, keeping a leading "(a) " tag on
# the first line (it is not counted towards the width)
wrap_title <- function(x, width) {
  tag  <- stringr::str_extract(x, "^\\([a-z]\\) ")
  body <- ifelse(is.na(tag), x, stringr::str_remove(x, "^\\([a-z]\\) "))
  paste0(ifelse(is.na(tag), "", tag), stringr::str_wrap(body, width))
}

# value-level (low / high) legend keys: filled circle with a same-colour
# outline of the country markers' stroke, so both legends' dots match in size
# Keys use solid colours (grey30, and grey30 blended with white at the low
# level's alpha), as a transparent fill and outline would overlap into a ring.
# Order: high, low (the legend order).
blend_white <- function(col, a) {
  rgb(t(col2rgb(col) * a + 255 * (1 - a)), maxColorValue = 255)
}
value_key_aes <- function(low_alpha) {
  key_cols <- c("grey30", blend_white("grey30", low_alpha))
  list(size = 5, shape = 21, colour = key_cols, fill = key_cols, alpha = 1, stroke = 1.3)
}

# legends stacked in rows, centred, close together
legend_rows_theme <- theme(legend.box = "vertical", legend.box.just = "center",
                           legend.spacing.y = unit(2, "pt"))
