# Proximity x socio-ecological values figure (H2), by CO2 origin.
# Sourced by plot_predictions.R (main figure) and
# plot_proximity_ecol_origin.R (SI: model variant with a socio-ecological x
# CO2-origin interaction). Expects the caller's plotting setup (config
# values, dim_base_colour, country_shapes, save_fig, ...) to be defined.
#
# ==== H2: proximity x ecological orientation, by CO2 origin ====
# Rows = CO2 origin (domestic / foreign, the same origin in both options, so
# each row is local vs distant siting for that origin); within a row China
# (filled) and Switzerland (hollow) are offset and labelled directly, as in
# the design figure. On each country's line: 10th (light) and 90th (dark)
# percentile of socio-ecological values. Panels: (a) vs abroad, (b) vs
# another domestic region. "Locally sited" pools your municipality / your
# region (equal weight). In the main model values have no interaction with
# CO2 origin, so the low-high shift is similar across rows (the rows differ in
# level); the ecol_origin model variant adds that interaction.

make_proximity_figure <- function(pred_data, out_path, svg = save_svg) {
  h2_origin_y  <- c("Domestic" = 2, "Foreign" = 1)
  h2_offset    <- c("China" = 0.17, "Switzerland" = -0.17)
  h2_ylim      <- c(0.5, 2.6)
  h2_window    <- c(0.25, 0.75)
  h2_colour    <- dim_base_colour[["ecol"]]
  h2_row_labels <- c("Foreign CO<sub>2</sub>", "Domestic CO<sub>2</sub>")   # y = 1, 2

  h2_data <- pred_data |>
    filter(str_detect(scenario, "^proximity_ecol_vs_")) |>
    mutate(
      origin     = if_else(str_detect(scenario, "_foreign$"), "Foreign", "Domestic"),
      comparison = if_else(str_detect(scenario, "_vs_abroad"), "abroad", "region"),
      y          = h2_origin_y[origin] + h2_offset[as.character(country_label)]
    )

  h2_summary <- h2_data |>
    group_by(origin, comparison, country_label, z_level, y) |>
    median_hdi(prob, .width = ci_width) |>
    ungroup()

  # one country label per line, left of the lower of the two intervals unless
  # that would run past the left edge of the window (then right of the upper)
  h2_labels <- h2_summary |>
    group_by(origin, comparison, country_label, y) |>
    summarise(lo = min(.lower), hi = max(.upper), .groups = "drop") |>
    mutate(
      # ~0.9 pp per character on a 70 pp wide window; scale to this window
      on_right = lo - 0.015 - 0.009 * diff(h2_window) / 0.7 *
                 nchar(as.character(country_label)) < h2_window[1],
      label_x  = if_else(on_right, hi + 0.015, lo - 0.015),
      label_hj = if_else(on_right, 0, 1)
    )

  h2_z_labels <- c(high = "High (90th percentile)", low = "Low (10th percentile)")   # legend order

  h2_panel <- function(comp, title, show_rows = FALSE) {
    d  <- filter(h2_data, comparison == comp)
    s  <- filter(h2_summary, comparison == comp)
    lb <- filter(h2_labels, comparison == comp)
    ggplot(d, aes(x = prob, y = y)) +
      geom_vline(xintercept = 0.5, linetype = "dashed", colour = "grey40", linewidth = 0.5) +
      stat_slab(
        data = \(x) filter(x, z_level == "low"),
        aes(group = interaction(origin, country_label)),
        orientation = "horizontal", fill = h2_colour, slab_alpha = slab_alpha_f, colour = NA
      ) +
      stat_slab(
        data = \(x) filter(x, z_level == "high"),
        aes(group = interaction(origin, country_label)),
        orientation = "horizontal", fill = h2_colour, slab_alpha = slab_alpha, colour = NA
      ) +
      geom_pointinterval(
        data = s,
        aes(x = prob, xmin = .lower, xmax = .upper, y = y, shape = country_label),
        colour = h2_colour, point_size = point_size, point_fill = "white", stroke = 1.3,
        linewidth = 6, inherit.aes = FALSE, show.legend = FALSE
      ) +
      geom_label(
        data = lb, aes(x = label_x, y = y, label = country_label, hjust = label_hj),
        size = base_size * 0.22, colour = "grey30", fill = "white",
        linewidth = 0, label.padding = unit(0.1, "lines"), label.r = unit(0, "lines"),
        inherit.aes = FALSE
      ) +
      # dummy layer for the low / high legend (opacity only), outside the window
      geom_point(
        data = tibble(x = -1, y = 1, z = factor(unname(h2_z_labels), levels = unname(h2_z_labels))),
        aes(x = x, y = y, alpha = z), colour = "grey30", size = point_size, inherit.aes = FALSE
      ) +
      scale_alpha_manual(
        name = "Socio-ecological values",
        values = setNames(c(1, slab_alpha_f), unname(h2_z_labels)),
        guide = guide_legend(override.aes = value_key_aes(slab_alpha_f), order = 1)
      ) +
      country_key_layer(1) +
      country_shape_scale() +
      scale_x_continuous(breaks = prob_breaks, minor_breaks = prob_minor_breaks,
                         guide = prob_axis_guide,
                         labels = scales::percent_format(accuracy = 1)) +
      scale_y_continuous(
        breaks = if (show_rows) c(1, 2) else NULL,
        labels = if (show_rows) h2_row_labels else NULL
      ) +
      # zoom (not scale limits), so slabs reaching past the window are kept
      coord_cartesian(xlim = h2_window + c(-0.02, 0.02), ylim = h2_ylim, expand = FALSE) +
      labs(title = title, x = "Predicted probability of choosing local siting", y = NULL) +
      theme_classic(base_size = base_size) +
      prob_grid_theme +
      theme(
        axis.line.y       = element_blank(),
        axis.ticks.y       = element_blank(),
        axis.text.y        = ggtext::element_markdown(size = base_size * 0.9, hjust = 1,
                                                      margin = margin(r = 8)),
        plot.title         = element_text(face = "bold", size = base_size, hjust = 0.5),
        plot.margin        = margin(5, 10, 5, 5)
      )
  }

  # titles name both options compared (as in the design figure)
  p <- h2_panel("abroad", wrap_title("(a) Local siting vs siting abroad", 30),
                show_rows = TRUE) +
    h2_panel("region", wrap_title("(b) Local siting vs siting in another domestic region", 30)) +
    plot_layout(ncol = 2, guides = "collect", axis_titles = "collect") &
    theme(legend.position = "bottom") & legend_rows_theme

  # same width as the other main figures (fig_width_w), so all scale
  # identically when set to text width and markers / text render at the same size
  save_fig(out_path, width = fig_width_w, height = 5.5, svg = svg, plot = p)
}
