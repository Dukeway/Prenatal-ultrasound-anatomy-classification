if (.Platform$OS.type == "windows") {
  invisible(Sys.setlocale("LC_CTYPE", "English_United States.utf8"))
}
.libPaths(c(file.path(getwd(), ".rlib"), .libPaths()))

suppressPackageStartupMessages({
  library(readr)
  library(dplyr)
  library(tidyr)
  library(stringr)
  library(ggplot2)
  library(patchwork)
})

out_dir <- file.path("outputs", "figure3_performance")
source_dir <- file.path(out_dir, "source_data")
dir.create(source_dir, recursive = TRUE, showWarnings = FALSE)

metrics_dir <- file.path("outputs", "rag_evaluation_full", "metrics")
error_dir <- file.path("outputs", "rag_evaluation_full", "error_analysis")

internal <- read_csv(file.path(metrics_dir, "internal_5fold_mean_sd.csv"), show_col_types = FALSE)
external <- read_csv(file.path(metrics_dir, "external_holdout_summary.csv"), show_col_types = FALSE)
error_summary <- read_csv(
  file.path(error_dir, "A_zero_shot_Qwen3.5-9B_fast_error_summary.csv"),
  show_col_types = FALSE
) %>%
  mutate(
    n_raw = as.character(n),
    n = suppressWarnings(as.numeric(n))
  )

internal <- internal %>%
  rename(
    mean_joint_f1 = mean_joint_f1_across_folds_mean,
    sd_joint_f1 = mean_joint_f1_across_folds_sd,
    mean_joint_exact_match = mean_joint_exact_match_across_folds_mean,
    micro_joint_f1 = micro_joint_f1_across_folds_mean,
    n_cases = n_cases_total
  ) %>%
  mutate(n_cases_total = n_cases)

method_levels <- c(
  "A_zero_shot",
  "B_nearest_neighbor",
  "C_random_case_rag",
  "D_similarity_rag"
)

method_labels <- c(
  A_zero_shot = "Zero-shot",
  B_nearest_neighbor = "Nearest-neighbor",
  C_random_case_rag = "Random-case RAG",
  D_similarity_rag = "Similarity-based RAG"
)

method_cols <- c(
  A_zero_shot = "#6C8EBF",
  B_nearest_neighbor = "#9AA7B5",
  C_random_case_rag = "#D9A05B",
  D_similarity_rag = "#66A98F"
)

method_fill <- c(
  A_zero_shot = "#DDE8F5",
  B_nearest_neighbor = "#E8EBEF",
  C_random_case_rag = "#F6E6CC",
  D_similarity_rag = "#DDEFE8"
)

error_cols <- c(
  "Anatomy mismatch" = "#D46A6A",
  "Certainty mismatch" = "#E4B75F",
  "Format failure" = "#9AA7B5",
  "Other" = "#8C8C8C"
)

error_profile_cols <- c(
  "Anatomy mismatch" = "#D46A6A",
  "Certainty mismatch" = "#E4B75F",
  "Format failure" = "#9AA7B5",
  "Other" = "#8C8C8C",
  "Validation split" = "#8CB3D9",
  "Certainty direction" = "#77B7A5",
  "Gold-category error rate" = "#B9A4D8"
)

theme_fig3 <- function(base_size = 6.5, base_family = "Arial") {
  theme_classic(base_size = base_size, base_family = base_family) +
    theme(
      axis.line = element_line(linewidth = 0.35, colour = "black"),
      axis.ticks = element_line(linewidth = 0.35, colour = "black"),
      axis.title = element_text(size = base_size),
      axis.text = element_text(size = base_size - 0.4, colour = "black"),
      legend.title = element_text(size = base_size - 0.3),
      legend.text = element_text(size = base_size - 0.6),
      legend.key.size = unit(3.0, "mm"),
      panel.grid = element_blank(),
      plot.margin = margin(3, 4, 3, 4)
    )
}

theme_set(theme_fig3())

add_panel_tag <- function(plot, tag) {
  plot +
    labs(tag = tag) +
    theme(
      plot.tag = element_text(size = 8, face = "bold", family = "Arial"),
      plot.tag.position = c(0, 1)
    )
}

format_method <- function(x) {
  factor(x, levels = method_levels, labels = unname(method_labels[method_levels]))
}

escape_plotmath <- function(x) {
  x %>%
    str_replace_all("\\\\", "\\\\\\\\") %>%
    str_replace_all('"', '\\\\"')
}

config_label_plotmath <- function(x) {
  parts <- str_split(x, "\\s\\|\\s", simplify = TRUE)
  if (ncol(parts) >= 3) {
    model <- escape_plotmath(parts[1])
    mode <- escape_plotmath(parts[2])
    method <- escape_plotmath(paste(parts[3:ncol(parts)], collapse = " | "))
    paste0('"', model, '"~" | "~bold("', mode, '")~" | "~"', method, '"')
  } else {
    paste0('"', escape_plotmath(x), '"')
  }
}

sentence_case <- function(x) {
  x <- str_to_lower(x)
  str_c(str_to_upper(str_sub(x, 1, 1)), str_sub(x, 2))
}

bootstrap_replicates <- 10000L
bootstrap_seed <- 20260919L
case_metrics <- read_csv(file.path(metrics_dir, "per_case_metrics.csv"), show_col_types = FALSE)
set.seed(bootstrap_seed)

micro_joint <- function(counts) {
  totals <- colSums(counts)
  denominator <- 2 * totals[1] + totals[2] + totals[3]
  if (denominator == 0) return(0)
  2 * totals[1] / denominator
}

selected_configuration_ci <- function(df, split_label) {
  selected <- df %>%
    group_by(method) %>%
    arrange(desc(micro_joint_f1), model, mode, .by_group = TRUE) %>%
    slice_head(n = 1) %>%
    ungroup() %>%
    mutate(
      method = factor(method, levels = method_levels),
      method_label = format_method(as.character(method)),
      config_label = if_else(
        method == "B_nearest_neighbor",
        "BAAI/bge-m3\nTop-1",
        str_c(str_replace(model, "^.*/", ""), "\n", mode)
      )
    ) %>% arrange(method)

  detail <- list()
  draws <- list()
  result <- lapply(seq_len(nrow(selected)), function(i) {
    config <- selected[i, ]
    cases <- case_metrics %>%
      filter(validation_split == split_label, method == as.character(config$method),
             model == config$model, mode == config$mode) %>%
      arrange(fold, case_id)
    expected_n <- if (split_label == "internal_5fold") 254L else 250L
    stopifnot(nrow(cases) == expected_n, n_distinct(cases$case_id) == expected_n)
    counts <- as.matrix(cases[, c("joint_tp", "joint_fp", "joint_fn")])
    stopifnot(!anyNA(counts), all(counts >= 0))
    strata <- split(seq_len(nrow(cases)), cases$fold)
    stopifnot(length(strata) == if (split_label == "internal_5fold") 5L else 1L)

    # Resample entire reports within each original fold, keeping the selected
    # configuration fixed and retaining the original equal-fold estimator.
    fold_points <- vapply(strata, function(idx) micro_joint(counts[idx, , drop = FALSE]), numeric(1))
    boot_folds <- vapply(strata, function(idx) {
      weights <- rmultinom(bootstrap_replicates, length(idx), rep(1 / length(idx), length(idx)))
      totals <- t(weights) %*% counts[idx, , drop = FALSE]
      denominator <- 2 * totals[, 1] + totals[, 2] + totals[, 3]
      ifelse(denominator > 0, 2 * totals[, 1] / denominator, 0)
    }, numeric(bootstrap_replicates))
    boot <- rowMeans(boot_folds)
    estimate <- mean(fold_points)
    stopifnot(abs(estimate - config$micro_joint_f1) < 1e-10)
    interval <- unname(quantile(boot, c(0.025, 0.975), type = 7))
    detail[[i]] <<- cases
    draws[[i]] <<- tibble(split = split_label, method = as.character(config$method),
                         model = config$model, mode = config$mode,
                         replicate = seq_len(bootstrap_replicates), micro_joint_f1 = boot)
    tibble(split = split_label, method = config$method, method_label = config$method_label,
           model = config$model, mode = config$mode, config_label = config$config_label,
           n_cases = nrow(cases), n_folds = length(strata),
           micro_joint_f1 = estimate, ci_lower = interval[1], ci_upper = interval[2],
           bootstrap_replicates = bootstrap_replicates, seed = bootstrap_seed,
           estimator = ifelse(split_label == "internal_5fold", "Mean of five fold-specific micro F1 scores", "Cohort micro F1"),
           selection = "Highest unrounded score within each framework and validation cohort")
  })
  write_csv(bind_rows(detail), file.path(source_dir, paste0(split_label, "_selected_case_metrics.csv")))
  write_csv(bind_rows(draws), file.path(source_dir, paste0(split_label, "_bootstrap_draws.csv")))
  bind_rows(result)
}

internal_panel <- selected_configuration_ci(internal, "internal_5fold")
external_panel <- selected_configuration_ci(external, "external_holdout")

write_csv(internal_panel, file.path(source_dir, "panel_a_internal_framework_joint_f1.csv"))
write_csv(external_panel, file.path(source_dir, "panel_b_external_framework_joint_f1.csv"))

element_grob.element_framework_text <- function(element, ...) {
  grob <- NextMethod()
  text <- grob$children[[1]]
  labels <- strsplit(text$label, "\n", fixed = TRUE)
  stopifnot(all(lengths(labels) == 3L))
  n <- length(labels)
  indices <- rep(seq_len(n), each = 3L)
  text$label <- unlist(labels, use.names = FALSE)
  text$x <- rep(text$x, length.out = n)[indices]
  text$y <- rep(text$y, length.out = n)[indices] +
    grid::unit(rep(c(1, 0, -1), n) * element$size * element$lineheight, "pt")
  text$gp$font <- rep(c(2L, 1L, 1L), n)
  grob$children[[1]] <- text
  grob
}

best_framework <- function(data, y_label) {
  data <- data %>% mutate(row = rev(seq_len(n())))
  row_style <- element_text(size = 5.3, lineheight = 0.95, face = "bold")
  class(row_style) <- c("element_framework_text", class(row_style))
  ggplot(data, aes(x = micro_joint_f1, y = row, fill = method)) +
    geom_segment(aes(x = ci_lower, xend = ci_upper, yend = row),
                 linewidth = 0.45, colour = "#3B4652") +
    geom_segment(aes(x = ci_lower, xend = ci_lower, y = row - 0.08, yend = row + 0.08),
                 linewidth = 0.35, colour = "#3B4652") +
    geom_segment(aes(x = ci_upper, xend = ci_upper, y = row - 0.08, yend = row + 0.08),
                 linewidth = 0.35, colour = "#3B4652") +
    geom_point(shape = 22, size = 1.4, stroke = 0.3, colour = "#3B4652") +
    geom_text(
      aes(y = row + 0.30, label = sprintf("%.3f", micro_joint_f1)),
      size = 1.9, family = "Arial", colour = "#27313B"
    ) +
    scale_fill_manual(values = method_fill, guide = "none") +
    scale_x_continuous(limits = c(0.40, 1.065), breaks = c(0.4, 0.6, 0.8, 1),
                       labels = function(x) sprintf("%.1f", x), expand = c(0, 0)) +
    scale_y_continuous(breaks = data$row,
                       labels = paste(as.character(data$method_label), data$config_label, sep = "\n"),
                       limits = c(0.5, 4.65), expand = c(0, 0)) +
    labs(x = "Micro-averaged joint F1", y = y_label) +
    theme(
      axis.text.y = row_style,
      axis.text.x = element_text(size = 5.5),
      axis.title.x = element_text(size = 6, margin = margin(t = 3)),
      axis.title.y = element_text(size = 6, margin = margin(r = 3)),
      axis.line.y = element_blank(), axis.ticks.y = element_blank(),
      plot.margin = margin(3, 3, 3, 4)
    )
}

p_a <- best_framework(internal_panel, "Internal hospital (n = 254)")
p_b <- best_framework(external_panel, "External hospital (n = 250)")

legend_methods <- tibble(
  method = factor(method_levels, levels = method_levels),
  method_label = unname(method_labels[method_levels]),
  y = rev(seq_along(method_levels))
) %>%
  ggplot(aes(x = 0, y = y, fill = method)) +
  geom_tile(width = 0.18, height = 0.34, colour = "white", linewidth = 0.25) +
  geom_text(
    aes(x = 0.16, label = method_label),
    hjust = 0,
    size = 2.2,
    family = "Arial",
    colour = "#27313B"
  ) +
  scale_fill_manual(values = method_fill, guide = "none") +
  coord_cartesian(xlim = c(-0.08, 1.42), ylim = c(0.45, 4.55), expand = FALSE, clip = "off") +
  theme_void() +
  theme(plot.margin = margin(2, 2, 2, 2))

top_configs <- external %>%
  mutate(
    method = factor(method, levels = method_levels),
    method_label = format_method(as.character(method)),
    model_short = str_replace(model, "^.*/", ""),
    config_label = if_else(
      method == "B_nearest_neighbor",
      "Nearest-neighbor baseline",
      str_c(model_short, " | ", mode, " | ", method_label)
    )
  ) %>%
  arrange(desc(micro_joint_f1), desc(mean_joint_exact_match), desc(mean_joint_f1)) %>%
  slice_head(n = 10) %>%
  mutate(
    rank = row_number(),
    config_label = factor(config_label, levels = rev(config_label))
  )

write_csv(top_configs, file.path(source_dir, "panel_c_top_external_configurations.csv"))

p_c <- ggplot(top_configs, aes(x = micro_joint_f1, y = config_label, fill = method)) +
  geom_col(width = 0.68, colour = "white", linewidth = 0.25) +
  geom_text(
    aes(label = sprintf("%.3f", micro_joint_f1)),
    hjust = -0.05,
    size = 1.75,
    family = "Arial",
    colour = "#27313B"
  ) +
  scale_fill_manual(values = method_fill, guide = "none") +
  scale_x_continuous(
    breaks = seq(0.90, 1.00, by = 0.025),
    expand = expansion(mult = c(0, 0.02))
  ) +
  scale_y_discrete(
    labels = function(x) parse(text = vapply(as.character(x), config_label_plotmath, character(1)))
  ) +
  coord_cartesian(xlim = c(0.90, 1.012), clip = "on") +
  labs(x = "External joint F1", y = NULL) +
  theme(
    axis.text.y = element_text(size = 5.0),
    axis.line.y = element_blank(),
    axis.ticks.y = element_blank()
  )

qwen_methods <- c("A_zero_shot", "C_random_case_rag", "D_similarity_rag")

qwen_external <- external %>%
  filter(model == "Qwen/Qwen3.5-9B", mode == "fast", method %in% qwen_methods) %>%
  mutate(
    method = factor(method, levels = qwen_methods),
    method_label = factor(
      recode(
        method,
        A_zero_shot = "Zero-shot",
        C_random_case_rag = "Random RAG",
        D_similarity_rag = "Similarity RAG"
      ),
      levels = c("Zero-shot", "Random RAG", "Similarity RAG")
    ),
    delta_vs_zero = mean_joint_f1 - mean_joint_f1[method == "A_zero_shot"][1]
  )

qwen_external <- qwen_external %>%
  mutate(delta_vs_zero = micro_joint_f1 - micro_joint_f1[method == "A_zero_shot"][1])

write_csv(qwen_external, file.path(source_dir, "panel_d_qwen35_fast_external_trajectory.csv"))

p_d <- ggplot(qwen_external, aes(x = method_label, y = micro_joint_f1, group = 1)) +
  geom_line(linewidth = 0.55, colour = "#56677D") +
  geom_point(aes(fill = method), shape = 21, size = 2.2, stroke = 0.45, colour = "white") +
  geom_text(
    aes(label = sprintf("%.3f", micro_joint_f1)),
    vjust = -0.85,
    size = 1.9,
    family = "Arial",
    colour = "#27313B"
  ) +
  geom_text(
    data = qwen_external %>% filter(method != "A_zero_shot"),
    aes(label = sprintf("+%.3f", delta_vs_zero)),
    vjust = 1.65,
    size = 1.75,
    family = "Arial",
    colour = "#2F7E62"
  ) +
  scale_fill_manual(values = method_cols, guide = "none") +
  scale_y_continuous(
    limits = c(0.90, 0.945),
    breaks = seq(0.90, 0.945, by = 0.015),
    expand = expansion(mult = c(0.02, 0.08))
  ) +
  labs(x = "Framework", y = "External joint F1\n(Qwen3.5-9B fast)") +
  theme(
    axis.text.x = element_text(angle = 0, hjust = 0.5),
    axis.title.x = element_text(margin = margin(t = 4)),
    axis.line.x = element_line(linewidth = 0.35, colour = "black"),
    axis.ticks.x = element_line(linewidth = 0.35, colour = "black"),
    plot.margin = margin(3, 4, 7, 4)
  )

error_code_map <- c(
  "ERR-CER" = "Certainty mismatch",
  "ERR-ANA" = "Anatomy mismatch",
  "ERR-FMT" = "Format failure",
  "ERR-OTH" = "Other"
)

error_comp <- error_summary %>%
  filter(section == "error_code", n > 0) %>%
  mutate(
    error_label = recode(item, !!!error_code_map),
    percent = n / sum(n),
    label = sprintf("%s\n%d (%.1f%%)", error_label, n, 100 * percent),
    error_label = factor(error_label, levels = c("Anatomy mismatch", "Certainty mismatch", "Format failure", "Other"))
  ) %>%
  arrange(error_label)

validation_split_profile <- error_summary %>%
  filter(section == "validation_split", n > 0) %>%
  transmute(
    aspect = "Validation split",
    label = recode(item, internal_5fold = "Internal 5-fold", external_holdout = "External holdout"),
    n = as.numeric(n),
    percent = 100 * n / sum(n),
    source = "composition"
  )

error_type_profile <- error_comp %>%
  transmute(
    aspect = "Error type",
    label = as.character(error_label),
    n = as.numeric(n),
    percent = 100 * percent,
    source = "composition"
  )

certainty_profile <- error_summary %>%
  filter(section == "certainty_confusion", n > 0) %>%
  mutate(n = as.numeric(n)) %>%
  arrange(desc(n)) %>%
  slice_head(n = 4) %>%
  transmute(
    aspect = "Certainty direction",
    label = str_replace_all(item, " -> ", " to "),
    n = n,
    percent = 100 * n / sum(n),
    source = "composition"
  )

category_rate_profile <- error_summary %>%
  filter(section == "error_rate_by_gold_category") %>%
  mutate(
    numerator = as.numeric(str_match(n_raw, "^(\\d+)/")[, 2]),
    denominator = as.numeric(str_match(n_raw, "/(\\d+)")[, 2]),
    percent = as.numeric(str_match(n_raw, "\\(([-0-9.]+)%\\)")[, 2])
  ) %>%
  filter(!is.na(percent)) %>%
  arrange(desc(percent), desc(numerator)) %>%
  slice_head(n = 3) %>%
  transmute(
    aspect = "Gold-category error rate",
    label = str_replace_all(item, c(
      "other or uncertain location" = "other/uncertain location",
      "gastrointestinal and abdominal wall" = "gastrointestinal/abdominal wall",
      "thoracic and respiratory system" = "thoracic/respiratory system"
    )),
    n = numerator,
    denominator = denominator,
    percent = percent,
    source = "rate"
  )

error_profile <- bind_rows(
  error_type_profile,
  validation_split_profile,
  certainty_profile,
  category_rate_profile
) %>%
  mutate(
    aspect = factor(
      aspect,
      levels = c("Error type", "Validation split", "Certainty direction", "Gold-category error rate")
    ),
    aspect_display = factor(
      if_else(
        as.character(aspect) == "Gold-category error rate",
        "Category-specific error rate",
        sentence_case(as.character(aspect))
      ),
      levels = c("Error type", "Validation split", "Certainty direction", "Category-specific error rate")
    ),
    label_wrapped = str_wrap(sentence_case(label), width = 20),
    label_wrapped = factor(label_wrapped, levels = rev(unique(label_wrapped))),
    value_label = if_else(
      source == "rate" & !is.na(denominator),
      sprintf("%d/%d (%.1f%%)", n, denominator, percent),
      sprintf("%d (%.1f%%)", n, percent)
    ),
    label_x = if_else(percent >= 88, percent - 2.0, percent),
    label_hjust = if_else(percent >= 88, 1, -0.05)
    ,
    fill_group = case_when(
      aspect == "Error type" ~ label,
      TRUE ~ as.character(aspect)
    ),
    fill_group = factor(fill_group, levels = names(error_profile_cols))
  )

write_csv(error_profile, file.path(source_dir, "panel_e_qwen35_fast_zero_shot_error_profile.csv"))

p_e <- ggplot(error_profile, aes(x = percent, y = label_wrapped, fill = fill_group)) +
  geom_col(width = 0.56, colour = "white", linewidth = 0.25) +
  geom_text(
    aes(x = label_x, label = value_label, hjust = label_hjust),
    size = 1.50,
    family = "Arial",
    colour = "#27313B"
  ) +
  facet_grid(aspect_display ~ ., scales = "free_y", space = "free_y", switch = "y") +
  scale_fill_manual(values = error_profile_cols, guide = "none", drop = FALSE) +
  scale_x_continuous(
    limits = c(0, 108),
    breaks = c(0, 50, 100),
    labels = function(x) paste0(x, "%"),
    expand = expansion(mult = c(0, 0))
  ) +
  labs(x = "Error proportion or category-specific error rate\n(Qwen3.5-9B fast zero-shot errors)", y = NULL) +
  theme(
    axis.text.y = element_text(size = 4.4),
    axis.title.x = element_text(size = 5.6, margin = margin(t = 2)),
    strip.placement = "outside",
    strip.background = element_blank(),
    strip.text.y.left = element_text(size = 4.8, face = "bold", angle = 0, hjust = 0),
    panel.spacing.y = unit(0.6, "mm"),
    axis.line.y = element_blank(),
    axis.ticks.y = element_blank(),
    plot.margin = margin(3, 8, 3, 4)
  )

p_a <- add_panel_tag(p_a, "a")
p_b <- add_panel_tag(p_b, "b")
p_c <- add_panel_tag(p_c, "c")
p_d <- add_panel_tag(p_d, "d")
p_e <- add_panel_tag(p_e, "e")

top_row <- wrap_elements(full = p_a) + wrap_elements(full = p_b) + wrap_elements(full = legend_methods) +
  plot_layout(widths = c(1, 1, 0.58))
bottom_row <- wrap_elements(full = p_d) + wrap_elements(full = p_e) +
  plot_layout(widths = c(0.85, 1.15))

fig3 <- wrap_elements(full = top_row) / p_c / wrap_elements(full = bottom_row) +
  plot_layout(heights = c(1.10, 1.45, 2.05))

save_pub_r <- function(plot, filename, width_mm = 183, height_mm = 135, dpi = 600) {
  width_in <- width_mm / 25.4
  height_in <- height_mm / 25.4

  svglite::svglite(paste0(filename, ".svg"), width = width_in, height = height_in)
  print(plot)
  dev.off()

  grDevices::cairo_pdf(paste0(filename, ".pdf"), width = width_in, height = height_in, family = "Arial")
  print(plot)
  dev.off()

  ragg::agg_tiff(paste0(filename, ".tiff"), width = width_in, height = height_in, units = "in", res = dpi, compression = "lzw")
  print(plot)
  dev.off()

  ragg::agg_png(paste0(filename, ".png"), width = width_in, height = height_in, units = "in", res = 300)
  print(plot)
  dev.off()
}

figure_base <- file.path(out_dir, "figure3_performance_comparison")
save_pub_r(fig3, figure_base, width_mm = 183, height_mm = 170, dpi = 600)
