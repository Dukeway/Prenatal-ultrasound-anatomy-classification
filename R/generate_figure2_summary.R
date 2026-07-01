options(stringsAsFactors = FALSE)

project_lib <- file.path(getwd(), ".rlib")
dir.create(project_lib, recursive = TRUE, showWarnings = FALSE)
.libPaths(c(project_lib, .libPaths()))

required_packages <- c("readxl", "ggplot2", "patchwork", "dplyr", "tidyr", "svglite", "ragg", "ggrepel")
missing_packages <- required_packages[!vapply(required_packages, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing_packages) > 0) {
  stop("Missing required R packages: ", paste(missing_packages, collapse = ", "))
}

library(readxl)
library(ggplot2)
library(patchwork)
library(dplyr)
library(tidyr)
library(ggrepel)

figure_width_mm <- 183
figure_height_mm <- 140
export_dpi <- 600

output_dir <- file.path("outputs", "sci_summary_figure")
source_dir <- file.path(output_dir, "source_data")
dir.create(source_dir, recursive = TRUE, showWarnings = FALSE)

xlsx_path <- file.path("data", "summary_data.xlsx")
if (!file.exists(xlsx_path)) {
  xlsx_files <- list.files(pattern = "\\.xlsx$", full.names = TRUE)
  if (length(xlsx_files) != 1) {
    stop("Expected exactly one Excel workbook in the project folder; found ", length(xlsx_files), ".")
  }
  xlsx_path <- xlsx_files[[1]]
}

sheet_index <- 3

clean_label <- function(x) {
  x <- gsub("[_|]+", " ", x)
  x <- gsub("\\s+", " ", x)
  trimws(tolower(x))
}

sentence_case <- function(x) {
  paste0(toupper(substr(x, 1, 1)), substr(x, 2, nchar(x)))
}

fmt_pct <- function(x, digits = 1) {
  paste0(formatC(x * 100, format = "f", digits = digits), "%")
}

save_pub_r <- function(plot, filename, width_mm = figure_width_mm, height_mm = figure_height_mm, dpi = export_dpi) {
  width_in <- width_mm / 25.4
  height_in <- height_mm / 25.4

  svglite::svglite(paste0(filename, ".svg"), width = width_in, height = height_in)
  print(plot)
  dev.off()

  grDevices::cairo_pdf(paste0(filename, ".pdf"), width = width_in, height = height_in, family = "Arial")
  print(plot)
  dev.off()

  ragg::agg_tiff(paste0(filename, ".tiff"), width = width_in, height = height_in, units = "in", res = dpi)
  print(plot)
  dev.off()

  ragg::agg_png(paste0(filename, ".png"), width = width_in, height = height_in, units = "in", res = 300)
  print(plot)
  dev.off()
}

theme_nature_contract <- function(base_size = 6.5, base_family = "Arial") {
  theme_classic(base_size = base_size, base_family = base_family) +
    theme(
      axis.line = element_line(linewidth = 0.35, colour = "black"),
      axis.ticks = element_line(linewidth = 0.35, colour = "black"),
      axis.title = element_text(size = base_size),
      axis.text = element_text(size = base_size - 0.5),
      legend.title = element_text(size = base_size - 0.3),
      legend.text = element_text(size = base_size - 0.7),
      strip.text = element_text(size = base_size - 0.2, face = "bold"),
      plot.title = element_text(size = base_size + 0.5, face = "bold"),
      plot.subtitle = element_text(size = base_size - 0.4, colour = "#4D4D4D"),
      panel.grid = element_blank(),
      legend.key.height = unit(3, "mm"),
      legend.key.width = unit(5, "mm")
    )
}

theme_set(theme_nature_contract())

palette <- c(
  internal = "#0072B2",
  external = "#E69F00",
  total = "#484878",
  present = "#3182BD",
  suspected = "#E28E2C",
  uncertain = "#767676",
  neutral_dark = "#272727",
  neutral_mid = "#767676",
  neutral_light = "#D8D8D8"
)

cohort_colors <- c(
  "Internal cohort" = unname(palette["internal"]),
  "External cohort" = unname(palette["external"])
)

overview_raw <- read_excel(xlsx_path, sheet = sheet_index, range = "A5:D10", col_names = FALSE)
overview <- tibble(
  metric_raw = as.character(overview_raw[[1]][-1]),
  internal = as.numeric(overview_raw[[2]][-1]),
  external = as.numeric(overview_raw[[3]][-1]),
  total = as.numeric(overview_raw[[4]][-1])
)

category_raw <- read_excel(xlsx_path, sheet = sheet_index, range = "A14:J26", col_names = FALSE)
category <- tibble(
  category = as.character(category_raw[[1]][-1]),
  internal_cases = as.numeric(category_raw[[2]][-1]),
  internal_case_fraction = as.numeric(category_raw[[3]][-1]),
  external_cases = as.numeric(category_raw[[4]][-1]),
  external_case_fraction = as.numeric(category_raw[[5]][-1]),
  total_cases = as.numeric(category_raw[[6]][-1]),
  total_case_fraction = as.numeric(category_raw[[7]][-1]),
  internal_entries = as.numeric(category_raw[[8]][-1]),
  external_entries = as.numeric(category_raw[[9]][-1]),
  total_entries = as.numeric(category_raw[[10]][-1])
) %>%
  mutate(category_label = clean_label(category))

certainty_raw <- read_excel(xlsx_path, sheet = sheet_index, range = "A30:G33", col_names = FALSE)
certainty <- tibble(
  certainty = as.character(certainty_raw[[1]][-1]),
  internal_entries = as.numeric(certainty_raw[[2]][-1]),
  internal_fraction = as.numeric(certainty_raw[[3]][-1]),
  external_entries = as.numeric(certainty_raw[[4]][-1]),
  external_fraction = as.numeric(certainty_raw[[5]][-1]),
  total_entries = as.numeric(certainty_raw[[6]][-1]),
  total_fraction = as.numeric(certainty_raw[[7]][-1])
) %>%
  mutate(certainty_label = sentence_case(clean_label(certainty)))

burden_raw <- read_excel(xlsx_path, sheet = sheet_index, range = "A37:G42", col_names = FALSE)
burden <- tibble(
  abnormality_entries_per_case = seq_len(nrow(burden_raw) - 1),
  internal_cases = as.numeric(burden_raw[[2]][-1]),
  internal_fraction = as.numeric(burden_raw[[3]][-1]),
  external_cases = as.numeric(burden_raw[[4]][-1]),
  external_fraction = as.numeric(burden_raw[[5]][-1]),
  total_cases = as.numeric(burden_raw[[6]][-1]),
  total_fraction = as.numeric(burden_raw[[7]][-1])
)

stopifnot(
  overview$total[overview$metric_raw == "\u75c5\u4f8b\u6570"] == 504,
  overview$internal[overview$metric_raw == "\u75c5\u4f8b\u6570"] == 254,
  overview$external[overview$metric_raw == "\u75c5\u4f8b\u6570"] == 250,
  overview$total[overview$metric_raw == "JSON\u5f02\u5e38\u6761\u76ee\u6570"] == 673
)

if (any(grepl("[_|]", category$category_label))) {
  stop("Category labels still contain underscores or pipe separators.")
}

metric_map <- c(
  "\u75c5\u4f8b\u6570" = "Cases",
  "JSON\u5f02\u5e38\u6761\u76ee\u6570" = "Abnormality entries",
  "\u6bcf\u4f8b\u5e73\u5747\u5f02\u5e38\u6761\u76ee\u6570" = "Entries per case"
)

overview_long <- overview %>%
  filter(metric_raw %in% names(metric_map)) %>%
  mutate(metric = unname(metric_map[metric_raw])) %>%
  select(metric, internal, external) %>%
  pivot_longer(c(internal, external), names_to = "cohort", values_to = "value") %>%
  mutate(
    cohort = recode(cohort, internal = "Internal cohort", external = "External cohort"),
    cohort = factor(cohort, levels = c("Internal cohort", "External cohort")),
    metric = factor(metric, levels = c("Cases", "Abnormality entries", "Entries per case"))
  )

category_long <- bind_rows(
  category %>%
    transmute(
      category_label,
      cohort = "Internal cohort",
      cases = internal_cases,
      case_fraction = internal_case_fraction
    ),
  category %>%
    transmute(
      category_label,
      cohort = "External cohort",
      cases = external_cases,
      case_fraction = external_case_fraction
    )
) %>%
  mutate(
    cohort = factor(cohort, levels = c("Internal cohort", "External cohort")),
    category_label = factor(category_label, levels = category$category_label[order(category$total_case_fraction)]),
    label = ifelse(cases > 0, paste0(cases, " (", fmt_pct(case_fraction), ")"), "")
  )

category_total <- category %>%
  arrange(total_case_fraction) %>%
  mutate(
    category_label = factor(category_label, levels = category_label),
    label = paste0(total_cases, " (", fmt_pct(total_case_fraction), ")")
  )

certainty_long <- bind_rows(
  certainty %>%
    transmute(
      certainty_label,
      cohort = "Internal cohort",
      entries = internal_entries,
      fraction = internal_fraction
    ),
  certainty %>%
    transmute(
      certainty_label,
      cohort = "External cohort",
      entries = external_entries,
      fraction = external_fraction
    )
) %>%
  mutate(
    cohort = factor(cohort, levels = c("Internal cohort", "External cohort")),
    certainty_label = factor(certainty_label, levels = c("Uncertain", "Suspected", "Present")),
    label = ifelse(entries > 0, paste0(entries, " (", fmt_pct(fraction), ")"), "")
  )

burden_long <- bind_rows(
  burden %>%
    transmute(
      abnormality_entries_per_case,
      cohort = "Internal cohort",
      cases = internal_cases,
      fraction = internal_fraction
    ),
  burden %>%
    transmute(
      abnormality_entries_per_case,
      cohort = "External cohort",
      cases = external_cases,
      fraction = external_fraction
    )
) %>%
  mutate(
    cohort = factor(cohort, levels = c("Internal cohort", "External cohort")),
    label = ifelse(cases > 0, paste0(cases, " (", fmt_pct(fraction), ")"), "")
  )

write.csv(overview_long, file.path(source_dir, "panel_a_cohort_overview.csv"), row.names = FALSE)
write.csv(category_long, file.path(source_dir, "panel_b_anatomical_category_distribution.csv"), row.names = FALSE)
write.csv(category_total, file.path(source_dir, "panel_c_combined_anatomical_landscape.csv"), row.names = FALSE)
write.csv(certainty_long, file.path(source_dir, "panel_d_certainty_distribution.csv"), row.names = FALSE)
write.csv(burden_long, file.path(source_dir, "panel_e_abnormality_burden.csv"), row.names = FALSE)

p_a <- ggplot(overview_long, aes(x = value, y = cohort, fill = cohort)) +
  geom_col(width = 0.58, colour = "white", linewidth = 0.25) +
  geom_text(
    aes(label = ifelse(metric == "Entries per case", formatC(value, format = "f", digits = 2), formatC(value, format = "f", digits = 0))),
    hjust = -0.05,
    size = 2.0,
    family = "Arial",
    colour = palette["neutral_dark"]
  ) +
  facet_wrap(~metric, scales = "free_x", ncol = 1) +
  scale_fill_manual(values = c("Internal cohort" = unname(palette["internal"]), "External cohort" = unname(palette["external"]))) +
  scale_x_continuous(expand = expansion(mult = c(0, 0.30))) +
  labs(title = "Cohort scale", x = NULL, y = NULL) +
  theme(
    legend.position = "none",
    strip.background = element_blank(),
    axis.text.y = element_text(size = 6.0),
    axis.text.x = element_text(size = 5.6),
    axis.line.y = element_blank(),
    axis.ticks.y = element_blank()
  )

p_b <- ggplot(category_long, aes(x = case_fraction, y = category_label, fill = cohort)) +
  geom_col(position = position_dodge(width = 0.65), width = 0.55, colour = "white", linewidth = 0.18) +
  geom_text(
    aes(label = label),
    position = position_dodge(width = 0.65),
    hjust = -0.05,
    size = 1.55,
    family = "Arial",
    colour = palette["neutral_dark"]
  ) +
  scale_fill_manual(values = cohort_colors) +
  scale_x_continuous(labels = function(x) paste0(x * 100, "%"), limits = c(0, 0.68), expand = expansion(mult = c(0, 0.01))) +
  labs(title = "Anatomical category distribution", x = "Cases (%)", y = NULL, fill = NULL) +
  theme(
    legend.position = c(1, 1.13),
    legend.justification = c(1, 0),
    legend.direction = "horizontal",
    legend.background = element_rect(fill = "white", colour = NA),
    legend.margin = margin(0, 0, 0, 0),
    axis.text.y = element_text(size = 5.7),
    axis.title.x = element_text(margin = margin(t = 2))
  )

p_c <- ggplot(category_total, aes(x = total_case_fraction, y = category_label)) +
  geom_segment(aes(x = 0, xend = total_case_fraction, yend = category_label), linewidth = 0.45, colour = palette["neutral_light"]) +
  geom_point(size = 1.9, colour = palette["total"]) +
  geom_text_repel(
    aes(label = label),
    nudge_x = 0.035,
    direction = "y",
    hjust = 0,
    size = 1.75,
    family = "Arial",
    colour = palette["neutral_dark"],
    segment.size = 0.18,
    segment.colour = palette["neutral_light"],
    min.segment.length = 0,
    box.padding = 0.12,
    point.padding = 0.08,
    max.overlaps = Inf
  ) +
  scale_x_continuous(labels = function(x) paste0(x * 100, "%"), limits = c(0, 0.62), expand = expansion(mult = c(0, 0.01))) +
  labs(title = "Combined anatomical landscape", x = "Cases (%)", y = NULL) +
  theme(
    axis.text.y = element_text(size = 5.4),
    axis.title.x = element_text(margin = margin(t = 2))
  )

p_d_callout <- certainty_long %>%
  filter(entries > 0, fraction < 0.02) %>%
  mutate(callout_x = 0.120, callout_label_x = 0.150)

p_d <- ggplot(certainty_long, aes(x = fraction, y = certainty_label, fill = cohort)) +
  geom_col(position = position_dodge(width = 0.68), width = 0.56, colour = "white", linewidth = 0.22) +
  geom_point(
    data = p_d_callout,
    aes(x = callout_x, y = certainty_label, fill = cohort),
    position = position_dodge(width = 0.68),
    shape = 21,
    size = 1.8,
    stroke = 0.25,
    colour = "white",
    show.legend = FALSE
  ) +
  geom_text(
    data = certainty_long %>% filter(!(entries > 0 & fraction < 0.02)),
    aes(
      label = label,
      hjust = ifelse(fraction > 0.55, 1.05, -0.05),
      colour = ifelse(fraction > 0.55, "white", palette["neutral_dark"])
    ),
    position = position_dodge(width = 0.68),
    size = 1.65,
    family = "Arial",
    show.legend = FALSE
  ) +
  geom_text(
    data = p_d_callout,
    aes(x = callout_label_x, y = certainty_label, label = label),
    position = position_dodge(width = 0.68),
    hjust = 0,
    size = 1.65,
    family = "Arial",
    colour = palette["neutral_dark"],
    show.legend = FALSE
  ) +
  scale_fill_manual(values = cohort_colors) +
  scale_colour_identity() +
  scale_x_continuous(labels = function(x) paste0(x * 100, "%"), limits = c(0, 1.08), expand = expansion(mult = c(0, 0.01))) +
  labs(title = "Certainty distribution", x = "Abnormality entries (%)", y = NULL, fill = NULL) +
  theme(
    legend.position = "none",
    axis.text.y = element_text(size = 5.6),
    axis.title.x = element_text(margin = margin(t = 2))
  )

p_e_callout <- burden_long %>%
  filter(cases > 0, fraction < 0.02) %>%
  mutate(callout_x = 0.120, callout_label_x = 0.150)

p_e <- ggplot(burden_long, aes(x = fraction, y = factor(abnormality_entries_per_case), fill = cohort)) +
  geom_col(position = position_dodge(width = 0.72), width = 0.58, colour = "white", linewidth = 0.22) +
  geom_point(
    data = p_e_callout,
    aes(x = callout_x, y = factor(abnormality_entries_per_case), fill = cohort),
    position = position_dodge(width = 0.72),
    shape = 21,
    size = 1.8,
    stroke = 0.25,
    colour = "white",
    show.legend = FALSE
  ) +
  geom_text(
    data = burden_long %>% filter(!(cases > 0 & fraction < 0.02)),
    aes(
      label = label,
      hjust = ifelse(fraction > 0.65, 1.05, -0.05),
      colour = ifelse(fraction > 0.65, "white", palette["neutral_dark"])
    ),
    position = position_dodge(width = 0.72),
    size = 1.50,
    family = "Arial",
    show.legend = FALSE
  ) +
  geom_text(
    data = p_e_callout,
    aes(x = callout_label_x, y = factor(abnormality_entries_per_case), label = label),
    position = position_dodge(width = 0.72),
    hjust = 0,
    size = 1.50,
    family = "Arial",
    colour = palette["neutral_dark"],
    show.legend = FALSE
  ) +
  scale_fill_manual(values = cohort_colors) +
  scale_colour_identity() +
  scale_x_continuous(labels = function(x) paste0(x * 100, "%"), limits = c(0, 1.05), expand = expansion(mult = c(0, 0.01))) +
  labs(title = "Abnormality burden", x = "Cases (%)", y = "Entries per case", fill = NULL) +
  theme(
    legend.position = "none",
    axis.text.y = element_text(size = 5.6),
    axis.title.x = element_text(margin = margin(t = 2))
  )

figure_design <- "
AABBBBB
AABBBBB
CCCDDEE
"

fig <- p_a + p_b + p_c + p_d + p_e +
  plot_layout(design = figure_design, heights = c(1, 1, 1.05), widths = rep(1, 7)) +
  plot_annotation(
    tag_levels = "a"
  ) &
  theme(
    plot.tag = element_text(size = 8, face = "bold", family = "Arial"),
    plot.tag.position = "topleft",
    plot.title = element_text(size = 7, face = "bold", family = "Arial"),
    plot.subtitle = element_text(size = 6, family = "Arial", colour = palette["neutral_mid"]),
    plot.margin = margin(3, 3, 3, 3)
  )

figure_stem <- file.path(output_dir, "sci_summary_figure")
save_pub_r(fig, figure_stem)

exported <- paste0(figure_stem, c(".svg", ".pdf", ".tiff", ".png"))
export_sizes <- file.info(exported)$size
if (any(is.na(export_sizes) | export_sizes <= 0)) {
  stop("One or more exported figure files are missing or empty.")
}

svg_text <- paste(readLines(paste0(figure_stem, ".svg"), warn = FALSE), collapse = "\n")
qa_checks <- c(
  "Core conclusion: internal and external prenatal ultrasound cohorts show distinct anatomical-category distributions within a shared abnormality-burden framework.",
  "Figure archetype: quantitative grid.",
  paste0("Backend: R only; R version ", R.version.string, "."),
  paste0("Final size: ", figure_width_mm, " mm x ", figure_height_mm, " mm; TIFF dpi: ", export_dpi, "."),
  "Export formats: SVG, PDF, TIFF, PNG.",
  "Font contract: Arial requested with sans-serif fallback through R graphics devices.",
  "Panel labels: lowercase patchwork tags a-e.",
  "Source data: one CSV per panel in source_data/.",
  paste0("Parsed totals: internal cases = ", overview$internal[overview$metric_raw == '\u75c5\u4f8b\u6570'],
         "; external cases = ", overview$external[overview$metric_raw == '\u75c5\u4f8b\u6570'],
         "; total cases = ", overview$total[overview$metric_raw == '\u75c5\u4f8b\u6570'],
         "; total abnormality entries = ", overview$total[overview$metric_raw == 'JSON\u5f02\u5e38\u6761\u76ee\u6570'], "."),
  paste0("SVG text nodes present: ", grepl("<text", svg_text, fixed = TRUE), "."),
  paste0("No underscore or pipe in figure category labels: ", !any(grepl("[_|]", as.character(category$category_label))), "."),
  "Image-integrity note: no microscopy or photographic image adjustments were performed; all panels are quantitative plots generated directly from worksheet values."
)

writeLines(c("# Figure QA note", "", qa_checks), file.path(output_dir, "figure_qa_note.md"))

cat("Figure bundle written to: ", normalizePath(output_dir, winslash = "/", mustWork = TRUE), "\n", sep = "")
cat("Exports:\n")
cat(paste0("  - ", normalizePath(exported, winslash = "/", mustWork = TRUE), " (", export_sizes, " bytes)"), sep = "\n")
cat("\n")
