options(repos = c(CRAN = "https://cloud.r-project.org"))

required_packages <- c(
  "readxl",
  "readr",
  "ggplot2",
  "patchwork",
  "dplyr",
  "tidyr",
  "stringr",
  "svglite",
  "ragg",
  "ggrepel"
)

project_lib <- file.path(getwd(), ".rlib")
dir.create(project_lib, recursive = TRUE, showWarnings = FALSE)
.libPaths(c(project_lib, .libPaths()))

missing <- required_packages[!vapply(required_packages, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing) > 0) {
  install.packages(missing, lib = project_lib)
}

missing_after_install <- required_packages[!vapply(required_packages, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing_after_install) > 0) {
  stop("Failed to install required packages: ", paste(missing_after_install, collapse = ", "))
}

writeLines(
  c(
    "# Project-local R environment",
    "",
    "This project uses `.rlib` as the first R library path for figure generation.",
    "No packages were installed into the system library by this setup script.",
    "",
    paste0("R version: ", R.version.string),
    "Required packages:",
    paste0("- ", required_packages, " ", vapply(required_packages, function(pkg) as.character(utils::packageVersion(pkg)), character(1))),
    "",
    "Library paths used:",
    paste0("- ", normalizePath(.libPaths(), winslash = "/", mustWork = FALSE))
  ),
  file.path(project_lib, "ENVIRONMENT.md")
)

cat("Project-local R library path is configured.\n")
cat("Project: ", normalizePath(getwd(), winslash = "/", mustWork = TRUE), "\n", sep = "")
cat("Primary project library: ", normalizePath(project_lib, winslash = "/", mustWork = TRUE), "\n", sep = "")
cat("R library paths:\n")
cat(paste0("  - ", normalizePath(.libPaths(), winslash = "/", mustWork = FALSE), collapse = "\n"), "\n")
