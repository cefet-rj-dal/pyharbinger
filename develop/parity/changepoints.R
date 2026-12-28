#!/usr/bin/env Rscript
# Parity reference for change-point detectors (hcp_*) on examples_changepoints.
# Records 0-based detected index sets and SoftED-F1 per series.
# Exports develop/parity/changepoints_ref.json. Guard: tests/test_quality_changepoints.py.
suppressWarnings(suppressMessages({
  pkgload::load_all("c:/Git/dal/harbinger", quiet = TRUE)
  library(jsonlite)
}))

data(examples_changepoints)
ev <- har_eval_soft()

detectors <- list(
  page_hinkley = function() hcp_page_hinkley(),
  cf_lr        = function() hcp_cf_lr(),
  scp          = function() hcp_scp(),
  chow         = function() hcp_chow(),
  gft          = function() hcp_gft(),
  cf_arima     = function() hcp_cf_arima(),
  cf_ets       = function() hcp_cf_ets(),
  bocpd        = function() hcp_bocpd(),
  garch        = function() hcp_garch(),
  amoc         = function() hcp_amoc(),
  binseg       = function() hcp_binseg(),
  pelt         = function() hcp_pelt()
)

ref <- list(series = names(examples_changepoints), detectors = list())
for (dname in names(detectors)) {
  per_series <- list()
  f1_sum <- 0
  for (sname in names(examples_changepoints)) {
    df <- examples_changepoints[[sname]]
    m <- fit(detectors[[dname]](), df$serie)
    det <- suppressWarnings(detect(m, df$serie))
    idx <- as.integer(which(det$event)) - 1L
    f1 <- evaluate(ev, det$event, df$event)$F1
    if (is.na(f1)) f1 <- 0
    f1_sum <- f1_sum + f1
    per_series[[sname]] <- list(idx = I(idx), f1 = f1)
  }
  ref$detectors[[dname]] <- list(series = per_series, f1_sum = f1_sum)
}

# Joinpoint on the 5 fast series (O(k * n^2))
fast_jp <- c("mean_shift", "sinusoidal", "incremental", "abrupt", "volatility")
per_jp <- list()
f1_jp <- 0
for (sname in fast_jp) {
  df <- examples_changepoints[[sname]]
  m <- fit(hcp_joinpoint(), df$serie)
  det <- suppressWarnings(detect(m, df$serie))
  idx <- as.integer(which(det$event)) - 1L
  f1 <- evaluate(ev, det$event, df$event)$F1
  if (is.na(f1)) f1 <- 0
  f1_jp <- f1_jp + f1
  per_jp[[sname]] <- list(idx = I(idx), f1 = f1)
}
ref$detectors$joinpoint <- list(series = per_jp, f1_sum = f1_jp)

writeLines(toJSON(ref, digits = NA, auto_unbox = TRUE, na = "null"),
           "develop/parity/changepoints_ref.json")
cat(sprintf("wrote develop/parity/changepoints_ref.json (%d detectors)\n", length(ref$detectors)))
