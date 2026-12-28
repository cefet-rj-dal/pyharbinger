#!/usr/bin/env Rscript
# Parity reference for anomaly detectors (hanr_*) on examples_anomalies.
# Records 0-based detected index sets and SoftED-F1 per series.
# Exports develop/parity/anomalies_ref.json. Guard: tests/test_quality_anomalies.py.
suppressWarnings(suppressMessages({
  pkgload::load_all("c:/Git/dal/harbinger", quiet = TRUE)
  library(jsonlite)
}))

data(examples_anomalies)
ev <- har_eval_soft()

detectors <- list(
  fft             = function() hanr_fft(),
  histogram       = function() hanr_histogram(),
  fbiad           = function() hanr_fbiad(),
  fft_amoc        = function() hanr_fft_amoc(),
  fft_binseg      = function() hanr_fft_binseg(),
  fft_amoc_cusum  = function() hanr_fft_amoc_cusum(),
  fft_binseg_cusum = function() hanr_fft_binseg_cusum(),
  fft_sma         = function() hanr_fft_sma(),
  wavelet         = function() hanr_wavelet(),
  emd             = function() hanr_emd(),
  rtad            = function() hanr_rtad(),
  garch           = function() hanr_garch(),
  ml_knn          = function() hanr_ml(tspredit::ts_knn(ts_norm_gminmax(), input_size = 4, k = 3))
)

ref <- list(series = names(examples_anomalies), detectors = list())
for (dname in names(detectors)) {
  per_series <- list()
  f1_sum <- 0
  for (sname in names(examples_anomalies)) {
    df <- examples_anomalies[[sname]]
    s <- df$serie
    truth <- df$event
    m <- fit(detectors[[dname]](), s)
    det <- suppressWarnings(detect(m, s))
    idx <- as.integer(which(det$event)) - 1L
    f1 <- evaluate(ev, det$event, truth)$F1
    if (is.na(f1)) f1 <- 0
    f1_sum <- f1_sum + f1
    per_series[[sname]] <- list(idx = I(idx), f1 = f1)
  }
  ref$detectors[[dname]] <- list(series = per_series, f1_sum = f1_sum)
}

# ARIMA and REMD on the 7 short series (fast, deterministic)
short_names <- c("point_anomaly", "contextual", "trend", "multiple", "sequence", "train_test", "train_test_warped")
for (dname in c("arima", "remd")) {
  per_series <- list()
  f1_sum <- 0
  for (sname in short_names) {
    df <- examples_anomalies[[sname]]
    m <- if (dname == "arima") hanr_arima() else hanr_remd()
    m <- fit(m, df$serie)
    det <- suppressWarnings(detect(m, df$serie))
    idx <- as.integer(which(det$event)) - 1L
    f1 <- evaluate(ev, det$event, df$event)$F1
    if (is.na(f1)) f1 <- 0
    f1_sum <- f1_sum + f1
    per_series[[sname]] <- list(idx = I(idx), f1 = f1)
  }
  ref$detectors[[dname]] <- list(series = per_series, f1_sum = f1_sum)
}

writeLines(toJSON(ref, digits = NA, auto_unbox = TRUE, na = "null"),
           "develop/parity/anomalies_ref.json")
cat(sprintf("wrote develop/parity/anomalies_ref.json (%d detectors)\n", length(ref$detectors)))
