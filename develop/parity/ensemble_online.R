#!/usr/bin/env Rscript
# Parity reference for ensembles (har_ensemble) and online/streaming framework
# (har_online_session, har_stream_eval, har_stream_experiment).
# Exports develop/parity/ensemble_online_ref.json. Guard: tests/test_quality_ensemble_online.py.
suppressWarnings(suppressMessages({
  pkgload::load_all("c:/Git/dal/harbinger", quiet = TRUE)
  library(jsonlite)
}))

data(examples_anomalies)

# 1. Majority-vote HarEnsemble (fft + fbiad + histogram)
ens_series <- c("point_anomaly", "contextual", "train_test", "volatile")
ens_idx <- list()
for (sname in ens_series) {
  s <- examples_anomalies[[sname]]$serie
  m <- har_ensemble(hanr_fft(), hanr_fbiad(), hanr_histogram())
  det <- detect(fit(m, s), s)
  ens_idx[[sname]] <- I(as.integer(which(det$event)) - 1L)
}

# 2. Online session + HarStreamEval on a 20-point series with hcp_page_hinkley
s_online <- c(rep(0, 8), rep(5, 6), rep(0, 6))
ref_online <- rep(FALSE, 20)
ref_online[c(9, 15)] <- TRUE

src <- har_source_simulated(s_online)
sess <- har_online_session(
  detector = hcp_page_hinkley(threshold = 5, delta = 0.05),
  source = src,
  warmup_size = 4,
  batch_size = 2,
  memory = har_memory_full(),
  executor = har_online_refit_full()
)
sess <- run_online(sess)
det_on <- collect_detection(sess)
tr_on  <- collect_trace(sess)
ev_on  <- evaluate(har_stream_eval(), tr_on, reference = ref_online)

ref <- list(
  ensemble = ens_idx,
  online_series = s_online,
  online_reference = ref_online,
  online_events = I(as.integer(which(det_on$event)) - 1L),
  stream_summary = list(
    n_observations = ev_on$summary$n_observations,
    n_detected = ev_on$summary$n_detected,
    mean_detection_probability = ev_on$summary$mean_detection_probability,
    mean_detection_lag_observations = ev_on$summary$mean_detection_lag_observations,
    zero_lag_rate = ev_on$summary$zero_lag_rate
  ),
  stream_hard = list(
    TP = ev_on$hard_metrics$TP,
    FP = ev_on$hard_metrics$FP,
    FN = ev_on$hard_metrics$FN,
    TN = ev_on$hard_metrics$TN,
    F1 = ev_on$hard_metrics$F1
  )
)

writeLines(toJSON(ref, digits = NA, auto_unbox = TRUE, na = "null"),
           "develop/parity/ensemble_online_ref.json")
cat("wrote develop/parity/ensemble_online_ref.json\n")
