#!/usr/bin/env Rscript
# Parity reference for embedded example datasets (examples_anomalies,
# examples_changepoints, examples_motifs, examples_harbinger) and the new
# UniTED miniatures tcpd and tssb.
# Records shapes, event counts, and summary checksums (sum/first/last)
# for element-wise verification against pyharbinger.datasets.
# Exports develop/parity/datasets_ref.json. Guard: tests/test_quality_datasets.py.
suppressWarnings(suppressMessages({
  pkgload::load_all("c:/Git/dal/harbinger", quiet = TRUE)
  library(jsonlite)
}))

summarize_collection <- function(col, val_col = "serie") {
  out <- list()
  for (nm in names(col)) {
    df <- col[[nm]]
    s <- as.numeric(df[[val_col]])
    ev <- as.logical(df$event)
    out[[nm]] <- list(
      n = length(s),
      n_events = sum(ev, na.rm = TRUE),
      event_idx = I(as.integer(which(ev)) - 1L),
      serie_sum = sum(s, na.rm = TRUE),
      serie_first = s[1L],
      serie_last = s[length(s)]
    )
  }
  out
}

data(examples_anomalies)
data(examples_changepoints)
data(examples_motifs)
data(examples_harbinger)
data(tcpd)
data(tssb)
data(smd)
data(psm)

ref <- list(
  examples_anomalies    = summarize_collection(examples_anomalies, "serie"),
  examples_changepoints = summarize_collection(examples_changepoints, "serie"),
  examples_motifs       = summarize_collection(examples_motifs, "serie"),
  examples_harbinger    = summarize_collection(examples_harbinger, "serie"),
  tcpd                  = summarize_collection(tcpd, "value"),
  tssb                  = summarize_collection(tssb, "value"),
  smd                   = summarize_collection(smd, "value"),
  psm                   = summarize_collection(psm, "value")
)

writeLines(toJSON(ref, digits = NA, auto_unbox = TRUE, na = "null"),
           "develop/parity/datasets_ref.json")
cat("wrote develop/parity/datasets_ref.json\n")
