#!/usr/bin/env Rscript
# Parity reference for symbolic SAX/xSAX (trans_sax/xsax, hmo_sax/xsax, hdis_sax)
# and native Keogh++ Matrix Profile (hmo_mp, hdis_mp).
# Exports develop/parity/symbolic_mp_ref.json. Guard: tests/test_quality_symbolic_mp.py.
suppressWarnings(suppressMessages({
  pkgload::load_all("c:/Git/dal/harbinger", quiet = TRUE)
  library(jsonlite)
}))

data(examples_motifs)
data(examples_anomalies)
ev <- har_eval_soft()

# 1. SAX / xSAX transforms on examples_motifs$synthetic_motif
s_simple <- examples_motifs$synthetic_motif$serie
sax_codes  <- as.character(transform(fit(trans_sax(10), s_simple), s_simple))
xsax_codes <- as.character(transform(fit(trans_xsax(10), s_simple), s_simple))

# 2. Symbolic motif/discord detectors on all 3 examples_motifs
sax_res <- list()
for (sname in names(examples_motifs)) {
  s <- examples_motifs[[sname]]$serie
  d_mo  <- detect(fit(hmo_sax(10, 4, 3), s), s)
  d_xmo <- detect(fit(hmo_xsax(10, 4, 3), s), s)
  d_dis <- detect(fit(hdis_sax(10, 4), s), s)
  sax_res[[sname]] <- list(
    hmo_sax  = I(as.integer(which(d_mo$event)) - 1L),
    hmo_xsax = I(as.integer(which(d_xmo$event)) - 1L),
    hdis_sax = I(as.integer(which(d_dis$event)) - 1L)
  )
}

# 3. Native Keogh++ Matrix Profile (hdis_mp) on all 10 examples_anomalies
mp_adapt <- list()
mp_top1 <- list()
f1_adapt <- 0
f1_top1 <- 0
for (sname in names(examples_anomalies)) {
  df <- examples_anomalies[[sname]]
  da <- detect(hdis_mp(w = 10, qtd = NULL, annotation = TRUE), df$serie)
  dt <- detect(hdis_mp(w = 10, qtd = 1, annotation = TRUE), df$serie)
  fa <- evaluate(ev, da$event, df$event)$F1
  ft <- evaluate(ev, dt$event, df$event)$F1
  if (is.na(fa)) fa <- 0
  if (is.na(ft)) ft <- 0
  f1_adapt <- f1_adapt + fa
  f1_top1 <- f1_top1 + ft
  mp_adapt[[sname]] <- I(as.integer(which(da$event)) - 1L)
  mp_top1[[sname]]  <- I(as.integer(which(dt$event)) - 1L)
}

ref <- list(
  sax_codes = sax_codes,
  xsax_codes = xsax_codes,
  symbolic = sax_res,
  hdis_mp_adapt = list(series = mp_adapt, f1_sum = f1_adapt),
  hdis_mp_top1  = list(series = mp_top1, f1_sum = f1_top1)
)

writeLines(toJSON(ref, digits = NA, auto_unbox = TRUE, na = "null"),
           "develop/parity/symbolic_mp_ref.json")
cat("wrote develop/parity/symbolic_mp_ref.json\n")
