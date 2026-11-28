#!/usr/bin/env Rscript
# Parity reference for core utilities and evaluation (HarEval, HarEvalSoft, mas,
# deviations, filters, candidate selection). Exports develop/parity/core_ref.json.
# Guard: tests/test_quality_core.py.
suppressWarnings(suppressMessages({
  pkgload::load_all("c:/Git/dal/harbinger", quiet = TRUE)
  library(jsonlite)
}))

hu <- harutils()
x <- c(0.1, -0.2, 0.05, 0.15, -0.1, 5.2, -0.05, 0.2, -0.15, 0.08, 0.02, -0.08)

deviations <- list(
  l1    = as.numeric(hu$har_deviation_l1(x)),
  l2    = as.numeric(hu$har_deviation_l2(x)),
  huber = as.numeric(hu$har_deviation_huber(x))
)

pos <- deviations$l2
filters <- list(
  none     = I(as.integer(hu$har_filter_none(pos)) - 1L),
  boxplot  = I(as.integer(hu$har_filter_boxplot(pos)) - 1L),
  gaussian = I(as.integer(hu$har_filter_gaussian(pos)) - 1L),
  mad      = I(as.integer(hu$har_filter_mad(pos)) - 1L),
  grubbs   = I(as.integer(hu$har_filter_grubbs(pos)) - 1L),
  ratio    = I(as.integer(hu$har_filter_ratio(pos)) - 1L)
)

# Candidate selection on a synthetic consecutive run (1-based candidate indices)
cand_idx <- c(2L, 3L, 6L, 7L, 8L)
cand_res <- c(0.1, 2.0, 5.0, 0.2, 0.1, 3.0, 7.0, 4.0, 0.1, 0.2)
selection <- list(
  firstgroup = I(as.integer(which(hu$har_candidate_selection_firstgroup(cand_idx, cand_res, cand_res))) - 1L),
  highgroup  = I(as.integer(which(hu$har_candidate_selection_highgroup(cand_idx, cand_res, cand_res))) - 1L)
)

# Evaluation (hard and soft)
det_ev <- rep(FALSE, 30)
ref_ev <- rep(FALSE, 30)
det_ev[c(6, 16, 25)] <- TRUE
ref_ev[c(5, 16, 28)] <- TRUE
ev_hard <- evaluate(har_eval(), det_ev, ref_ev)
ev_soft <- evaluate(har_eval_soft(sw_size = 5), det_ev, ref_ev)

ref <- list(
  input = x,
  mas_3 = as.numeric(mas(x, 3)),
  deviations = deviations,
  filters = filters,
  cand_idx = I(cand_idx - 1L),
  cand_res = cand_res,
  selection = selection,
  eval_det = det_ev,
  eval_ref = ref_ev,
  hard = list(
    TP = ev_hard$TP, FP = ev_hard$FP, FN = ev_hard$FN, TN = ev_hard$TN,
    precision = ev_hard$precision, recall = ev_hard$recall, F1 = ev_hard$F1
  ),
  soft = list(
    TP = ev_soft$TP, FP = ev_soft$FP, FN = ev_soft$FN, TN = ev_soft$TN,
    precision = ev_soft$precision, recall = ev_soft$recall, F1 = ev_soft$F1
  )
)

dir.create("develop/parity", recursive = TRUE, showWarnings = FALSE)
writeLines(toJSON(ref, digits = NA, auto_unbox = TRUE, na = "null"),
           "develop/parity/core_ref.json")
cat("wrote develop/parity/core_ref.json\n")
