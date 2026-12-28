#!/usr/bin/env Rscript
# Parity reference for clustering (hanct_dtw, hanct_kmeans), classification
# (hanc_ml), and multivariate (hmu_pca) detectors.
# Exports develop/parity/clustering_mv_ref.json. Guard: tests/test_quality_clustering_mv.py.
suppressWarnings(suppressMessages({
  pkgload::load_all("c:/Git/dal/harbinger", quiet = TRUE)
  library(jsonlite)
}))

data(examples_anomalies)

# 1. HanctDtw (native deterministic DTW+DBA) on all 10 examples_anomalies
dtw_seq1 <- list()
dtw_seq4 <- list()
for (sname in names(examples_anomalies)) {
  s <- examples_anomalies[[sname]]$serie
  d1 <- detect(fit(hanct_dtw(seq = 1), s), s)
  d4 <- detect(fit(hanct_dtw(seq = 4), s), s)
  dtw_seq1[[sname]] <- I(as.integer(which(d1$event)) - 1L)
  dtw_seq4[[sname]] <- I(as.integer(which(d4$event)) - 1L)
}

# 2. HmuPca on simple + contextual stacked as 2-D multivariate DataFrame
mv_df <- data.frame(
  x1 = examples_anomalies$point_anomaly$serie,
  x2 = examples_anomalies$contextual$serie
)
pca_det <- detect(fit(hmu_pca(), mv_df), mv_df)

# 3. HancMl with ClaKnn(k=3) on a small deterministic labeled table
train_df <- data.frame(
  v1 = c(0.1, 0.2, 0.15, 0.05, 0.12, 0.18, 5.0, 5.2, 5.1, 4.9),
  v2 = c(0.0, 0.1, -0.1, 0.05, 0.02, -0.05, 4.8, 5.1, 4.9, 5.0),
  event = factor(c("FALSE", "FALSE", "FALSE", "FALSE", "FALSE", "FALSE",
                   "TRUE", "TRUE", "TRUE", "TRUE"), levels = c("FALSE", "TRUE"))
)
cla_model <- hanc_ml(daltoolbox::cla_knn("event", slevels = c("FALSE", "TRUE"), k = 3))
cla_model <- fit(cla_model, train_df)
cla_det <- detect(cla_model, train_df)

ref <- list(
  dtw_seq1 = dtw_seq1,
  dtw_seq4 = dtw_seq4,
  pca_idx = I(as.integer(which(pca_det$event)) - 1L),
  cla_train = list(v1 = train_df$v1, v2 = train_df$v2,
                   event = as.character(train_df$event)),
  cla_idx = I(as.integer(which(cla_det$event)) - 1L)
)

writeLines(toJSON(ref, digits = NA, auto_unbox = TRUE, na = "null"),
           "develop/parity/clustering_mv_ref.json")
cat("wrote develop/parity/clustering_mv_ref.json\n")
