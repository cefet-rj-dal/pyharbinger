# Anomaly Examples

Anomaly detection methods ordered from density baselines to spectral, decomposition, statistical, ML regression, supervised classification, clustering, discord, ensemble, and multivariate workflows. Concrete deep-learning examples (`HanAutoencoder`) live in `pydaltoolboxdp`.

## Baseline
- [Histogram density (`HanrHistogram`)](01-baseline-hanr_histogram.md)

## Regression, spectral, decomposition & statistical
- [ARIMA (`HanrArima`)](10-regression-hanr_arima.md)
- [FBIAD (`HanrFbiad`)](11-regression-hanr_fbiad.md)
- [EMD (`HanrEmd`)](12-regression-hanr_emd.md)
- [FFT (`HanrFft`)](13-regression-hanr_fft.md)
- [FFT + AMOC (`HanrFftAmoc`)](14-regression-hanr_fft_amoc.md)
- [FFT + AMOC + CUSUM (`HanrFftAmocCusum`)](15-regression-hanr_fft_amoc_cusum.md)
- [FFT + BinSeg (`HanrFftBinseg`)](16-regression-hanr_fft_binseg.md)
- [FFT + BinSeg + CUSUM (`HanrFftBinsegCusum`)](17-regression-hanr_fft_binseg_cusum.md)
- [FFT + SMA (`HanrFftSma`)](18-regression-hanr_fft_sma.md)
- [GARCH (`HanrGarch`)](20-regression-hanr_garch.md)
- [REMD (`HanrRemd`)](21-regression-hanr_remd.md)
- [RTAD (`HanrRtad`)](22-regression-hanr_rtad.md)
- [Wavelet MODWT (`HanrWavelet`)](23-regression-hanr_wavelet.md)

## ML regression (`HanrMl`)
- [ELM (`TsElm`)](30-regression-ml-hanr_ml_elm.md)
- [MLP (`TsMlp`)](31-regression-ml-hanr_ml_mlp.md)
- [Random Forest (`TsRf`)](32-regression-ml-hanr_ml_rf.md)
- [SVM (`TsSvm`)](33-regression-ml-hanr_ml_svm.md)

## Supervised classification (`HancMl`)
- [Majority (`ClaMajority`)](40-classification-hanc_ml_majority.md)
- [Decision Tree (`ClaDtree`)](41-classification-hanc_ml_dtree.md)
- [k-NN (`ClaKnn`)](42-classification-hanc_ml_knn.md)
- [Naive Bayes (`ClaNb`)](43-classification-hanc_ml_nb.md)
- [Random Forest (`ClaRf`)](44-classification-hanc_ml_rf.md)
- [SVM (`ClaSvm`)](45-classification-hanc_ml_svm.md)
- [MLP (`ClaMlp`)](46-classification-hanc_ml_mlp.md)

## Clustering & discords
- [k-Means anomaly (`HanctKmeans`, `seq=1`)](50-clustering-hanct_kmeans_anomaly.md)
- [DTW + DBA anomaly (`HanctDtw`, `seq=1`)](51-clustering-hanct_dtw_anomaly.md)
- [k-Means discord (`HanctKmeans`, `seq>1`)](60-discord-hanct_kmeans_discord.md)
- [DTW + DBA discord (`HanctDtw`, `seq>1`)](61-discord-hanct_dtw_discord.md)

## Ensembles & multivariate
- [Majority-vote ensemble (`HarEnsemble`)](70-ensemble-hanr_ensemble.md)
- [Fuzzy consensus ensemble (`HarEnsembleFuzzy`)](71-ensemble-hanr_ensemble_fuzzy.md)
- [Multivariate PCA (`HmuPca`)](90-multivariate-hmu_pca.md)
