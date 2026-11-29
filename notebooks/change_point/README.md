# Change-Point Examples

Change-point detection methods ordered from single-break to multiple-break, structural-break, ChangeFinder, volatility, window, Bayesian online, ensemble, and streaming drift detectors. Concrete deep-learning examples (`HcpWaypoint`) live in `pydaltoolboxdp`.

## Single & multiple breaks
- [AMOC (`HcpAmoc`)](01-single-break-hcp_amoc.md)
- [Binary Segmentation (`HcpBinseg`)](02-multiple-breaks-hcp_binseg.md)
- [PELT (`HcpPelt`)](03-multiple-breaks-hcp_pelt.md)

## Structural breaks & ChangeFinder
- [Chow test (`HcpChow`)](04-structural-break-hcp_chow.md)
- [Generalized Fluctuation Test (`HcpGft`)](05-structural-break-hcp_gft.md)
- [ChangeFinder Linear Regression (`HcpCfLr`)](06-changefinder-hcp_cf_lr.md)
- [ChangeFinder ARIMA (`HcpCfArima`)](07-changefinder-hcp_cf_arima.md)
- [ChangeFinder ETS (`HcpCfEts`)](08-changefinder-hcp_cf_ets.md)

## Volatility, windows, Bayesian & ensembles
- [GARCH volatility breaks (`HcpGarch`)](09-volatility-hcp_garch.md)
- [Segmented Change Point (`HcpScp`)](10-window-hcp_scp.md)
- [Bayesian Online Change Point Detection (`HcpBocpd`)](14-bocpd-hcp_bocpd.md)
- [Fuzzy Consensus Ensemble (`HarEnsembleFuzzy`)](15-ensemble-fuzzy-har_ensemble_fuzzy.md)
- [Ensemble Plotting (`har_ensemble_plot`)](16-plot-ensemble-har_plot_ensemble.md)

## Streaming drift & joinpoint
- [Page-Hinkley (`HcpPageHinkley`)](17-page-hinkley-hcp_page_hinkley.md)
- [KSWIN (`HcpKswin`)](18-kswin-hcp_kswin.md)
- [Joinpoint Regression (`HcpJoinpoint`)](19-joinpoint-hcp_joinpoint.md)
