# Planejamento — o que falta no pyharbinger

> Documento vivo. **Contém só o que resta fazer.** Todo o histórico concluído está em
> `historico.md`; a norma de paridade 3 camadas está em `parity.md`; e os resultados/mapeamento
> R↔Python em `parity_result.md`.

Última atualização: 2026-12-28

---

## O que falta no Python (`pyharbinger`) / UniTED

- **Incorporar a coleção real de motifs rotulados do TSMD** (Guerrini, Germain, Truong, Oudre
  & Boniol, PVLDB 2025, `doi:10.14778/3734839.3734857`, repo `grrvlr/TSMD`: `arm-CODA`,
  `mitdb`, `mitdb1`, `ptt-ppg`, `REFIT`, `SIGN`, `JIGSAWMaster`, `JIGSAWSlave`): o único host
  oficial (`https://kiwi.cmla.ens-cachan.fr/index.php/s/MwbqcKBdp2ZGzTx`) retornou *TCP
  timeout* na porta 443 em 2026-12-28 e não há mirror público no Zenodo/HuggingFace. Assim que
  o servidor voltar ao ar ou houver cópia local do grupo (artigo LeMoD), criar o ETL em
  `united/etl/tsmd/` e publicar nos três repositórios (`united`, `harbinger`, `pyharbinger`)
  com `tasks: ["motif"]`.

## O que falta no R (`harbinger`) / Pendências externas

- **Submissão ao CRAN (Eduardo faz):** submeter o R `harbinger 2.3.747` (0 pacotes externos
  de algoritmo; inclui `tcpd`, `tssb`, `smd`, `psm`, suíte sintética `multiregime*` em
  `examples_harbinger`, `hcp_waypoint` alinhado a `pydaltoolboxdp` e otimizações
  SAX/XSAX/LEMOD).
