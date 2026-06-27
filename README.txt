Supplementary material for:
A Robust Bayesian and Game Theoretic Framework for Certifying AI Enabled Safety Critical Systems

Contents (as referenced in the Data availability statement):
  S1_ntds_analysis.py                  NTDS case study: credal set posteriors, release timing,
                                       Gamma minimax, certification thresholds (Sections 4.1 to 4.3).
  S2_ai_misspecification_montecarlo.py AI case study: two mode ground truth simulator, three regime
                                       Monte Carlo (400 replications), representative campaign,
                                       certification consequences, Stackelberg game (Sections 5 and 6.1).
  S3_regret_sequential_nested.py       Minimax regret, price of ambiguity, sequential robust monitor,
                                       nested credal sets, cost sensitivity (Sections 4.2 and 4.4 to 4.6).
  S4_multimodel_severity_audit.py      Five inferential regimes (200 replications), severity sweep
                                       (120 per level), audit mechanism (Sections 5.2, 5.3 and 6.2).
  S5_make_figures.py                   Regenerates all manuscript figures including the methodology
                                       flowchart (requires the .npy intermediates written by S1 to S4).
  S6_numerical_output_logs.txt         Concatenated numerical output logs of S1 to S4.

Requirements: Python 3.12, NumPy 2.4, SciPy 1.17, Matplotlib 3.10.
All random seeds are fixed in the code (42 and 2026 for replication studies, 7 for the
representative campaign). Each script runs standalone; the full set completes in under
fifteen minutes on one CPU core.
