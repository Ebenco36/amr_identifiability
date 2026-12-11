# Topic notebooks

One notebook per topic of the tool, in the order of Mohan & Pearl's work. Each opens with **why**:
where the idea comes from, the problem it solves, and why the usual approaches (complete cases,
imputation under MAR, Rubin's definitions, parametric selection models, the plain ID algorithm)
do not work. Each runs offline on a small public dataset with a known answer (statsmodels,
scikit-learn, R datasets). Rebuild and run them with

    python docs/examples/build_topic_notebooks.py

| Notebook | Topic | From |
|---|---|---|
| [00_data_and_observation](00_data_and_observation.ipynb) | Which variables are observed? Data before graphs | Mohan, Pearl & Tian 2013 §2.1 |
| [01_m_graphs](01_m_graphs.ipynb) | m-graphs: a graph of the variables and of their missingness | Mohan, Pearl & Tian 2013 §2 |
| [02_d_separation_and_mechanisms](02_d_separation_and_mechanisms.ipynb) | What a graph claims: d-separation and MCAR, MAR, MNAR | Pearl 2009; Mohan, Pearl & Tian 2013 §2.2; Mohan & Pearl 2021 §2.2 |
| [03_recoverability_sequential](03_recoverability_sequential.ipynb) | Recoverability I: complete cases, available cases and Theorem 1 | Mohan, Pearl & Tian 2013 Def. 1, Ex. 1-4, Property 1, Thm 1 |
| [04_ordered_factorisation_and_pruning](04_ordered_factorisation_and_pruning.ipynb) | Ordered factorisation: searching orders, pruning them, and knowing when none works | Mohan, Pearl & Tian 2013 Thm 4, Ex. 6-7, Lemmas 1-2, Cor. 2 |
| [05_r_factorisation_and_proofs](05_r_factorisation_and_proofs.ipynb) | Recoverability II: R-factorisation, intervention, and proofs that nothing works | Mohan, Pearl & Tian 2013 Ex. 5, Thm 2-3; Mohan & Pearl 2021 §3.2-3.3, Thm 3 |
| [06_full_law_and_fixing](06_full_law_and_fixing.ipynb) | The full law, fixing, and the odds-ratio parameterisation | Nabi, Bhattacharya & Shpitser 2020; Bhattacharya et al. 2020; Sadinle & Reiter 2017 |
| [07_testability](07_testability.ipynb) | Testability: what the data can check, and what no data can | Mohan & Pearl 2014; Mohan & Pearl 2021 §4; Nabi & Bhattacharya 2023 |
| [08_estimation](08_estimation.ipynb) | Estimation: from a formula to a number with an interval | Mohan & Pearl 2021 §3; Robins 1986; Robins, Rotnitzky & Zhao 1994 |
| [09_shadow_and_ccmv](09_shadow_and_ccmv.ipynb) | Beyond graphical recovery: shadow variables and CCMV | d'Haultfœuille 2010; Miao & Tchetgen Tchetgen 2016; Tchetgen Tchetgen, Wang & Sun 2018 |
| [10_bounds_and_sensitivity](10_bounds_and_sensitivity.ipynb) | Bounds and sensitivity: what the data say when nothing identifies the target | Manski 1989, 1994, 2003, 2005 |
| [11_measurement_design](11_measurement_design.ipynb) | Measurement design: what to record next | Mohan & Pearl 2021; Glynn, Laird & Rubin 1993 |
| [12_odds_ratios_and_effects](12_odds_ratios_and_effects.ipynb) | Odds ratios and causal queries under missingness | Mohan, Pearl & Tian 2013; Mohan & Pearl 2014; Mohan & Pearl 2021 §5 |
| [13_checking_the_tool](13_checking_the_tool.ipynb) | Checking the tool: exact laws, field trials and oracles | verification; Ananke; dosearch |
| [14_study_and_model_families](14_study_and_model_families.ipynb) | A whole study, and a family of graphs | Manski 2005 (reporting across assumptions) |
| [15_validating_every_theorem](15_validating_every_theorem.ipynb) | Validating every theorem: an independent referee, dosearch and Ananke | every paper above; Tikka, Hyttinen & Karvanen 2021; Ananke |

## The cefepime series (cefepime/)

Twelve ways to recover the prevalence of cefepime resistance, Q = P(B = 1), when cefepime results are missing, each
worked through the same nine steps (graphical verification, testability, statistical testing, recoverability,
estimation, non-recoverability, partial identification, sensitivity analysis, measurement design) on data simulated
from a known model, so every recovered value is checked against the exact truth. Built by
docs/examples/build_cefepime_notebooks.py from src/amr_identifiability/teaching.py (tested in tests/test_teaching.py).

| Notebook | Approach | Source |
|---|---|---|
| [00_overview](cefepime/00_overview.ipynb) | The variables, the workflow, the twelve approaches, every scenario at a glance | |
| [01_direct_recovery](cefepime/01_direct_recovery.ipynb) | Direct recovery (MCAR) | Mohan, Pearl & Tian 2013, Cor. 2 |
| [02_conditional_recovery](cefepime/02_conditional_recovery.ipynb) | Conditional recovery (MAR given A) | Mohan & Pearl 2021, Thm 1 |
| [03_sequential_factorisation](cefepime/03_sequential_factorisation.ipynb) | Sequential factorisation | Mohan & Pearl 2021, Thm 1 |
| [04_r_factorisation](cefepime/04_r_factorisation.ipynb) | R-factorisation | Mohan & Pearl 2021, Thm 2 |
| [05_intervention_and_verma](cefepime/05_intervention_and_verma.ipynb) | Intervention, and Verma constraints | Mohan & Pearl 2021, Ex. 6; Nabi & Bhattacharya 2023 |
| [06_matrix_inversion](cefepime/06_matrix_inversion.ipynb) | Matrix inversion with a shadow variable | Mohan & Pearl 2021, Ex. 8; Miao & Tchetgen Tchetgen 2016 |
| [07_causal_effect_recovery](cefepime/07_causal_effect_recovery.ipynb) | Causal-effect recovery | Mohan & Pearl 2021, Ex. 9 |
| [08_direct_causal_query](cefepime/08_direct_causal_query.ipynb) | Direct causal-query recovery | Mohan & Pearl 2021, Ex. 10 |
| [09_complex_graphical_recovery](cefepime/09_complex_graphical_recovery.ipynb) | Complex graphical recovery | Mohan & Pearl 2021, App. A.2 |
| [10_partial_identification](cefepime/10_partial_identification.ipynb) | Partial identification | Manski 2005 |
| [11_sensitivity_analysis](cefepime/11_sensitivity_analysis.ipynb) | Sensitivity analysis | odds-ratio bounds |
| [12_measurement_design](cefepime/12_measurement_design.ipynb) | Measurement-based identification | Glynn, Laird & Rubin 1993 |

