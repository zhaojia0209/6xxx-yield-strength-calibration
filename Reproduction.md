# DOI-documented analyses

Tensile_Conditions.csv contains 110 process conditions and 23 cross-grade tensile labels. Sources.csv and the workbook give the identifiers and figure, table or condition locators. The VAW markers correspond to the same plotted proof strengths presented in Ostermann, Fig. 3.2.21.

Run python doi_only_calculations.py after installing requirements.txt. The script refits the corrected forecasts on each split and validates residual stacking by leaving out an entire publication. It writes predictions, scores and fit weights to Results.

Run python reproduce/process_validation.py for the AA6082 bake workflow and python reproduce/external_bake_aa6016.py --source Data/AA6016_Bake_Validation.csv for AA6016. The dsc directory includes the archived data release, preprocessing and model code for the separate thermogram prediction experiment, plus its scored predictions.
