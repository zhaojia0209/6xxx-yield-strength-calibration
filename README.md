Warning: fs was declared with const; use let for reassignable variables.
Warning: root was declared with const; use let for reassignable variables.
# Tensile-reference calibration in 6xxx aluminium alloys

Data and calculations supporting *Sparse tensile calibration of precipitation-based yield-strength predictions in 6xxx aluminium alloys*.

The workbook [Source_Data.xlsx](Data/Source_Data.xlsx) and [Sources.csv](Data/Sources.csv) cross-reference each source to its publication and DOI. Experimental strengths and microscopy measurements were obtained from previously published papers and datasets. `Results/` contains the predictions and scores calculated for this study.

| Location | Contents |
| --- | --- |
| `Data/Tensile_Conditions.csv` | 110 process conditions and 23 cross-grade tensile strengths with heat-treatment schedules, DOI and source locator |
| `Data/Paint_bake_17.csv`, `Data/AA6016_Bake_Validation.csv` | AA6082 and AA6016 paint-bake measurements and histories |
| `Data/TEM_statistics.csv`, `Data/TEM_tensile.csv` | Reported AA6082 precipitate statistics and tensile comparisons |
| `Data/DSC_scans.csv`, `Data/DSC_Thermogram_Points.csv`, `dsc/` | Calorimetry data, their published release, and the separate thermogram analysis |
| `Results/` | Holdout predictions, selected references, model scores, and paired paint-bake results |
| `Results/Section_3_4_paired_errors.csv` | Paired absolute-error comparisons for the three core predictions |
| `reproduce/` and `doi_only_calculations.py` | Precipitation model, local calibration, nested source holdout, and bake calculations |

[Reproduction instructions](Reproduction.md) give the commands for replaying the analyses. [SHA256SUMS.tsv](SHA256SUMS.tsv) gives file-level checksums. The same files are available in [6xxx_Data_and_Code.zip](6xxx_Data_and_Code.zip).

## Source attribution and terms

Original experimental data are attributed by DOI and location in the source tables. The unmodified DSCorr v1.0.0 source archive is by L. Pichlmann and S. Studer and is distributed under GPL-3.0-or-later as specified in its Zenodo record. The released archive, source code, and a copy of the license are provided in `dsc/`. The exported DSC scan and thermogram tables retain the same attribution and terms. [DSCorr release](https://doi.org/10.5281/zenodo.18936092) · [GPL-3.0 license text](dsc/COPYING-DSCorr.txt)
