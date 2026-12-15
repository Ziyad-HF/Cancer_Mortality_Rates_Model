# Cancer Mortality Rates Model

![CMRM logo](/logo/logo%203.png)

Regression analysis of how socioeconomic factors relate to cancer mortality rates across US counties (2010-2016).

## Overview

The project studies the relationship between socioeconomic status and cancer mortality rates in US counties from 2010 to 2016. The workflow covers data exploration, cleaning, outlier removal, feature selection by correlation, statistical testing, and a multivariable linear regression model with the county death rate (`TARGET_deathRate`, mean cancer deaths per 100,000 people) as the dependent variable.

> For more information, see the [Presentation](/Report%20and%20presentation/Socioeconomics%20and%20Cancer%20Mortality%20Rates%20in%20US%20Counties.pptx) and the [Report](/Report%20and%20presentation/Report.pdf).

Approach, as implemented in the notebook:

1. **Exploration.** The dataset has 3047 counties. Only one column is categorical (`Geography`, which is split into city/county and state); the rest are quantitative. Visualisation also showed a discrepancy between each county's real and expected death rates.
2. **Missing values.** Four strategies were compared: filling with zeros, dropping rows with nulls, filling with the column mean, and forward fill. Forward fill was chosen.
3. **Outliers.** Box plots showed many outliers; they were removed with the interquartile range (IQR) method (Z-score was considered as an alternative).
4. **Feature selection.** The Pearson correlation of every numeric attribute with the target was computed and shown as a seaborn heatmap. Features with an absolute correlation coefficient above 0.3 were kept.
5. **Hypothesis testing.** Normality of the selected features was tested with Shapiro-Wilk, then re-tested after Yeo-Johnson and Box-Cox transformations.
6. **Modelling.** Single-feature linear regressions were computed from scratch and checked against Python libraries, followed by a multivariable linear regression with scikit-learn.

## Key features

- End-to-end analysis in a single notebook, with an equivalent exported script.
- Comparison of four missing-value strategies.
- IQR-based outlier removal.
- Correlation-based feature selection (11 selected predictors).
- Regression coefficients computed from scratch and cross-checked against library implementations.

## Tech stack

- Python
- pandas, NumPy
- matplotlib, seaborn
- SciPy, statsmodels
- scikit-learn
- Jupyter Notebook

## Repository structure

```
.
├── model.ipynb                 # Full analysis notebook (with saved outputs)
├── model_script.py             # Script version of the notebook
├── cancer_reg.csv              # Dataset (US county data)
├── logo/                       # Project logo
├── Report and presentation/    # Project report (PDF) and slides (PPTX)
├── requirements.txt            # Python dependencies
└── README.md
```

## Installation

```bash
git clone https://github.com/Ziyad-HF/Cancer_Mortality_Rates_Model.git
cd Cancer_Mortality_Rates_Model
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install jupyter              # only needed to open the notebook
```

## Usage

Run the notebook (it reads `cancer_reg.csv` from the repository root):

```bash
jupyter notebook model.ipynb
```

Or run the script from the repository root:

```bash
python model_script.py
```

A [Google Colab notebook](https://colab.research.google.com/drive/12DzknM_ri3z8X_oYgOiAe4W_QZYkgPV-?usp=sharing) with results is also available.

## Data

The dataset is aggregated from the [data.world OLS regression challenge](https://data.world/nrippner/ols-regression-challenge) page and includes data from the American Community Survey. It contains socioeconomic indicators and cancer mortality rates for US counties, and is included in this repository as [`cancer_reg.csv`](/cancer_reg.csv). Refer to the data.world page for the original sources and terms of use.

## Results

Results reported in `model.ipynb`:

- Predictors selected (absolute correlation with `TARGET_deathRate` above 0.3): `incidenceRate`, `medIncome`, `povertyPercent`, `PctHS25_Over`, `PctBachDeg25_Over`, `PctEmployed16_Over`, `PctUnemployed16_Over`, `PctPrivateCoverage`, `PctPrivateCoverageAlone`, `PctPublicCoverage`, `PctPublicCoverageAlone`.
- Correlations with the target (Pearson): strongest positive are `PctPublicCoverageAlone` (0.424), `povertyPercent` (0.400), `incidenceRate` (0.393) and `PctHS25_Over` (0.390); strongest negative are `PctBachDeg25_Over` (-0.435), `medIncome` (-0.401), `PctPrivateCoverage` (-0.387) and `PctEmployed16_Over` (-0.381).
- Normality: the Shapiro-Wilk test rejected the null hypothesis of normality at the 0.05 level for the target before and after the Yeo-Johnson and Box-Cox transformations.
- Model error, as printed by the notebook's own error calculation on the standardised data: 1.304% for the multivariable model, versus 1.65% to 1.74% for the single-feature models. This is the notebook's custom error measure, not a standard held-out test metric.

## Team / credits

- [Ziyad ElFayoumy](https://github.com/Ziyad-HF)
- [Mohamed Ibrahim](https://github.com/Medo072)
- [Kareem Salah](https://github.com/cln-Kafka)
- [AbdElRahman Shawky](https://github.com/AbdulrahmanGhitani)
- [Ahmed Kamal](https://github.com/AhmedKamalMohammedElSayed)

We thank our supervisors, Dr. Ibrahim and Eng. Merna, for their guidance and support throughout this project.

## License

No license file is currently included in this repository.

## Contact

Ziyad ElFayoumy - [LinkedIn](https://www.linkedin.com/in/ziyad-el-fayoumy) - [GitHub](https://github.com/Ziyad-HF)
