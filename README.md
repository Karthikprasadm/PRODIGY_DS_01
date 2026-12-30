# World Bank Population Analysis & Linear Trend Modeling (1960–2023)

Exploratory data analysis, visualization, and ordinary least squares (OLS) linear trend regression of global population data from the World Bank's World Development Indicators (`SP.POP.TOTL`, updated `2025-01-28`).

This project resolves a common pitfall in raw World Bank CSV exports by programmatically separating the **217 sovereign countries/economies** from the **49 non-country rows** (48 regional/income aggregates + 1 `Not classified` row, `INX`) using the `Metadata_Country` block appended to the bottom of `population_data.csv`. It then produces four publication-ready charts and fits a `scikit-learn` linear regression baseline to global (`WLD`) population growth from 1960 to 2023.

## Visual Outputs

### Top 10 Most Populous Countries (2023)
![Top 10 Most Populous Countries in 2023](outputs/top10_countries_2023.png)

### Distribution of Country Populations (2023, Log₁₀ Scale)
![Distribution of Country Populations in 2023](outputs/population_distribution_2023.png)

### Global Population Growth & Linear Regression Trend (1960–2023)
![Global Population Growth and Linear Regression Trend](outputs/global_population_trend.png)

### Population Growth Trajectories of the Top 5 Countries (1960–2023)
![Population Growth Trajectories of the Top 5 Countries](outputs/top5_growth_trends.png)

---

## Verified Key Findings (2023)

- **Clean country separation:** Out of **266** `Population, total` rows, **217** sovereign countries/economies are retained (216 income-classified economies extracted from the embedded metadata block + `VEN` / Venezuela, RB, which is unclassified in the 2025 World Bank metadata) and **49** rows are excluded (48 regional/income aggregates + `INX` / Not classified). Missing values in 2023: **0**.
- **Top 2 economies:** India (**1,438,069,596**, 17.84% of World) surpassed China (**1,410,710,000**, 17.50% of World) as the world's most populous country in 2023.
- **Concentration:** The top 10 countries account for **57.01%** of the global population (`WLD`: **8,061,876,001**).
- **Strong right-skewness:** Across all 217 economies, population spans from **9,816** (Tuvalu) to **1,438,069,596** (India), with a **median of 6,623,183**, **mean of 37,043,791** (mean/median ratio: **5.59×**), and **IQR of 25,591,851** (Q1: **826,353**, Q3: **26,418,204**). A log₁₀ transformation is used so the distribution is readable rather than compressed near zero.
- **Fastest growth among the Top 5 (1960–2023):** Pakistan grew **5.41×** (+441.5%, from 45.71M to 247.50M), followed by India at **3.30×** (+229.8%) and Indonesia at **3.18×** (+218.5%).
- **Global linear trend baseline (`scikit-learn` `LinearRegression` on `WLD`, 1960–2023):**
  - Slope: **+82,695,438.91 people/year** (+82.70M/year)
  - Intercept: **-159,229,264,364.53**
  - R² score: **0.999021**
  - RMSE: **47,829,806** (47.83M) | MAE: **34,707,834** (34.71M)
  - **2030 Linear Baseline:** **8,642,476,614** (**8.64B**) — *a linear extrapolation baseline, not a demographic forecast.*

### Top 10 Countries by Population (2023)

| Rank | Code | Country | Population (2023) | World Share |
| ---: | :--- | :--- | ---: | ---: |
| 1 | `IND` | India | 1,438,069,596 | 17.84% |
| 2 | `CHN` | China | 1,410,710,000 | 17.50% |
| 3 | `USA` | United States | 334,914,895 | 4.15% |
| 4 | `IDN` | Indonesia | 281,190,067 | 3.49% |
| 5 | `PAK` | Pakistan | 247,504,495 | 3.07% |
| 6 | `NGA` | Nigeria | 227,882,945 | 2.83% |
| 7 | `BRA` | Brazil | 211,140,729 | 2.62% |
| 8 | `BGD` | Bangladesh | 171,466,990 | 2.13% |
| 9 | `RUS` | Russian Federation | 143,826,130 | 1.78% |
| 10 | `MEX` | Mexico | 129,739,759 | 1.61% |

---

## Project Structure

```text
PRODIGY_DS_01/
├── outputs/
│   ├── global_population_trend.png
│   ├── population_distribution_2023.png
│   ├── top10_countries_2023.png
│   └── top5_growth_trends.png
├── .gitignore
├── LICENSE
├── population_analysis.py
├── population_data.csv
├── README.md
└── requirements.txt
```

## Setup

```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Usage

Run the full pipeline (prints verification metrics, fits the linear model, and saves all four 300 DPI PNGs to `outputs/` without blocking on GUI windows):

```bash
python population_analysis.py
```

Optional flags:

```bash
python population_analysis.py --year 2023 --output-dir outputs --data population_data.csv --show
```

- `--data`: Path to the World Bank `SP.POP.TOTL` CSV file (default: `population_data.csv`).
- `--output-dir`: Directory for saved PNG figures (default: `outputs`).
- `--year`: Target year for cross-sectional charts, 1960–2023 (default: `2023`).
- `--show`: Display interactive matplotlib windows after saving each chart.

## Methodology Notes

1. **CSV header parsing (`header=3`):** `population_data.csv` begins with 3 metadata lines (`Data Source`, `Last Updated Date`, and a blank line). Passing `header=3` (0-indexed) uses row 4 as the actual column header (`Country Name`, `Country Code`, `Indicator Name`, `Indicator Code`, `1960`–`2023`).
2. **Embedded `Metadata_Country` parsing:** The bottom half of `population_data.csv` contains the World Bank `Metadata_Country` table. When loaded with `header=3`, rows whose `Indicator Name` column is one of `{'High income', 'Upper middle income', 'Lower middle income', 'Low income'}` hold the real 3-letter ISO/World Bank country code inside the `Country Name` column. Retaining those 216 codes plus explicitly adding `'VEN'` (Venezuela, RB) yields the exact 217 sovereign economies.
3. **Economy sum vs. World (`WLD`) aggregate:** In 2023, the 217 economies sum to **8,038,502,718** versus the reported World aggregate of **8,061,876,001** (a difference of **23,373,283**, reflecting territories/economies included in the World aggregate outside the 217 separately listed economies).
4. **Linear regression scope:** `scikit-learn`'s `LinearRegression` fits an OLS straight line to the 64 annual `WLD` totals (1960–2023). Because global population growth follows demographic transition dynamics (currently slowing fertility rates), the 2030 figure (**8.64B**) is reported strictly as a **linear extrapolation baseline**, not a demographic forecast.

## Data Source

- [World Bank Open Data — Population, total (`SP.POP.TOTL`)](https://data.worldbank.org/indicator/SP.POP.TOTL)
- Snapshot included in this repository: World Development Indicators, Last Updated `2025-01-28`.

## License

MIT License — Copyright (c) 2025 Karthik Prasad M. See [LICENSE](LICENSE) for details.
