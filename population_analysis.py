"""World Bank Population Analysis & Linear Trend Modeling (1960-2023).

Loads the World Bank World Development Indicators (SP.POP.TOTL) CSV, separates
sovereign countries/economies from World Bank regional and income aggregates
using the embedded Metadata_Country block, prints verified summary statistics,
fits an ordinary least squares (OLS) linear regression baseline on global
population (1960-2023), and saves four publication-quality figures to outputs/.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

# Constants matching World Bank SP.POP.TOTL CSV layout
HEADER_ROW_INDEX = 3  # 0-indexed: row 4 is the data header after 3 metadata lines
INCOME_GROUPS = {
    "High income",
    "Upper middle income",
    "Lower middle income",
    "Low income",
}
# Venezuela, RB is unclassified in the 2025 World Bank income metadata block
# and must be explicitly retained alongside the 216 income-classified economies.
UNCLASSIFIED_ECONOMIES = {"VEN"}
EXCLUDED_AGGREGATE_CODE = "INX"
WORLD_CODE = "WLD"
YEAR_START = 1960
YEAR_END = 2023
PROJECTION_YEAR = 2030
YEAR_COLUMNS = [str(y) for y in range(YEAR_START, YEAR_END + 1)]


def format_population(value: float, precision: int = 2) -> str:
    """Format a population count cleanly as B, M, K, or raw integer."""
    abs_val = abs(value)
    if abs_val >= 1e9:
        return f"{value / 1e9:.{precision}f}B"
    if abs_val >= 1e6:
        return f"{value / 1e6:.{precision}f}M"
    if abs_val >= 1e3:
        return f"{value / 1e3:.{precision}f}K"
    return f"{value:,.0f}"


def load_and_split_data(
    csv_path: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, dict]:
    """Load the World Bank CSV and split into economies, aggregates, and World.

    The source CSV appends the World Bank Metadata_Country table below the
    data rows. When read with header=3, rows whose 'Indicator Name' falls in
    INCOME_GROUPS hold the actual 3-letter country code in 'Country Name'.
    """
    raw_df = pd.read_csv(csv_path, header=HEADER_ROW_INDEX)

    # Extract real country codes from the appended Metadata_Country block
    classified_codes = set(
        raw_df.loc[raw_df["Indicator Name"].isin(INCOME_GROUPS), "Country Name"]
        .dropna()
        .astype(str)
        .str.strip()
    )
    economy_codes = classified_codes | UNCLASSIFIED_ECONOMIES

    # Keep only 'Population, total' indicator rows
    pop_df = raw_df.loc[raw_df["Indicator Name"] == "Population, total"].copy()
    pop_df["Country Code"] = pop_df["Country Code"].astype(str).str.strip()
    pop_df["Country Name"] = pop_df["Country Name"].astype(str).str.strip()

    for col in YEAR_COLUMNS:
        pop_df[col] = pd.to_numeric(pop_df[col], errors="coerce")

    is_economy = pop_df["Country Code"].isin(economy_codes)
    economies_df = pop_df.loc[is_economy].copy().reset_index(drop=True)
    excluded_df = pop_df.loc[~is_economy].copy().reset_index(drop=True)

    world_rows = pop_df.loc[pop_df["Country Code"] == WORLD_CODE]
    if world_rows.empty:
        raise ValueError(f"World aggregate row ('{WORLD_CODE}') not found in {csv_path}")
    world_series = world_rows.iloc[0][YEAR_COLUMNS].astype(float)
    world_series.index = world_series.index.astype(int)

    audit = {
        "total_pop_rows": len(pop_df),
        "income_classified_count": len(classified_codes),
        "explicitly_included": sorted(UNCLASSIFIED_ECONOMIES),
        "economy_count": len(economies_df),
        "excluded_count": len(excluded_df),
        "excluded_not_classified": int(
            (excluded_df["Country Code"] == EXCLUDED_AGGREGATE_CODE).sum()
        ),
    }
    return economies_df, excluded_df, world_series, audit


def verify_dataset(
    economies_df: pd.DataFrame,
    world_series: pd.Series,
    audit: dict,
    latest_year: str,
) -> None:
    """Validate dataset integrity and print verification summary."""
    top_2 = economies_df.nlargest(2, latest_year)["Country Code"].tolist()
    if audit["economy_count"] != 217:
        raise AssertionError(f"Expected 217 economies, got {audit['economy_count']}")
    if top_2 != ["IND", "CHN"]:
        raise AssertionError(
            f"Expected India & China as top 2 in {latest_year}, got {top_2}"
        )

    missing_latest = int(economies_df[latest_year].isna().sum())
    sum_economies = float(economies_df[latest_year].sum())
    world_latest = float(world_series.loc[int(latest_year)])

    print("=== Dataset Verification ===")
    print(f"Total 'Population, total' rows : {audit['total_pop_rows']}")
    print(f"Income-classified metadata codes: {audit['income_classified_count']}")
    print(
        f"Explicitly added unclassified  : {', '.join(audit['explicitly_included'])}"
        " (Venezuela, RB)"
    )
    print(f"Retained countries/economies   : {audit['economy_count']}")
    print(
        f"Excluded rows                  : {audit['excluded_count']} "
        f"({audit['excluded_count'] - audit['excluded_not_classified']} aggregates "
        f"+ {audit['excluded_not_classified']} Not classified [{EXCLUDED_AGGREGATE_CODE}])"
    )
    print(f"Missing values in {latest_year}         : {missing_latest}")
    print(
        f"Top 2 check ({latest_year})             : "
        f"1. India (IND), 2. China (CHN) [VERIFIED]"
    )
    print(
        f"Sum of 217 economies ({latest_year})    : {sum_economies:,.0f} "
        f"(World WLD: {world_latest:,.0f}, diff: {world_latest - sum_economies:,.0f})"
    )
    print()


def fit_global_linear_model(world_series: pd.Series, projection_year: int) -> dict:
    """Fit a scikit-learn OLS LinearRegression model on World population."""
    years = world_series.index.to_numpy(dtype=float).reshape(-1, 1)
    populations = world_series.to_numpy(dtype=float)

    model = LinearRegression()
    model.fit(years, populations)
    predictions = model.predict(years)

    slope = float(model.coef_[0])
    intercept = float(model.intercept_)
    r2 = float(model.score(years, populations))
    rmse = float(root_mean_squared_error(populations, predictions))
    mae = float(mean_absolute_error(populations, predictions))
    proj_df = np.array([[float(projection_year)]])
    projected_pop = float(model.predict(proj_df)[0])

    return {
        "model": model,
        "years": years.ravel().astype(int),
        "actual": populations,
        "predicted": predictions,
        "slope": slope,
        "intercept": intercept,
        "r2": r2,
        "rmse": rmse,
        "mae": mae,
        "projection_year": projection_year,
        "projected_pop": projected_pop,
    }


def configure_style() -> None:
    """Apply clean, publication-ready matplotlib & seaborn styling."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CCCCCC",
            "axes.linewidth": 0.8,
            "axes.titlesize": 14,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.labelcolor": "#222222",
            "xtick.color": "#333333",
            "ytick.color": "#333333",
            "grid.color": "#E6E6E6",
            "grid.linewidth": 0.7,
            "font.family": "DejaVu Sans",
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
        }
    )


def add_panel_titles(ax, title: str, subtitle: str) -> None:
    """Place a left-aligned title above a subtitle directly aligned to the axes."""
    ax.text(
        0.0,
        1.105,
        title,
        transform=ax.transAxes,
        fontsize=14,
        fontweight="bold",
        color="#111827",
        ha="left",
        va="bottom",
    )
    ax.text(
        0.0,
        1.04,
        subtitle,
        transform=ax.transAxes,
        fontsize=9.4,
        fontweight="normal",
        color="#555555",
        ha="left",
        va="bottom",
    )


def plot_top10_countries(
    top10: pd.DataFrame,
    latest_year: str,
    world_total: float,
    output_path: Path,
    show: bool,
) -> None:
    """Save horizontal bar chart of the Top 10 countries by population."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    # Sort descending so the #1 country (India) renders at the top in seaborn
    data = top10.copy().sort_values(latest_year, ascending=False)
    display_labels = {
        "Russian Federation": "Russia",
        "United States": "United States",
    }
    data["Display Name"] = data["Country Name"].map(
        lambda x: display_labels.get(x, x)
    )
    data["Pop_Millions"] = data[latest_year] / 1e6

    # Emphasize India & China slightly while staying cohesive and colorblind-safe
    colors = [
        "#1F4E79" if code in {"IND", "CHN"} else "#4A90C2"
        for code in data["Country Code"]
    ]

    fig, ax = plt.subplots(figsize=(10.5, 6.3))
    sns.barplot(
        data=data,
        y="Display Name",
        x="Pop_Millions",
        hue="Display Name",
        palette=colors,
        legend=False,
        edgecolor="none",
        ax=ax,
    )

    max_val = data["Pop_Millions"].max()
    ax.set_xlim(0, max_val * 1.25)

    for bar, (_, row) in zip(ax.patches, data.iterrows()):
        pop_val = row[latest_year]
        share = (pop_val / world_total) * 100
        label = f"{format_population(pop_val, 2)} ({share:.1f}%)"
        ax.text(
            bar.get_width() + max_val * 0.015,
            bar.get_y() + bar.get_height() / 2,
            label,
            va="center",
            ha="left",
            fontsize=9.5,
            color="#222222",
            fontweight="bold" if row["Country Code"] in {"IND", "CHN"} else "normal",
        )

    add_panel_titles(
        ax,
        f"Top 10 Most Populous Countries ({latest_year})",
        "Excludes World Bank regional and income aggregates (n = 217 economies)  |  % = share of World total",
    )
    ax.set_xlabel("Population (Millions)")
    ax.set_ylabel("")
    ax.xaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:,.0f}M")
    )
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", linestyle="-", alpha=0.8)
    sns.despine(ax=ax, left=False, bottom=False)

    fig.text(
        0.02,
        0.012,
        "Source: World Bank, World Development Indicators (SP.POP.TOTL, updated 2025-01-28)",
        fontsize=8,
        color="#666666",
    )
    plt.tight_layout(rect=(0, 0.03, 1, 0.90))
    fig.savefig(output_path)
    if show:
        plt.show()
    plt.close(fig)


def plot_population_distribution(
    populations: pd.Series,
    latest_year: str,
    output_path: Path,
    show: bool,
) -> None:
    """Save log10-scaled histogram + KDE with median, mean, and IQR annotations."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    log_pop = np.log10(populations)
    median_val = float(populations.median())
    mean_val = float(populations.mean())
    q1_val = float(populations.quantile(0.25))
    q3_val = float(populations.quantile(0.75))
    iqr_val = q3_val - q1_val
    min_val = float(populations.min())
    max_val = float(populations.max())

    fig, ax = plt.subplots(figsize=(10.5, 6.0))

    # Shaded IQR band
    ax.axvspan(
        np.log10(q1_val),
        np.log10(q3_val),
        color="#AED6F1",
        alpha=0.28,
        zorder=0,
        label=f"IQR (Q1–Q3): {format_population(q1_val, 2)} – {format_population(q3_val, 2)}",
    )

    sns.histplot(
        log_pop,
        bins=22,
        kde=True,
        color="#2E86AB",
        edgecolor="white",
        linewidth=0.6,
        alpha=0.72,
        line_kws={"color": "#163A59", "linewidth": 2.0},
        ax=ax,
    )

    # Vertical reference lines for Median and Mean
    ax.axvline(
        np.log10(median_val),
        color="#D95F02",
        linestyle="--",
        linewidth=2.0,
        label=f"Median: {format_population(median_val, 2)}",
    )
    ax.axvline(
        np.log10(mean_val),
        color="#C0392B",
        linestyle=":",
        linewidth=2.2,
        label=f"Mean: {format_population(mean_val, 2)}",
    )

    # Human-readable population tick labels on log10 axis
    tick_powers = [4, 5, 6, 7, 8, 9]
    tick_labels = ["10K", "100K", "1M", "10M", "100M", "1B"]
    ax.set_xticks(tick_powers)
    ax.set_xticklabels(tick_labels)
    ax.set_xlim(3.7, 9.5)

    # Summary statistics callout box
    stats_text = (
        f"Summary Statistics (n = {len(populations)})\n"
        f"Min:    {format_population(min_val, 2)}\n"
        f"Q1:     {format_population(q1_val, 2)}\n"
        f"Median: {format_population(median_val, 2)}\n"
        f"Mean:   {format_population(mean_val, 2)}\n"
        f"Q3:     {format_population(q3_val, 2)}\n"
        f"IQR:    {format_population(iqr_val, 2)}\n"
        f"Max:    {format_population(max_val, 2)}"
    )
    ax.text(
        0.025,
        0.955,
        stats_text,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.8,
        family="DejaVu Sans Mono",
        bbox={
            "boxstyle": "round,pad=0.5",
            "facecolor": "#F8FAFC",
            "edgecolor": "#CBD5E1",
            "linewidth": 0.9,
        },
    )

    add_panel_titles(
        ax,
        f"Distribution of Country Populations ({latest_year}, Log₁₀ Scale)",
        "Log₁₀ transformation resolves severe right-skewness across 217 sovereign economies",
    )
    ax.set_xlabel("Population (Log₁₀ Scale)")
    ax.set_ylabel("Number of Countries / Economies")
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=9)
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", linestyle="-", alpha=0.8)
    sns.despine(ax=ax)

    fig.text(
        0.02,
        0.012,
        "Source: World Bank, World Development Indicators (SP.POP.TOTL, updated 2025-01-28)",
        fontsize=8,
        color="#666666",
    )
    plt.tight_layout(rect=(0, 0.03, 1, 0.90))
    fig.savefig(output_path)
    if show:
        plt.show()
    plt.close(fig)


def plot_global_trend(
    reg: dict,
    output_path: Path,
    show: bool,
) -> None:
    """Save global population (WLD) trend with scikit-learn LinearRegression baseline."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    years = reg["years"]
    actual_b = reg["actual"] / 1e9
    pred_b = reg["predicted"] / 1e9

    ext_years = np.arange(YEAR_END, reg["projection_year"] + 1, dtype=float)
    ext_pred_b = reg["model"].predict(ext_years.reshape(-1, 1)) / 1e9
    proj_year = reg["projection_year"]
    proj_b = reg["projected_pop"] / 1e9

    fig, ax = plt.subplots(figsize=(10.5, 6.0))

    # Actual World series
    ax.plot(
        years,
        actual_b,
        color="#1F4E79",
        linewidth=2.6,
        label="Actual World Population (WLD)",
        zorder=3,
    )
    ax.fill_between(years, actual_b, color="#1F4E79", alpha=0.07, zorder=1)

    # OLS fit (1960-2023)
    ax.plot(
        years,
        pred_b,
        color="#D95F02",
        linewidth=2.0,
        linestyle="--",
        label="OLS Linear Trend (1960–2023)",
        zorder=4,
    )
    # Extrapolation to 2030
    ax.plot(
        ext_years,
        ext_pred_b,
        color="#D95F02",
        linewidth=2.0,
        linestyle=":",
        label=f"Linear Extrapolation Baseline (to {proj_year})",
        zorder=4,
    )

    # Highlight 1960, 2023, and 2030 baseline
    ax.scatter(
        [years[0], years[-1]],
        [actual_b[0], actual_b[-1]],
        color="#1F4E79",
        s=50,
        zorder=5,
    )
    ax.scatter(
        [proj_year],
        [proj_b],
        color="#D95F02",
        edgecolor="white",
        linewidth=1.2,
        s=75,
        zorder=6,
    )

    ax.annotate(
        f"1960\n{actual_b[0]:.2f}B",
        xy=(years[0], actual_b[0]),
        xytext=(years[0] + 1.5, actual_b[0] + 0.65),
        fontsize=9,
        color="#1F4E79",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#1F4E79", "lw": 0.9},
    )
    ax.annotate(
        f"2023\n{actual_b[-1]:.2f}B",
        xy=(years[-1], actual_b[-1]),
        xytext=(years[-1] - 12.0, actual_b[-1] + 0.55),
        fontsize=9,
        color="#1F4E79",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#1F4E79", "lw": 0.9},
    )
    ax.annotate(
        f"{proj_year} Linear Baseline\n{proj_b:.2f}B",
        xy=(proj_year, proj_b),
        xytext=(proj_year - 1.0, proj_b - 1.75),
        ha="right",
        fontsize=9,
        color="#B84B00",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#D95F02", "lw": 1.0},
    )

    # Model summary box
    slope_m = reg["slope"] / 1e6
    model_text = (
        "OLS Linear Regression (scikit-learn)\n"
        f"Slope:     +{slope_m:.2f}M people/year\n"
        f"R²:        {reg['r2']:.4f}\n"
        f"RMSE:      {format_population(reg['rmse'], 2)}\n"
        f"MAE:       {format_population(reg['mae'], 2)}\n"
        f"{proj_year} est.: {proj_b:.2f}B (baseline)"
    )
    ax.text(
        0.025,
        0.955,
        model_text,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.8,
        family="DejaVu Sans Mono",
        bbox={
            "boxstyle": "round,pad=0.5",
            "facecolor": "#FFF9F2",
            "edgecolor": "#E6C7A3",
            "linewidth": 0.9,
        },
    )

    add_panel_titles(
        ax,
        f"Global Population Growth & Linear Regression Trend ({YEAR_START}–{YEAR_END})",
        f"World (WLD) aggregate fitted with OLS linear regression; extension to {proj_year} is a linear baseline, not a demographic forecast",
    )
    ax.set_xlabel("Year")
    ax.set_ylabel("Total Population (Billions)")
    ax.set_xlim(YEAR_START - 2, proj_year + 3)
    ax.set_ylim(2.4, 9.6)
    ax.yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda y, _: f"{y:.1f}B")
    )
    ax.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        fontsize=9,
    )
    sns.despine(ax=ax)

    fig.text(
        0.02,
        0.012,
        "Source: World Bank, World Development Indicators (SP.POP.TOTL, WLD aggregate, updated 2025-01-28)",
        fontsize=8,
        color="#666666",
    )
    plt.tight_layout(rect=(0, 0.03, 1, 0.90))
    fig.savefig(output_path)
    if show:
        plt.show()
    plt.close(fig)


def plot_top5_growth_trends(
    economies_df: pd.DataFrame,
    latest_year: str,
    output_path: Path,
    show: bool,
) -> None:
    """Save multi-line growth trend chart for the Top 5 countries (1960-2023)."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    top5 = economies_df.nlargest(5, latest_year).copy()
    years = np.array([int(y) for y in YEAR_COLUMNS])

    # Colorblind-safe distinct palette
    palette = {
        "IND": "#D95F02",  # Orange (India)
        "CHN": "#1F4E79",  # Deep blue (China)
        "USA": "#2CA02C",  # Green
        "IDN": "#7B4EA3",  # Purple
        "PAK": "#17A2B8",  # Teal
    }

    fig, ax = plt.subplots(figsize=(10.8, 6.2))

    end_positions = []
    for _, row in top5.iterrows():
        code = row["Country Code"]
        name = row["Country Name"]
        vals_b = row[YEAR_COLUMNS].to_numpy(dtype=float) / 1e9
        color = palette.get(code, "#555555")
        ax.plot(years, vals_b, color=color, linewidth=2.4, zorder=3)
        ax.scatter([years[-1]], [vals_b[-1]], color=color, s=36, zorder=4)
        end_positions.append((vals_b[-1], name, code, color, row[latest_year]))

    # Avoid vertical label overlap for India/China and USA/Indonesia/Pakistan
    end_positions.sort(key=lambda item: item[0], reverse=True)
    label_y_offsets = {
        "IND": 0.055,
        "CHN": -0.075,
        "USA": 0.055,
        "IDN": 0.00,
        "PAK": -0.055,
    }
    for y_val, name, code, color, raw_val in end_positions:
        y_text = y_val + label_y_offsets.get(code, 0.0)
        ax.text(
            years[-1] + 1.2,
            y_text,
            f"{name} ({format_population(raw_val, 2)})",
            color=color,
            fontsize=9.3,
            fontweight="bold",
            va="center",
            ha="left",
        )

    # Highlight India overtaking China
    ind_2023 = float(top5.loc[top5["Country Code"] == "IND", latest_year].iloc[0]) / 1e9
    ax.annotate(
        "India surpasses China\nin 2023 (1.44B vs 1.41B)",
        xy=(2023, ind_2023),
        xytext=(1998, 1.54),
        fontsize=8.6,
        color="#A64600",
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "#FFF5EB",
            "edgecolor": "#E8B088",
            "linewidth": 0.8,
        },
        arrowprops={"arrowstyle": "->", "color": "#D95F02", "lw": 1.0, "connectionstyle": "arc3,rad=-0.12"},
    )

    add_panel_titles(
        ax,
        f"Population Growth Trajectories of the Top 5 Countries ({YEAR_START}–{YEAR_END})",
        "Ranked by 2023 total population across 217 sovereign economies  |  Direct end-of-series labels",
    )
    ax.set_xlabel("Year")
    ax.set_ylabel("Total Population (Billions)")
    ax.set_xlim(YEAR_START - 1, YEAR_END + 18.0)
    ax.set_ylim(0, 1.72)
    ax.yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda y, _: f"{y:.1f}B")
    )
    ax.grid(axis="both", linestyle="-", alpha=0.8)
    sns.despine(ax=ax)

    fig.text(
        0.02,
        0.012,
        "Source: World Bank, World Development Indicators (SP.POP.TOTL, updated 2025-01-28)",
        fontsize=8,
        color="#666666",
    )
    plt.tight_layout(rect=(0, 0.03, 1, 0.90))
    fig.savefig(output_path)
    if show:
        plt.show()
    plt.close(fig)


def print_summary_report(
    economies_df: pd.DataFrame,
    world_series: pd.Series,
    reg: dict,
    latest_year: str,
) -> None:
    """Print detailed verified metrics to stdout."""
    pop_latest = economies_df[latest_year]
    world_latest = float(world_series.loc[int(latest_year)])
    world_1960 = float(world_series.loc[YEAR_START])

    q1 = float(pop_latest.quantile(0.25))
    median = float(pop_latest.median())
    mean = float(pop_latest.mean())
    q3 = float(pop_latest.quantile(0.75))
    iqr = q3 - q1

    top10 = economies_df.nlargest(10, latest_year)
    top10_share = (top10[latest_year].sum() / world_latest) * 100

    print(f"=== Top 10 Countries by Population ({latest_year}) ===")
    print(f"{'Rank':<5} {'Code':<5} {'Country':<22} {'Population':>15} {'World Share':>12}")
    print("-" * 63)
    for rank, (_, row) in enumerate(top10.iterrows(), start=1):
        pop_val = row[latest_year]
        share = (pop_val / world_latest) * 100
        print(
            f"{rank:<5} {row['Country Code']:<5} {row['Country Name']:<22} "
            f"{pop_val:>15,.0f} {share:>11.2f}%"
        )
    print("-" * 63)
    print(f"Top 10 combined share of World ({latest_year}): {top10_share:.2f}%\n")

    print(f"=== Distribution Summary ({latest_year}, n = {len(pop_latest)}) ===")
    print(f"Min    : {pop_latest.min():,.0f} ({economies_df.loc[pop_latest.idxmin(), 'Country Name']})")
    print(f"Q1     : {q1:,.0f}")
    print(f"Median : {median:,.0f}")
    print(f"Mean   : {mean:,.0f}")
    print(f"Q3     : {q3:,.0f}")
    print(f"IQR    : {iqr:,.0f}")
    print(f"Max    : {pop_latest.max():,.0f} ({economies_df.loc[pop_latest.idxmax(), 'Country Name']})")
    print(f"Mean/Median ratio: {mean / median:.2f}x (strong right skew)\n")

    print(f"=== Top 5 Growth ({YEAR_START} -> {latest_year}) ===")
    for _, row in economies_df.nlargest(5, latest_year).iterrows():
        p1960 = float(row[str(YEAR_START)])
        p_latest = float(row[latest_year])
        mult = p_latest / p1960
        pct_growth = (mult - 1) * 100
        print(
            f"{row['Country Code']} ({row['Country Name']:<14}): "
            f"{p1960:>14,.0f} -> {p_latest:>14,.0f} ({mult:.2f}x, +{pct_growth:.1f}%)"
        )
    print()

    print(f"=== Global Linear Regression (WLD, {YEAR_START}-{YEAR_END}) ===")
    print(f"1960 World population  : {world_1960:,.0f}")
    print(f"{latest_year} World population  : {world_latest:,.0f} ({world_latest / world_1960:.2f}x growth)")
    print(f"Slope (people/year)    : {reg['slope']:,.2f} (+{reg['slope'] / 1e6:.2f}M/year)")
    print(f"Intercept              : {reg['intercept']:,.2f}")
    print(f"R² score               : {reg['r2']:.6f}")
    print(f"RMSE                   : {reg['rmse']:,.0f} ({reg['rmse'] / 1e6:.2f}M)")
    print(f"MAE                    : {reg['mae']:,.0f} ({reg['mae'] / 1e6:.2f}M)")
    print(
        f"{reg['projection_year']} Linear Baseline   : "
        f"{reg['projected_pop']:,.0f} ({reg['projected_pop'] / 1e9:.2f}B) "
        "[extrapolation baseline, not a demographic forecast]"
    )
    print()


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Analyze World Bank population data and generate publication-ready charts."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("population_data.csv"),
        help="Path to World Bank SP.POP.TOTL CSV file (default: population_data.csv)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory to save generated PNG charts (default: outputs)",
    )
    parser.add_argument(
        "--year",
        type=int,
        default=YEAR_END,
        help=f"Target year for cross-sectional plots (default: {YEAR_END})",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display interactive matplotlib windows after saving PNG files",
    )
    return parser.parse_args()


def main() -> None:
    """Run the full population analysis pipeline and save figures."""
    args = parse_args()
    if not args.show:
        matplotlib.use("Agg")

    latest_year = str(args.year)
    if latest_year not in YEAR_COLUMNS:
        raise ValueError(f"Year must be between {YEAR_START} and {YEAR_END}, got {args.year}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    configure_style()

    economies_df, _, world_series, audit = load_and_split_data(args.data)
    verify_dataset(economies_df, world_series, audit, latest_year)

    reg = fit_global_linear_model(world_series, PROJECTION_YEAR)
    print_summary_report(economies_df, world_series, reg, latest_year)

    top10 = economies_df.nlargest(10, latest_year)
    world_latest = float(world_series.loc[int(latest_year)])

    outputs = [
        args.output_dir / f"top10_countries_{latest_year}.png",
        args.output_dir / f"population_distribution_{latest_year}.png",
        args.output_dir / "global_population_trend.png",
        args.output_dir / "top5_growth_trends.png",
    ]

    plot_top10_countries(top10, latest_year, world_latest, outputs[0], args.show)
    plot_population_distribution(
        economies_df[latest_year], latest_year, outputs[1], args.show
    )
    plot_global_trend(reg, outputs[2], args.show)
    plot_top5_growth_trends(economies_df, latest_year, outputs[3], args.show)

    print("=== Saved Charts ===")
    for path in outputs:
        print(f"  {path} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
