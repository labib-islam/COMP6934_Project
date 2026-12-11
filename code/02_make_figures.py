"""Build every report figure from the tables in data/processed/.

Run 01_prepare_data.py first. Then, from the project root:
    python3 code/02_make_figures.py            # all figures
    python3 code/02_make_figures.py 2 5        # only figures 2 and 5

Each figure is one function, saved to figures/ as a PDF (for LaTeX) and a PNG
(for quick viewing). Figures are sized for a 6.5 in text width.

Colour rule used in every figure: members are blue, casual riders are orange,
and each group is also named in text on the figure, so colour is never the
only cue.
"""

import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

# ---------------------------------------------------------------- settings --

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
FIG_DIR = PROJECT_ROOT / "figures"

MAP_MONTH = "2026-06"  # month used for the station map and top stations

COLORS = {"member": "#257de0", "casual": "#f47230"}
NAMES = {"member": "Members", "casual": "Casual riders"}
GROUPS = ["member", "casual"]
MONTH_NAMES = {"2026-01": "Jan", "2026-04": "Apr", "2026-06": "Jun",
               "2026-09": "Sep"}
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"

# One-hue sequential ramp (light -> dark blue) for the heatmap.
SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f4f8fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced",
                 "#2370cd", "#1757ac", "#0e3d7e"])

WIDTH = 6.5  # inches

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.labelsize": 9,
    "axes.labelcolor": TEXT,
    "axes.edgecolor": "#b3b3b3",
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "xtick.labelcolor": TEXT_2,
    "ytick.labelcolor": TEXT_2,
    "text.color": TEXT,
    "legend.frameon": False,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
    "pdf.fonttype": 42,  # embed TrueType so text stays selectable in the PDF
})


def save(fig: plt.Figure, name: str) -> None:
    FIG_DIR.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"{name}.{ext}", dpi=200 if ext == "png" else None)
    plt.close(fig)
    print(f"wrote figures/{name}.pdf")


def read(name: str, **kwargs) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / name, **kwargs)


# ------------------------------------------------ Figure 1: stacked bar --

def fig1_trips_per_month() -> None:
    """Average trips per day in each month, stacked by rider group.

    Supports: members carry most of the system all year, but the casual share
    grows sharply from winter to summer.
    """
    df = read("monthly_summary.csv")
    per_day = (df.groupby(["month", "member_casual"])
                 .agg(trips=("trips", "sum"), n_days=("n_days", "first")))
    per_day = (per_day["trips"] / per_day["n_days"]).unstack()[GROUPS]
    months = list(per_day.index)
    x = np.arange(len(months))

    fig, ax = plt.subplots(figsize=(WIDTH, 3.0))
    bottom = np.zeros(len(months))
    for group in GROUPS:
        vals = per_day[group].to_numpy() / 1000
        ax.bar(x, vals, width=0.55, bottom=bottom, color=COLORS[group],
               edgecolor="white", linewidth=1.5, label=NAMES[group])
        bottom += vals

    share = per_day["casual"] / per_day.sum(axis=1) * 100
    for xi, total, s in zip(x, bottom, share):
        ax.text(xi, total + 3, f"{total:.0f}k / day\n{s:.0f}% casual",
                ha="center", va="bottom", fontsize=8.5, color=TEXT)

    ax.set_xticks(x, [MONTH_NAMES[m] + " 2026" for m in months])
    ax.set_ylabel("Average trips per day (thousands)")
    ax.set_ylim(0, bottom.max() * 1.25)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncols=2)
    ax.set_title("Trips per day by month and rider group")
    save(fig, "fig1_trips_per_month")


# --------------------------------------------- Figure 2: hourly lines ----

def hourly_share() -> pd.DataFrame:
    """Share of each group's trips by weekday and hour, pooled over months.

    Trips are first turned into an average per calendar day (trips divided by
    the number of such weekdays), then into a share of that group's average
    day, so groups of very different size can be compared on one axis.
    """
    df = read("hourly.csv")
    g = (df.groupby(["member_casual", "weekday", "hour"])
           .agg(trips=("trips", "sum"), n_days=("n_days", "sum")))
    # n_days is repeated for every hour; per weekday it is the same for all
    # hours, so dividing per row gives the average trips per such day.
    g["per_day"] = g["trips"] / g["n_days"]
    g = g.reset_index()
    weekly_total = g.groupby("member_casual")["per_day"].transform("sum")
    g["share_week"] = g["per_day"] / weekly_total * 100
    return g


def fig2_hour_of_day() -> None:
    """Hour-of-day profile for weekdays and weekends, one line per group.

    Supports: members ride at commute peaks on weekdays; casual riders build
    to an afternoon peak and ride relatively more at weekends.
    """
    g = hourly_share()
    g["daytype"] = np.where(g["weekday"] >= 5, "Weekend", "Weekday")
    prof = (g.groupby(["member_casual", "daytype", "hour"])["per_day"].mean()
              .reset_index())
    # Normalise each group's weekday and weekend curve to % of that day's trips.
    prof["share"] = (prof["per_day"]
                     / prof.groupby(["member_casual", "daytype"])["per_day"]
                           .transform("sum") * 100)

    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.8), sharey=True)
    for ax, daytype in zip(axes, ["Weekday", "Weekend"]):
        for group in GROUPS:
            d = prof[(prof["member_casual"] == group) & (prof["daytype"] == daytype)]
            ax.plot(d["hour"], d["share"], color=COLORS[group], lw=2,
                    label=NAMES[group])
        ax.set_title(f"{daytype}s")
        ax.set_xticks(range(0, 24, 3), [f"{h:02d}" for h in range(0, 24, 3)])
        ax.set_xlim(0, 23)
        ax.set_xlabel("Hour trip started")
    axes[0].set_ylabel("Share of the day's trips (%)")
    axes[0].set_ylim(0, None)

    # Direct labels on the weekday panel, placed in empty space with a short
    # leader to each curve: members at the morning peak, casual riders at the
    # midday hump where the casual curve sits above the member curve.
    wk = prof[prof["daytype"] == "Weekday"].set_index(["member_casual", "hour"])["share"]
    axes[0].annotate("Members", (8, wk["member", 8]), xytext=(1.0, wk["member", 8] + 1.0),
                     color=TEXT, fontsize=8.5,
                     arrowprops=dict(arrowstyle="-", color=TEXT_2, lw=0.6))
    axes[0].annotate("Casual riders", (13, wk["casual", 13]), xytext=(11.5, 1.2),
                     color=TEXT, fontsize=8.5,
                     arrowprops=dict(arrowstyle="-", color=TEXT_2, lw=0.6))
    axes[1].legend(loc="upper left")
    fig.tight_layout()
    save(fig, "fig2_hour_of_day")


# --------------------------------------------------- Figure 3: heatmap ---

def fig3_week_heatmap() -> None:
    """Hour x weekday heatmap of each group's share of weekly trips.

    Supports: the same rhythm in denser form; members' activity is a weekday
    grid of commute stripes, casual activity shifts to weekend afternoons.
    """
    g = hourly_share()
    vmax = g["share_week"].max()

    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.6), sharey=True)
    for ax, group in zip(axes, GROUPS):
        m = (g[g["member_casual"] == group]
               .pivot(index="weekday", columns="hour", values="share_week"))
        im = ax.imshow(m.to_numpy(), aspect="auto", cmap=SEQ_BLUE,
                       vmin=0, vmax=vmax, interpolation="nearest")
        ax.set_title(NAMES[group])
        ax.set_xticks(range(0, 24, 3), [f"{h:02d}" for h in range(0, 24, 3)])
        ax.set_yticks(range(7), WEEKDAYS)
        ax.set_xlabel("Hour trip started")
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
    cbar = fig.colorbar(im, ax=axes, shrink=0.9, pad=0.02)
    cbar.set_label("Share of the group's weekly trips (%)", color=TEXT)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(length=0)
    save(fig, "fig3_week_heatmap")


# ------------------------------------------------- Figure 4: histogram ---

def fig4_duration_histogram() -> None:
    """Distribution of trip duration, one outline per group, all months.

    Supports: members cluster at short, direct trips; casual riders have a
    longer, flatter distribution with a heavier tail.
    """
    hist = read("duration_hist.csv")
    h = hist.groupby(["member_casual", "bin_start_min"])["trips"].sum().reset_index()
    h["share"] = h["trips"] / h.groupby("member_casual")["trips"].transform("sum") * 100
    max_min = 60
    ymax = h["share"].max() * 1.15

    fig, ax = plt.subplots(figsize=(WIDTH, 2.8))
    for group, label_y in zip(GROUPS, [0.93, 0.78]):
        d = h[h["member_casual"] == group].sort_values("bin_start_min")
        edges = np.append(d["bin_start_min"].to_numpy(), d["bin_start_min"].max() + 1)
        ax.stairs(d["share"].to_numpy(), edges, color=COLORS[group], lw=2,
                  label=NAMES[group])
        # Median from the pooled 1-minute histogram (bin midpoint, so it is
        # accurate to about half a minute).
        cum = (d["trips"].cumsum() / d["trips"].sum()).to_numpy()
        median = d["bin_start_min"].to_numpy()[np.searchsorted(cum, 0.5)] + 0.5
        ax.axvline(median, color=COLORS[group], lw=1, ls=(0, (3, 2)))
        ax.text(median + 0.8, ymax * label_y, f"{NAMES[group]}: median {median:.0f} min",
                fontsize=8.5, color=TEXT, va="top")
        tail = d.loc[d["bin_start_min"] >= 30, "trips"].sum() / d["trips"].sum() * 100
        print(f"    {group}: median ~{median:.1f} min, "
              f"{tail:.1f}% of trips are 30 min or longer")
    ax.set_ylim(0, ymax)

    ax.set_xlim(0, max_min)
    ax.set_xticks(range(0, max_min + 1, 5))
    ax.set_xlabel("Trip duration (minutes, trips up to 60 min shown)")
    ax.set_ylabel("Share of the group's trips (%)")
    ax.legend(loc="upper right")
    ax.set_title("How long trips last")
    save(fig, "fig4_duration_histogram")


# --------------------------------------------------------- Figure 5: map -

LANDMARKS = {
    "Central Park": (40.7812, -73.9665),
    "Midtown": (40.7549, -73.9840),
    "Lower Manhattan": (40.7075, -74.0113),
    "Williamsburg": (40.7081, -73.9571),
    "Prospect Park": (40.6602, -73.9690),
}


def fig5_station_map() -> None:
    """Start stations sized by each group's share of trips, one panel each.

    Supports: member trips spread across the Manhattan core and inner
    Brooklyn; casual trips concentrate around Central Park and the waterfront.
    """
    st = read("stations.csv", dtype={"start_station_id": "str"})
    st = st[st["month"] == MAP_MONTH].copy()
    st["share"] = st["trips"] / st.groupby("member_casual")["trips"].transform("sum") * 100
    lat0 = st["lat"].median()

    lat_lim = (40.635, 40.835)
    lng_lim = (-74.04, -73.90)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 4.6), sharex=True, sharey=True)
    for ax, group in zip(axes, GROUPS):
        # Light grey dots for every station give the network outline.
        all_st = st.drop_duplicates("start_station_id")
        ax.scatter(all_st["lng"], all_st["lat"], s=1.5, color="#d0d0d0",
                   linewidths=0, zorder=1)
        d = st[st["member_casual"] == group].sort_values("share")
        ax.scatter(d["lng"], d["lat"], s=d["share"] * 220, color=COLORS[group],
                   alpha=0.55, edgecolors="white", linewidths=0.3, zorder=2)
        for name, (la, lo) in LANDMARKS.items():
            ax.text(lo, la, name, fontsize=7, color=TEXT, ha="center",
                    va="center", zorder=3,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none",
                              alpha=0.75))
        ax.set_title(NAMES[group])
        ax.set_aspect(1 / np.cos(np.radians(lat0)))
        ax.set_xlim(*lng_lim)
        ax.set_ylim(*lat_lim)
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)

    fig.suptitle(f"Where trips start ({MONTH_NAMES[MAP_MONTH]} 2026), "
                 "circle area = share of the group's trips",
                 x=0.02, ha="left", fontsize=9.5, fontweight="bold")
    fig.tight_layout()
    # Size key, below the maps so it covers no stations.
    handles = [axes[1].scatter([], [], s=share * 220, color=TEXT_2, alpha=0.55,
                               label=f"{share:.1f}% of the group's trips")
               for share in (0.1, 0.3, 0.6)]
    fig.legend(handles=handles, loc="lower center", ncols=3, fontsize=7.5,
               bbox_to_anchor=(0.5, -0.04), handletextpad=0.4, columnspacing=2.0)
    save(fig, "fig5_station_map")


# -------------------------------------------- Figure 6: top stations -----

def fig6_top_stations(n: int = 10) -> None:
    """Top start stations for each group, as a share of the group's trips.

    Supports: names the places behind the map; casual riders' top stations
    are parks and waterfronts, members' are transit and office hubs.
    """
    st = read("stations.csv", dtype={"start_station_id": "str"})
    st = st[st["month"] == MAP_MONTH].copy()
    st["share"] = st["trips"] / st.groupby("member_casual")["trips"].transform("sum") * 100

    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.4), sharex=True)
    for ax, group in zip(axes, GROUPS):
        d = st[st["member_casual"] == group].nlargest(n, "share").iloc[::-1]
        y = np.arange(len(d))
        ax.barh(y, d["share"], height=0.65, color=COLORS[group])
        ax.set_yticks(y, d["start_station_name"], fontsize=7.5)
        for yi, v in zip(y, d["share"]):
            ax.text(v + 0.01, yi, f"{v:.2f}%", va="center", fontsize=7, color=TEXT_2)
        ax.set_title(NAMES[group])
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Share of the group's trips (%)")
    axes[0].set_xlim(0, st.groupby("member_casual")["share"].max().max() * 1.25)
    fig.suptitle(f"Top {n} start stations ({MONTH_NAMES[MAP_MONTH]} 2026)",
                 x=0.02, ha="left", fontsize=9.5, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig6_top_stations")


# ------------------------------------------------ Figure 7: box plot -----

def fig7_daily_by_season() -> None:
    """Daily trips per month for each group, as box plots on a log axis.

    On a log axis equal heights mean equal ratios, so the steeper climb of
    the casual boxes means casual use grows proportionally more in warm
    months, and their taller boxes mean more day-to-day variation.
    Supports: season changes casual use far more than member use.
    """
    daily = read("daily.csv")
    months = sorted(daily["month"].unique())
    offsets = {"member": -0.18, "casual": 0.18}

    fig, ax = plt.subplots(figsize=(WIDTH, 3.0))
    for group in GROUPS:
        data = [daily.loc[(daily["month"] == m) & (daily["member_casual"] == group),
                          "trips"].to_numpy() for m in months]
        pos = np.arange(len(months)) + offsets[group]
        ax.boxplot(data, positions=pos, widths=0.3, patch_artist=True,
                   showfliers=True,
                   boxprops=dict(facecolor=COLORS[group], edgecolor=COLORS[group],
                                 alpha=0.85),
                   medianprops=dict(color="white", lw=1.5),
                   whiskerprops=dict(color=COLORS[group], lw=1.2),
                   capprops=dict(color=COLORS[group], lw=1.2),
                   flierprops=dict(marker="o", markersize=3,
                                   markerfacecolor=COLORS[group],
                                   markeredgecolor="none", alpha=0.7))
        med = [np.median(x) for x in data]
        print(f"    {group}: median daily trips "
              + ", ".join(f"{MONTH_NAMES[m]} {v:,.0f}" for m, v in zip(months, med))
              + f"  (Jun/Jan = {med[2] / med[0]:.1f}x)")

    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(
        lambda v, _: f"{v / 1000:g}k"))
    ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.set_yticks([1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000])
    ax.set_xticks(range(len(months)), [MONTH_NAMES[m] + " 2026" for m in months])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Trips per day (log scale)")
    handles = [mpl.patches.Patch(color=COLORS[g], label=NAMES[g]) for g in GROUPS]
    ax.legend(handles=handles, loc="lower right", ncols=2)
    ax.set_title("Daily trips by month (each box = the days of one month)")
    save(fig, "fig7_daily_by_season")


# -------------------------------------------------------------------- main --

FIGURES = {
    1: fig1_trips_per_month,
    2: fig2_hour_of_day,
    3: fig3_week_heatmap,
    4: fig4_duration_histogram,
    5: fig5_station_map,
    6: fig6_top_stations,
    7: fig7_daily_by_season,
}


def main(args: list[str]) -> None:
    chosen = [int(a) for a in args] if args else list(FIGURES)
    for n in chosen:
        print(f"Figure {n}: {FIGURES[n].__name__}")
        FIGURES[n]()


if __name__ == "__main__":
    main(sys.argv[1:])
