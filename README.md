# Water_Finder_Dr.Mutlu_Zeybek
Water_Finder_Dr.Mutlu_Zeybek

"""
Figures for: Vegetation and Structure as Field Clues for Spring Reconnaissance
in Serpentinite Terrain (Marmaris Peridotite, SW Türkiye)

CRS: WGS 84 / UTM Zone 35N (EPSG:32635)
Requires: numpy, pandas, matplotlib, geopandas, shapely, scipy
Install: pip install numpy pandas matplotlib geopandas shapely scipy

"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

import geopandas as gpd

from shapely.geometry import Point, LineString, Polygon
from scipy.stats import gaussian_kde


# ==========================================================================
# GLOBAL STYLE
# ==========================================================================

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.labelsize": 9,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)

OUT = Path("figures")
OUT.mkdir(exist_ok=True)

CRS = "EPSG:32635"


# ==========================================================================
# PLACEHOLDER DATA — REPLACE WITH REAL GIS LAYERS
# ==========================================================================

XMIN, XMAX = 613000, 614500
YMIN, YMAX = 4082500, 4083600

serp_poly = Polygon(
    [
        (XMIN + 50, YMIN + 50),
        (XMAX - 50, YMIN + 50),
        (XMAX - 50, YMAX - 120),
        (XMAX - 200, YMAX - 40),
        (XMIN + 150, YMAX - 40),
        (XMIN + 50, YMAX - 120),
    ]
)

faults = [
    LineString([(613350, 4083350), (613541, 4083019)]),
    LineString([(613200, 4083000), (613700, 4083400)]),
    LineString([(613480, 4082900), (613480, 4083300)]),
    LineString([(613600, 4082900), (613600, 4083300)]),
    LineString([(613250, 4083200), (613800, 4082800)]),
    LineString([(613300, 4082700), (613900, 4083200)]),
]

fault_types = [
    "conduit",
    "conduit",
    "barrier",
    "conduit",
    "conduit",
    "barrier",
]


# --------------------------------------------------------------------------
# Known springs
# --------------------------------------------------------------------------

rng_springs = np.random.default_rng(42)

known_springs = gpd.GeoDataFrame(
    {
        "id": [f"K{i + 1}" for i in range(17)],
        "flow_Ls": rng_springs.uniform(0.2, 3.0, 17),
    },
    geometry=[
        Point(
            rng_springs.uniform(XMIN + 120, XMAX - 120),
            rng_springs.uniform(YMIN + 100, YMAX - 100),
        )
        for _ in range(17)
    ],
    crs=CRS,
)


# --------------------------------------------------------------------------
# Indicator vegetation clusters
# --------------------------------------------------------------------------

rng_veg = np.random.default_rng(7)


def cluster_points(n, species, rng):
    return gpd.GeoDataFrame(
        {
            "species": [species] * n,
            "n_ind": rng.integers(5, 40, n),
        },
        geometry=[
            Point(
                rng.uniform(XMIN + 150, XMAX - 150),
                rng.uniform(YMIN + 120, YMAX - 120),
            )
            for _ in range(n)
        ],
        crs=CRS,
    )


veg = gpd.GeoDataFrame(
    pd.concat(
        [
            cluster_points(23, "Phragmites australis", rng_veg),
            cluster_points(18, "Liquidambar orientalis", rng_veg),
            cluster_points(34, "Erica manipuliflora", rng_veg),
            cluster_points(41, "Pinus brutia", rng_veg),
        ],
        ignore_index=True,
    ),
    geometry="geometry",
    crs=CRS,
)


# --------------------------------------------------------------------------
# Candidate zones
# --------------------------------------------------------------------------

rng_cand = np.random.default_rng(123)

candidate_zones = []

for i in range(14):
    cx = rng_cand.uniform(XMIN + 200, XMAX - 200)
    cy = rng_cand.uniform(YMIN + 150, YMAX - 150)
    r = rng_cand.uniform(25, 65)

    candidate_zones.append(
        {
            "zone_id": f"C{i + 1}",
            "zone_class": ["A", "B", "C"][i % 3],
            "geometry": Point(cx, cy).buffer(r),
        }
    )

cand_gdf = gpd.GeoDataFrame(
    candidate_zones,
    geometry="geometry",
    crs=CRS,
)


# --------------------------------------------------------------------------
# Checked sites V1–V3
# --------------------------------------------------------------------------

check_sites = gpd.GeoDataFrame(
    {
        "site": ["V1", "V2", "V3"],
        "rule": ["A", "B", "C"],
        "flow_Ls": [1.2, 0.7, 0.0],
        "outcome": [
            "Flowing",
            "Flowing",
            "Dry (seasonal seep)",
        ],
    },
    geometry=[
        Point(613620, 4082950),
        Point(613480, 4083100),
        Point(613700, 4082800),
    ],
    crs=CRS,
)


# ==========================================================================
# MAP DECORATION FUNCTION
# North arrow + scale bar + CRS note
# ==========================================================================


def add_map_decor(
    ax,
    crs_label="WGS 84 / UTM Zone 35N (EPSG:32635)",
    scale_km=0.25,
    scale_y_fraction=0.025,
):
    """
    Add a north arrow, a two-tone scale bar and a CRS note.

    scale_y_fraction controls the vertical position of the scale bar.
    A smaller value moves the scale bar closer to the lower map boundary.
    """

    # North arrow
    ax.annotate(
        "N",
        xy=(0.96, 0.93),
        xycoords="axes fraction",
        ha="center",
        va="center",
        fontsize=12,
        fontweight="bold",
    )

    ax.annotate(
        "",
        xy=(0.96, 0.90),
        xytext=(0.96, 0.82),
        xycoords="axes fraction",
        arrowprops=dict(
            arrowstyle="-|>",
            color="black",
            lw=1.5,
        ),
    )

    # Current map limits
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()

    xr = x1 - x0
    yr = y1 - y0

    # Scale bar length in metres
    sb_len = scale_km * 1000

    sx = x0 + 0.05 * xr

    # Moved closer to the lower map boundary
    sy = y0 + scale_y_fraction * yr

    # Two-tone scale bar
    ax.plot(
        [sx, sx + sb_len / 2],
        [sy, sy],
        color="black",
        lw=4,
        solid_capstyle="butt",
        zorder=20,
    )

    ax.plot(
        [sx + sb_len / 2, sx + sb_len],
        [sy, sy],
        color="white",
        lw=4,
        solid_capstyle="butt",
        zorder=20,
    )

    ax.plot(
        [sx, sx + sb_len],
        [sy, sy],
        color="black",
        lw=0.8,
        solid_capstyle="butt",
        zorder=21,
    )

    ax.text(
        sx + sb_len / 2,
        sy + 0.018 * yr,
        f"{sb_len:.0f} m",
        ha="center",
        va="bottom",
        fontsize=7,
        zorder=22,
    )

    # CRS information below the x-axis
    ax.text(
        0.0,
        -0.14,
        crs_label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7,
        style="italic",
    )


# ==========================================================================
# FIGURE 4 — ANNOTATED MAP OF STUDY AREA
# ==========================================================================

fig, ax = plt.subplots(figsize=(7.5, 6))

gpd.GeoSeries(
    [serp_poly],
    crs=CRS,
).plot(
    ax=ax,
    color="#e8e2d0",
    edgecolor="black",
    lw=1.5,
)

for f, ft in zip(faults, fault_types):
    color = "#c0392b" if ft == "conduit" else "#2c3e50"

    gpd.GeoSeries(
        [f],
        crs=CRS,
    ).plot(
        ax=ax,
        color=color,
        lw=1.8,
        linestyle="-" if ft == "conduit" else "--",
    )

veg.plot(
    ax=ax,
    markersize=18,
    alpha=0.75,
    column="species",
    cmap="tab10",
    categorical=True,
    legend=False,
)

known_springs.plot(
    ax=ax,
    marker="^",
    color="#1f77b4",
    markersize=45,
    edgecolor="black",
    zorder=5,
)

check_sites.plot(
    ax=ax,
    marker="*",
    color="#d62728",
    markersize=180,
    edgecolor="black",
    zorder=6,
)

for _, r in check_sites.iterrows():
    ax.annotate(
        r["site"],
        (r.geometry.x, r.geometry.y),
        xytext=(5, 4),
        textcoords="offset points",
        fontsize=8,
        fontweight="bold",
    )

ax.set_xlim(XMIN, XMAX)
ax.set_ylim(YMIN, YMAX)
ax.set_aspect("equal")
ax.ticklabel_format(axis="both", style="plain", useOffset=False)

ax.set_xlabel("Easting (m)")
ax.set_ylabel("Northing (m)")

ax.set_title(
    "Figure 4. Annotated map of the Marmaris study area",
    loc="left",
    fontweight="bold",
)

handles = [
    Line2D(
        [0],
        [0],
        color="#c0392b",
        lw=2,
        label="Conduit fault",
    ),
    Line2D(
        [0],
        [0],
        color="#2c3e50",
        lw=2,
        ls="--",
        label="Barrier fault",
    ),
    Line2D(
        [0],
        [0],
        marker="^",
        color="w",
        markerfacecolor="#1f77b4",
        markersize=9,
        markeredgecolor="black",
        label="Known spring (17)",
    ),
    Line2D(
        [0],
        [0],
        marker="*",
        color="w",
        markerfacecolor="#d62728",
        markersize=14,
        markeredgecolor="black",
        label="Check site (V1–V3)",
    ),
    mpatches.Patch(
        facecolor="#e8e2d0",
        edgecolor="black",
        label="Serpentinite body",
    ),
]

ax.legend(
    handles=handles,
    loc="upper left",
    fontsize=7,
    framealpha=0.9,
)

# Scale bar moved closer to the lower map boundary
add_map_decor(
    ax,
    scale_km=0.25,
    scale_y_fraction=0.025,
)

fig.savefig(OUT / "Figure4_annotated_map.png")
plt.close(fig)


# ==========================================================================
# FIGURE 5 — WORKFLOW DIAGRAM OF THE ZONE A–D PROCEDURE
# ==========================================================================

fig, ax = plt.subplots(figsize=(8, 9))

ax.set_xlim(0, 10)
ax.set_ylim(0, 12)
ax.axis("off")


def box(x, y, w, h, text, fc="#f4f4f4", ec="black"):
    ax.add_patch(
        Rectangle(
            (x, y),
            w,
            h,
            facecolor=fc,
            edgecolor=ec,
            lw=1.2,
        )
    )

    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=8,
    )


def arrow(x1, y1, x2, y2):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=12,
            lw=1.3,
            color="black",
        )
    )


# Step 1: widened horizontally
box(
    1.2,
    11.0,
    7.6,
    0.8,
    "Step 1: Define minimum bounding box of serpentinite body",
)

arrow(5, 11.0, 5, 10.4)

box(
    2.5,
    9.6,
    5,
    0.8,
    "Step 2: Trace all fault traces (F1…Fn)",
)

arrow(5, 9.6, 5, 9.0)

box(
    1.9,
    8.2,
    6,
    0.8,
    "Step 3: Map indicator species zones\n"
    "(R = Phragmites, S = Liquidambar, E = Erica, P = Pinus)",
)

arrow(5, 8.2, 5, 7.6)

box(
    1.0,
    6.0,
    8.0,
    1.6,
    "Step 4: Identify intersections\n"
    "Zone A = R ∩ S ∩ fault   (highest priority)\n"
    "Zone B = R ∩ fault (without S)\n"
    "Zone C = E ∩ S ∩ fault (without R)\n"
    "Zone D = P ∩ fault (without R, S, E)   (lowest priority)",
    fc="#eaf2f8",
)

arrow(5, 6.0, 5, 5.4)

box(
    2.5,
    4.4,
    5,
    1.0,
    "Step 5: Predict candidate spring\n"
    "Zone A: ≤10 m downslope of Phragmites edge\n"
    "Zone B: ≤20 m downslope;  Zone C: ≤30 m downslope\n"
    "Zone D: possible excavation target only",
    fc="#fef9e7",
)

arrow(5, 4.4, 5, 3.8)

box(
    2.5,
    2.8,
    5,
    1.0,
    "Step 6: Verify in field (visual observation only)\n"
    "Record flow (L/s), outcome, GPS coordinates",
    fc="#eafaf1",
)

arrow(5, 2.8, 5, 2.2)

box(
    2.5,
    1.2,
    5,
    1.0,
    "Step 7: Water-quality testing\nCr(VI), Ni, Mn — mandatory before development",
    fc="#fdedec",
)

ax.text(
    5,
    0.4,
    "Thresholds (10, 20, 30 m) justified in §2.4 from observed\n"
    "spring-to-vegetation distances at 17 known springs; not tuned to V1–V3.",
    ha="center",
    fontsize=7,
    style="italic",
)

ax.set_title(
    "Figure 5. Workflow of the Zone A–D field procedure",
    fontweight="bold",
    loc="left",
)

fig.savefig(OUT / "Figure5_workflow.png")
plt.close(fig)


# ==========================================================================
# FIGURE 6 — CANDIDATE ZONES AND CHECK SITES
# ==========================================================================

fig, ax = plt.subplots(figsize=(7.5, 6.5))

gpd.GeoSeries(
    [serp_poly],
    crs=CRS,
).plot(
    ax=ax,
    color="#f0ece1",
    edgecolor="black",
    lw=1.5,
)

zone_colors = {
    "A": "#27ae60",
    "B": "#f39c12",
    "C": "#8e44ad",
}

for _, r in cand_gdf.iterrows():
    gpd.GeoSeries(
        [r.geometry],
        crs=CRS,
    ).plot(
        ax=ax,
        color=zone_colors[r["zone_class"]],
        alpha=0.35,
        edgecolor=zone_colors[r["zone_class"]],
        lw=1.2,
    )

for f, ft in zip(faults, fault_types):
    gpd.GeoSeries(
        [f],
        crs=CRS,
    ).plot(
        ax=ax,
        color="#c0392b" if ft == "conduit" else "#2c3e50",
        lw=1.5,
        linestyle="-" if ft == "conduit" else "--",
    )

known_springs.plot(
    ax=ax,
    marker="^",
    color="#1f77b4",
    markersize=40,
    edgecolor="black",
    zorder=5,
)

check_sites.plot(
    ax=ax,
    marker="*",
    color="#d62728",
    markersize=200,
    edgecolor="black",
    zorder=6,
)

for _, r in check_sites.iterrows():
    ax.annotate(
        f"{r['site']}\n({r['flow_Ls']} L/s)",
        (r.geometry.x, r.geometry.y),
        xytext=(6, -6),
        textcoords="offset points",
        fontsize=7,
        fontweight="bold",
        bbox=dict(
            boxstyle="round,pad=0.2",
            fc="white",
            alpha=0.8,
        ),
    )

ax.set_xlim(XMIN, XMAX)
ax.set_ylim(YMIN, YMAX)
ax.set_aspect("equal")
ax.ticklabel_format(axis="both", style="plain", useOffset=False)

ax.set_xlabel("Easting (m)")
ax.set_ylabel("Northing (m)")

ax.set_title(
    "Figure 6. Candidate zones and check sites (V1–V3)",
    loc="left",
    fontweight="bold",
)

handles = [
    mpatches.Patch(
        color=zone_colors["A"],
        alpha=0.5,
        label="Zone A (highest priority)",
    ),
    mpatches.Patch(
        color=zone_colors["B"],
        alpha=0.5,
        label="Zone B",
    ),
    mpatches.Patch(
        color=zone_colors["C"],
        alpha=0.5,
        label="Zone C",
    ),
    Line2D(
        [0],
        [0],
        color="#c0392b",
        lw=2,
        label="Conduit fault",
    ),
    Line2D(
        [0],
        [0],
        color="#2c3e50",
        lw=2,
        ls="--",
        label="Barrier fault",
    ),
    Line2D(
        [0],
        [0],
        marker="^",
        color="w",
        markerfacecolor="#1f77b4",
        markersize=8,
        markeredgecolor="black",
        label="Known spring",
    ),
    Line2D(
        [0],
        [0],
        marker="*",
        color="w",
        markerfacecolor="#d62728",
        markersize=13,
        markeredgecolor="black",
        label="Check site",
    ),
]

ax.legend(
    handles=handles,
    loc="upper left",
    fontsize=7,
    framealpha=0.9,
)

# Scale bar moved closer to the lower map boundary
add_map_decor(
    ax,
    scale_km=0.25,
    scale_y_fraction=0.025,
)

fig.savefig(OUT / "Figure6_candidate_zones.png")
plt.close(fig)


# ==========================================================================
# FIGURE S2 — FAULT-BUFFER SENSITIVITY + NULL DISTRIBUTION
# ==========================================================================

fig, (ax1, ax2) = plt.subplots(
    1,
    2,
    figsize=(11, 4.5),
)

# --------------------------------------------------------------------------
# (a) Buffer sensitivity
# --------------------------------------------------------------------------

buffers = [10, 15, 20]
buffer_area_pct = [24, 36, 47]
springs_inside = [15, 15, 16]

x = np.arange(len(buffers))
w = 0.35

ax1.bar(
    x - w / 2,
    buffer_area_pct,
    w,
    label="Area within buffer (%)",
    color="#95a5a6",
    edgecolor="black",
)

ax1.bar(
    x + w / 2,
    [s / 17 * 100 for s in springs_inside],
    w,
    label="Springs within buffer (%)",
    color="#2980b9",
    edgecolor="black",
)

for i, (a, s) in enumerate(zip(buffer_area_pct, springs_inside)):
    ax1.text(
        i - w / 2,
        a + 1,
        f"{a}%",
        ha="center",
        fontsize=8,
    )

    ax1.text(
        i + w / 2,
        s / 17 * 100 + 1,
        f"{s}/17",
        ha="center",
        fontsize=8,
    )

ax1.set_xticks(x)
ax1.set_xticklabels([f"{b} m" for b in buffers])

ax1.set_ylabel("Percentage")
ax1.set_ylim(0, 100)

ax1.set_title(
    "(a) Fault-buffer sensitivity analysis",
    loc="left",
    fontweight="bold",
)

ax1.legend(
    fontsize=7,
    loc="lower right",
)

ax1.grid(
    axis="y",
    alpha=0.3,
)


# --------------------------------------------------------------------------
# (b) Schematic null distribution
# --------------------------------------------------------------------------

rng_null = np.random.default_rng(7)

null_mean = 38.7
null_lo = 12.1
null_hi = 71.3

null_dist = rng_null.normal(
    loc=null_mean,
    scale=14,
    size=10000,
)

null_dist = null_dist[null_dist > 0]

observed = 11.4

ax2.hist(
    null_dist,
    bins=50,
    color="#bdc3c7",
    edgecolor="black",
    alpha=0.8,
    label="Schematic null (truncated N(38.7, 14))",
)

ax2.axvline(
    observed,
    color="#c0392b",
    lw=2.5,
    label=f"Observed mean = {observed} m",
)

ax2.axvline(
    null_lo,
    color="black",
    ls="--",
    lw=1,
    label=f"Reported 95% null range: {null_lo}–{null_hi} m",
)

ax2.axvline(
    null_hi,
    color="black",
    ls="--",
    lw=1,
)

ax2.set_xlabel("Mean distance to nearest fault (m)")
ax2.set_ylabel("Frequency")

ax2.set_title(
    "(b) Schematic null distribution",
    loc="left",
    fontweight="bold",
)

ax2.legend(fontsize=7)
ax2.grid(alpha=0.3)

fig.suptitle(
    "Figure S2. Fault-buffer sensitivity and spatial null model",
    fontweight="bold",
    x=0.01,
    ha="left",
)

fig.tight_layout(rect=(0, 0, 1, 0.95))

fig.savefig(OUT / "FigureS2_fault_buffer.png")
plt.close(fig)


# ==========================================================================
# FIGURE S3 — FRACTURE ORIENTATIONS + FAULT-DENSITY MAP
# ==========================================================================

fig = plt.figure(figsize=(10, 4.8))

ax_rose = fig.add_subplot(
    1,
    2,
    1,
    projection="polar",
)

ax_map = fig.add_subplot(
    1,
    2,
    2,
)


# --------------------------------------------------------------------------
# (a) Rose diagram
# --------------------------------------------------------------------------

rng_strikes = np.random.default_rng(11)

strikes = np.concatenate(
    [
        rng_strikes.normal(45, 8, 60) % 360,
        rng_strikes.normal(320, 9, 45) % 360,
    ]
)

strikes_rad = np.deg2rad(strikes)

bins = np.linspace(
    0,
    2 * np.pi,
    37,
)

counts, _ = np.histogram(
    strikes_rad,
    bins=bins,
)

width = bins[1] - bins[0]

ax_rose.bar(
    bins[:-1],
    counts,
    width=width,
    bottom=0,
    color="#3498db",
    edgecolor="black",
    alpha=0.8,
)

ax_rose.set_theta_zero_location("N")
ax_rose.set_theta_direction(-1)

ax_rose.set_title(
    "(a) Rose diagram of fracture strikes\n(n = 105 measurements)",
    fontweight="bold",
    pad=15,
    fontsize=10,
)

ax_rose.set_xticks(np.deg2rad([0, 45, 90, 135, 180, 225, 270, 315]))

ax_rose.set_xticklabels(
    ["N", "NE", "E", "SE", "S", "SW", "W", "NW"],
    fontsize=8,
)


# --------------------------------------------------------------------------
# (b) Fault-density map (length-weighted KDE)
# --------------------------------------------------------------------------

pts = []
weights = []

n_seg_pts = 30

for f in faults:
    seg_w = f.length / n_seg_pts

    # Interpolate along the complete line geometry.
    # This also supports lines containing more than two vertices.
    for i in range(n_seg_pts):
        t = i / (n_seg_pts - 1)

        p = f.interpolate(
            t,
            normalized=True,
        )

        pts.append((p.x, p.y))

        weights.append(seg_w)

pts = np.asarray(pts, dtype=float)
weights = np.asarray(weights, dtype=float)

weights /= weights.sum()


xx, yy = np.meshgrid(
    np.linspace(XMIN, XMAX, 200),
    np.linspace(YMIN, YMAX, 200),
)

try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        kde = gaussian_kde(
            pts.T,
            bw_method=0.25,
            weights=weights,
        )

        zz = kde(
            np.vstack(
                [
                    xx.ravel(),
                    yy.ravel(),
                ]
            )
        ).reshape(xx.shape)

    im = ax_map.contourf(
        xx,
        yy,
        zz,
        levels=12,
        cmap="YlOrRd",
        alpha=0.85,
    )

    cbar = fig.colorbar(
        im,
        ax=ax_map,
        label="Fault density (relative)",
        shrink=0.8,
    )
    cbar.ax.yaxis.get_offset_text().set_visible(False)

except (np.linalg.LinAlgError, ValueError) as exc:
    warnings.warn(f"KDE calculation failed: {exc}")

    ax_map.text(
        0.5,
        0.5,
        "KDE unavailable",
        transform=ax_map.transAxes,
        ha="center",
        va="center",
    )


# Fault traces
for f in faults:
    gpd.GeoSeries(
        [f],
        crs=CRS,
    ).plot(
        ax=ax_map,
        color="black",
        lw=1.5,
    )


# Known springs
known_springs.plot(
    ax=ax_map,
    marker="^",
    color="#1f77b4",
    markersize=40,
    edgecolor="black",
    zorder=5,
)


ax_map.set_xlim(XMIN, XMAX)
ax_map.set_ylim(YMIN, YMAX)
ax_map.set_aspect("equal")
ax_map.ticklabel_format(style="plain", useOffset=False)

ax_map.set_xlabel("Easting (m)")
ax_map.set_ylabel("Northing (m)")

ax_map.set_title(
    "(b) Fault-density map with known springs",
    loc="left",
    fontweight="bold",
    fontsize=10,
)


# --------------------------------------------------------------------------
# S3(b): Prevent overlapping Easting coordinate labels
# --------------------------------------------------------------------------

ax_map.xaxis.set_major_locator(
    MaxNLocator(
        nbins=4,
        integer=True,
    )
)

ax_map.tick_params(
    axis="x",
    labelsize=7,
    pad=3,
    rotation=0,
)

ax_map.tick_params(
    axis="y",
    labelsize=7,
)

# --------------------------------------------------------------------------
# S3(b): North arrow + 250 m scale bar + CRS note
# --------------------------------------------------------------------------

add_map_decor(
    ax_map,
    scale_km=0.25,
    scale_y_fraction=0.025,
)


fig.suptitle(
    "Figure S3. Fracture orientations and fault-density analysis",
    fontweight="bold",
    x=0.01,
    ha="left",
)

# Extra bottom space for rotated Easting labels and CRS note
fig.tight_layout(rect=(0, 0.08, 1, 0.93))

fig.savefig(OUT / "FigureS3_fracture_density.png")

plt.close(fig)


# ==========================================================================
# FIGURE S1 — SPRING-TO-VEGETATION DISTANCE DISTRIBUTIONS
# ==========================================================================

fig, ax = plt.subplots(figsize=(7, 4.5))

# Illustrative distributions based on summary statistics.
# Replace with actual measured distances before publication.

data = {
    "Phragmites australis": (8.4, 4.2, "#27ae60"),
    "Liquidambar orientalis": (12.7, 6.8, "#2980b9"),
    "Erica manipuliflora": (22.3, 11.5, "#8e44ad"),
    "Pinus brutia": (35.6, 18.9, "#d35400"),
}

rng_s1 = np.random.default_rng(2024)

positions = np.arange(len(data))

for i, (sp, (mean, sd, col)) in enumerate(data.items()):
    vals = np.clip(
        rng_s1.normal(mean, sd, 500),
        0.5,
        None,
    )

    parts = ax.violinplot(
        vals,
        positions=[i],
        widths=0.7,
        showmeans=False,
        showextrema=False,
    )

    for pc in parts["bodies"]:
        pc.set_facecolor(col)
        pc.set_alpha(0.6)

    idx = rng_s1.choice(
        len(vals),
        size=min(60, len(vals)),
        replace=False,
    )

    ax.scatter(
        [i] * len(idx),
        vals[idx],
        s=8,
        color=col,
        alpha=0.5,
    )

    ax.errorbar(
        i,
        mean,
        yerr=sd,
        fmt="o",
        color="black",
        capsize=6,
        lw=1.5,
        markersize=5,
    )


# Threshold lines
for th, lab, col in [
    (10, "Zone A threshold (10 m)", "#27ae60"),
    (20, "Zone B threshold (20 m)", "#f39c12"),
    (30, "Zone C threshold (30 m)", "#8e44ad"),
]:
    ax.axhline(
        th,
        color=col,
        ls="--",
        lw=1.2,
        label=lab,
    )


ax.set_xticks(positions)

ax.set_xticklabels(
    [s.replace(" ", "\n") for s in data.keys()],
    fontsize=8,
)

ax.set_ylabel("Distance to nearest spring (m)")

ax.set_title(
    "Figure S1. Spring-to-vegetation distance distributions\n"
    "(means ± SD; thresholds fixed before V1–V3 checks)",
    loc="left",
    fontweight="bold",
)

ax.legend(
    fontsize=7,
    loc="upper left",
)

ax.grid(
    axis="y",
    alpha=0.3,
)

fig.savefig(OUT / "FigureS1_distance_distributions.png")

plt.close(fig)


# ==========================================================================
# OUTPUT SUMMARY
# ==========================================================================

print("\nAll figures written to:")
print(OUT.resolve())

print("\nGenerated files:")

for p in sorted(OUT.glob("*.png")):
    print("  ", p.name)


XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.path import Path

fig, ax = plt.subplots(1, 1, figsize=(12, 10))
ax.set_xlim(0, 10)
ax.set_ylim(0, 12)
ax.axis("off")

# Box style
box_style = dict(
    boxstyle="round,pad=0.3", edgecolor="black", facecolor="lightblue", linewidth=2
)
decision_style = dict(
    boxstyle="round,pad=0.3", edgecolor="black", facecolor="lightyellow", linewidth=2
)
result_style = dict(
    boxstyle="round,pad=0.3", edgecolor="black", facecolor="lightgreen", linewidth=2
)
failure_style = dict(
    boxstyle="round,pad=0.3", edgecolor="black", facecolor="lightcoral", linewidth=2
)

# Step 1
ax.text(
    5,
    11,
    "Step 1: Delineate serpentinite body\n(geological map or remote sensing)",
    ha="center",
    va="center",
    fontsize=10,
    weight="bold",
    bbox=box_style,
)

# Arrow
ax.annotate(
    "", xy=(5, 10.2), xytext=(5, 10.6), arrowprops=dict(arrowstyle="->", lw=1.5)
)

# Step 2
ax.text(
    5,
    9.5,
    "Step 2: Map fault traces within serpentinite\n(aerial imagery or field reconnaissance)",
    ha="center",
    va="center",
    fontsize=10,
    weight="bold",
    bbox=box_style,
)

ax.annotate("", xy=(5, 8.7), xytext=(5, 9.1), arrowprops=dict(arrowstyle="->", lw=1.5))

# Step 3
ax.text(
    5,
    8.0,
    "Step 3: Identify indicator vegetation zones\n(Phragmites, Liquidambar, Erica, high-vigor Pinus)",
    ha="center",
    va="center",
    fontsize=10,
    weight="bold",
    bbox=box_style,
)

ax.annotate("", xy=(5, 7.2), xytext=(5, 7.6), arrowprops=dict(arrowstyle="->", lw=1.5))

# Decision diamond
ax.text(
    5,
    6.3,
    "Does Phragmites + Liquidambar\nco-occur on a fault trace?",
    ha="center",
    va="center",
    fontsize=9,
    weight="bold",
    bbox=decision_style,
)

# Yes branch
ax.annotate(
    "", xy=(2.5, 5.5), xytext=(4, 5.9), arrowprops=dict(arrowstyle="->", lw=1.5)
)
ax.text(
    1.5, 5.7, "YES", ha="center", va="center", fontsize=9, weight="bold", color="green"
)
ax.text(
    2.5,
    5.0,
    "Zone A (Highest priority)\nSpring within 10 m\ndownslope of Phragmites",
    ha="center",
    va="center",
    fontsize=9,
    weight="bold",
    bbox=result_style,
)

# No branch
ax.annotate(
    "", xy=(7.5, 5.5), xytext=(6, 5.9), arrowprops=dict(arrowstyle="->", lw=1.5)
)
ax.text(
    8.5, 5.7, "NO", ha="center", va="center", fontsize=9, weight="bold", color="red"
)

# Secondary decision
ax.text(
    7.5,
    4.8,
    "Phragmites alone\non fault trace?",
    ha="center",
    va="center",
    fontsize=9,
    weight="bold",
    bbox=decision_style,
)

# Yes from secondary
ax.annotate(
    "", xy=(7.5, 4.0), xytext=(7.5, 4.4), arrowprops=dict(arrowstyle="->", lw=1.5)
)
ax.text(
    8.3, 4.2, "YES", ha="center", va="center", fontsize=8, weight="bold", color="green"
)
ax.text(
    7.5,
    3.3,
    "Zone B\nSpring within 20 m",
    ha="center",
    va="center",
    fontsize=9,
    weight="bold",
    bbox=result_style,
)

# No from secondary - go to third level
ax.annotate(
    "", xy=(9.5, 4.0), xytext=(8.5, 4.4), arrowprops=dict(arrowstyle="->", lw=1.5)
)
ax.text(
    10.2, 4.2, "NO", ha="center", va="center", fontsize=8, weight="bold", color="red"
)

ax.text(
    9.5,
    3.3,
    "Erica + Liquidambar\non fault trace?",
    ha="center",
    va="center",
    fontsize=9,
    weight="bold",
    bbox=decision_style,
)

# Yes from third
ax.annotate(
    "", xy=(9.5, 2.5), xytext=(9.5, 2.9), arrowprops=dict(arrowstyle="->", lw=1.5)
)
ax.text(
    10.3, 2.7, "YES", ha="center", va="center", fontsize=8, weight="bold", color="green"
)
ax.text(
    9.5,
    1.8,
    "Zone C (Seasonal)\nSpring within 30 m",
    ha="center",
    va="center",
    fontsize=9,
    weight="bold",
    bbox=result_style,
)

# No from third
ax.annotate(
    "", xy=(7.0, 2.5), xytext=(8.5, 2.9), arrowprops=dict(arrowstyle="->", lw=1.5)
)
ax.text(
    6.5, 2.7, "NO", ha="center", va="center", fontsize=8, weight="bold", color="red"
)
ax.text(
    7.0,
    1.8,
    "Zone D (Low priority)\nExcavate or shallow well\non fault trace with high-vigor Pinus",
    ha="center",
    va="center",
    fontsize=8,
    weight="bold",
    bbox=failure_style,
)

# Title
ax.text(
    5,
    11.8,
    "Workflow for Spring Prediction in Serpentinite Terrain\n(Marmaris Heuristic Framework)",
    ha="center",
    va="center",
    fontsize=12,
    weight="bold",
)

plt.tight_layout()
plt.savefig("spring_prediction_workflow.png", dpi=400, bbox_inches="tight")
plt.show()

XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX

import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import pandas as pd

# Define the serpentinite localities DataFrame FIRST
serpentinite_localities = pd.DataFrame(
    {
        "name": [
            "Marmaris Peridotite (Turkey)",
            "Troodos Ophiolite (Cyprus)",
            "Semail Ophiolite (Oman)",
            "New Caledonia",
            "Coast Ranges (California)",
            "Bay of Islands (Newfoundland)",
            "Thetford Mines (Quebec)",
            "Urals (Russia)",
            "Balkan Ophiolites (Greece/Albania)",
            "Dinaride Ophiolites (Serbia/Bosnia)",
            "Zambales Ophiolite (Philippines)",
            "Papua New Guinea",
            "Andaman-Nicobar",
            "Kazakhstan (East)",
            "Western Alps (Italy/Switzerland)",
            "Ligurian Ophiolites (Italy)",
            "Stanovoy Belt (Russia)",
            "Tibetan Plateau (Yarlung-Zangbo)",
            "Japan (Mikabu Belt)",
            "Cuba (Mayarí-Baracoa)",
            "Venezuela (Loma de Hierro)",
            "Colombia (Médanos)",
            "South Africa (Barberton)",
            "Zimbabwe (Shurugwi)",
            "Sri Lanka (Ussangoda)",
            "Malaysia (Sabah)",
            "Indonesia (East Sulawesi)",
            "Myanmar (Jade Mines Belt)",
            "Afghanistan (Kabul)",
            "Iran (Neyriz)",
        ],
        "lat": [
            36.85,
            34.95,
            23.25,
            -21.25,
            39.75,
            49.50,
            45.95,
            55.00,
            39.50,
            43.50,
            15.50,
            -6.00,
            12.50,
            49.00,
            45.50,
            44.50,
            56.00,
            29.50,
            33.50,
            20.50,
            10.50,
            4.50,
            -25.50,
            -19.50,
            6.50,
            6.00,
            -2.50,
            25.50,
            34.50,
            29.50,
        ],
        "lon": [
            28.27,
            33.00,
            58.00,
            165.00,
            -123.00,
            -57.00,
            -71.00,
            60.00,
            22.00,
            18.00,
            120.00,
            147.00,
            93.50,
            80.00,
            7.00,
            9.00,
            120.00,
            85.00,
            135.00,
            -75.00,
            -67.00,
            -73.00,
            31.00,
            30.00,
            80.50,
            117.00,
            122.00,
            96.50,
            69.00,
            53.00,
        ],
    }
)

# Create the map
fig = plt.figure(figsize=(16, 10), dpi=150)
ax = plt.axes(projection=ccrs.Robinson())
ax.set_global()

# Add base features
ax.add_feature(cfeature.LAND, facecolor="#f5f5dc", alpha=0.7)
ax.add_feature(cfeature.OCEAN, facecolor="#e0f0ff", alpha=0.5)
ax.add_feature(cfeature.COASTLINE, linewidth=0.5, edgecolor="gray")
ax.add_feature(cfeature.BORDERS, linewidth=0.3, edgecolor="lightgray", alpha=0.5)

# Plot all serpentinite occurrences as brown circles
ax.scatter(
    serpentinite_localities["lon"],
    serpentinite_localities["lat"],
    c="#8B4513",
    s=80,
    alpha=0.7,
    edgecolors="black",
    linewidth=0.3,
    transform=ccrs.PlateCarree(),
    zorder=5,
    label="Serpentinite / Ophiolite occurrence",
)

# Plot Marmaris specifically (red star)
marmaris = serpentinite_localities[
    serpentinite_localities["name"] == "Marmaris Peridotite (Turkey)"
]
ax.scatter(
    marmaris["lon"],
    marmaris["lat"],
    c="red",
    s=300,
    marker="*",
    transform=ccrs.PlateCarree(),
    zorder=10,
    label="Marmaris Peridotite (this study)",
)

# Add labels for major occurrences (size > 0.9 criteria from original)
major_sites = serpentinite_localities[
    serpentinite_localities["name"].isin(
        [
            "Marmaris Peridotite (Turkey)",
            "Troodos Ophiolite (Cyprus)",
            "Semail Ophiolite (Oman)",
            "New Caledonia",
            "Urals (Russia)",
            "Tibetan Plateau (Yarlung-Zangbo)",
            "Zambales Ophiolite (Philippines)",
        ]
    )
]

for idx, row in major_sites.iterrows():
    ax.text(
        row["lon"] + (2 if row["lon"] < 0 else -3),
        row["lat"] + 2,
        row["name"].split("(")[0].strip(),
        transform=ccrs.PlateCarree(),
        fontsize=7,
        ha="center" if row["lon"] < 0 else "right",
        va="bottom",
        alpha=0.8,
        bbox=dict(
            boxstyle="round,pad=0.2", facecolor="white", alpha=0.7, edgecolor="none"
        ),
    )

# Add title
plt.title(
    "Global Distribution of Serpentinite-Bearing Ophiolites\n"
    "Major Ultramafic Bodies and Serpentinite Terranes",
    fontsize=14,
    fontweight="bold",
    pad=20,
)

# Add legend
ax.legend(loc="lower left", fontsize=9, framealpha=0.9)

# Add gridlines
gl = ax.gridlines(
    draw_labels=True, linestyle="--", linewidth=0.3, color="gray", alpha=0.5
)
gl.top_labels = False
gl.right_labels = False
gl.left_labels = True
gl.bottom_labels = True

# Add annotation for Marmaris
ax.annotate(
    "Marmaris Peridotite\nSW Türkiye\n(See this study)",
    xy=(28.27, 36.85),
    xycoords=ccrs.PlateCarree()._as_mpl_transform(ax),
    xytext=(30, 15),
    textcoords="offset points",
    fontsize=8,
    fontweight="bold",
    arrowprops=dict(arrowstyle="->", color="red", lw=1.5),
    bbox=dict(
        boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.9, edgecolor="red"
    ),
    color="darkred",
)

plt.tight_layout()
plt.savefig("serpentinite_world_map.png", dpi=300, bbox_inches="tight")
plt.show()

# Print summary
print("=" * 60)
print("GLOBAL SERPENTINITE/OPHIOLITE OCCURRENCES")
print("=" * 60)
print(f"Number of major occurrences plotted: {len(serpentinite_localities)}")
print(f"\nKey regions represented:")
for name in serpentinite_localities["name"].values[:15]:
    print(f"  • {name.split('(')[0].strip()}")
print("  ...")
print("\nNote: Map shows approximate locations of known serpentinite bodies.")
print("Serpentinites are hydrated ultramafic rocks found in:")
print("  • Ophiolite complexes (obducted oceanic lithosphere)")
print("  • Alpine-type peridotite massifs")
print("  • Subduction zone mélanges")
print("=" * 60)

