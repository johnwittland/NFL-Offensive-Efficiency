from io import BytesIO
from pathlib import Path

import certifi
import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
import numpy as np
import pandas as pd
from PIL import Image
import requests
import seaborn as sns

#share cached data & logos

DATA_PATH = Path("data/play_by_play_2025.parquet")
LOGOS_DIR = Path("assets/logos")
VISUALS_DIR = Path("visuals")

LOGOS_DIR.mkdir(parents=True, exist_ok=True)
VISUALS_DIR.mkdir(parents=True, exist_ok=True)

PBP_URL = (
    "https://github.com/nflverse/nflverse-data/releases/download/pbp/"
    "play_by_play_2025.parquet"
)
TEAMS_URL = (
    "https://github.com/nflverse/nflverse-data/releases/download/teams/"
    "teams_colors_logos.csv"
)

RED_ZONE_YARDLINE = 20
MIN_RZ_PLAYS = 25


def fmt_epa(val: float | int | None, signed: bool = True) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    cleaned = 0.0 if abs(float(val)) < 0.005 else float(val)
    return f"{cleaned:+.2f}" if signed else f"{cleaned:.2f}"


def load_pbp(local_path: Path, url: str) -> pd.DataFrame:
    if local_path.exists():
        return pd.read_parquet(local_path)

    local_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        df = pd.read_parquet(url)
        df.to_parquet(local_path, index=False)
        return df
    except Exception as first_err:
        try:
            resp = requests.get(url, verify=certifi.where(), timeout=60)
            resp.raise_for_status()
            local_path.write_bytes(resp.content)
            return pd.read_parquet(local_path)
        except Exception as second_err:
            raise RuntimeError(
                f"Failed to fetch 2025 play-by-play data.\n"
                f"Direct read error: {first_err}\n"
                f"certifi download error: {second_err}"
            ) from second_err


def load_logo_url_map(teams_url: str) -> dict[str, str]:
    try:
        resp = requests.get(teams_url, verify=certifi.where(), timeout=30)
        resp.raise_for_status()
        teams_df = pd.read_csv(BytesIO(resp.content))
        logo_map = dict(zip(teams_df["team_abbr"], teams_df["team_logo_espn"]))
        logo_map.setdefault("LAR", logo_map.get("LA", ""))
        logo_map.setdefault("LA", logo_map.get("LAR", ""))
        logo_map.setdefault("OAK", logo_map.get("LV", ""))
        logo_map.setdefault("LV", logo_map.get("OAK", ""))
        return logo_map
    except Exception:
        return {}


def get_logo_image(team: str, logo_url_map: dict[str, str]) -> Image.Image | None:
    local_file = LOGOS_DIR / f"{team}.png"
    if local_file.exists():
        return Image.open(local_file).convert("RGBA")

    url = logo_url_map.get(team)
    if not url:
        return None

    try:
        resp = requests.get(url, verify=certifi.where(), timeout=20)
        resp.raise_for_status()
        img = Image.open(BytesIO(resp.content)).convert("RGBA")
        img.save(local_file)
        return img
    except Exception:
        return None

#Filter Red Zone offensive plays

pbp = load_pbp(DATA_PATH, PBP_URL)

rz = pbp[
    (pbp["play_type"].isin(["pass", "run"]))
    & (pbp["qb_kneel"] == 0)
    & (pbp["qb_spike"] == 0)
    & (pbp["yardline_100"] <= RED_ZONE_YARDLINE)
    & (pbp["epa"].notna())
    & (pbp["posteam"].notna())
].copy()

rz["success"] = np.where(rz["epa"] > 0, 1, 0)
rz["scoring_play"] = np.where(
    (rz["touchdown"] == 1) & (rz["td_team"] == rz["posteam"]), 1, 0
)

#Red Zone efficiency by team & split, Pass vs Rush

team_rz = (
    rz.groupby("posteam", as_index=False)
    .agg(
        rz_plays=("epa", "count"),
        rz_epa_per_play=("epa", "mean"),
        rz_success_rate=("success", "mean"),
        rz_td_rate=("scoring_play", "mean"),
    )
    .rename(columns={"posteam": "team"})
)

split_rz = (
    rz.groupby(["posteam", "play_type"], as_index=False)
    .agg(epa_per_play=("epa", "mean"))
    .pivot(index="posteam", columns="play_type", values="epa_per_play")
    .reset_index()
    .rename(
        columns={
            "posteam": "team",
            "pass": "rz_pass_epa",
            "run": "rz_rush_epa",
        }
    )
)

summary = (
    team_rz.merge(split_rz, on="team", how="left")
    .query("rz_plays >= @MIN_RZ_PLAYS")
    .sort_values("rz_epa_per_play", ascending=True)
    .reset_index(drop=True)
)

print(f"Red Zone plays analyzed: {len(rz):,} (min {MIN_RZ_PLAYS} per team)")
print("\nTop 10 Red Zone Offenses (EPA/Play):")
print(
    summary.sort_values("rz_epa_per_play", ascending=False)
    .head(10)[
        [
            "team",
            "rz_plays",
            "rz_epa_per_play",
            "rz_pass_epa",
            "rz_rush_epa",
            "rz_success_rate",
            "rz_td_rate",
        ]
    ]
    .to_string(index=False, float_format=lambda x: f"{x:.3f}")
)

#Plotting Red Zone EPA/Play

logo_url_map = load_logo_url_map(TEAMS_URL)

sns.set_theme(style="whitegrid")
fig, ax = plt.subplots(figsize=(14.5, 12))

y_positions = np.arange(len(summary))
n_teams = len(summary)

data_min = min(summary["rz_epa_per_play"].min(), -0.30)
data_max = max(summary["rz_epa_per_play"].max(), 0.26)

x_left = data_min - 0.05
x_right = data_max + 0.04

# Right data columns
col_pass = x_right + 0.10
col_rush = x_right + 0.19
col_epa = x_right + 0.28
col_td = x_right + 0.37

# Background
ax.axvspan(0, x_right, color="#2e7d32", alpha=0.06, zorder=0)
ax.axvspan(x_left, 0, color="#c62828", alpha=0.06, zorder=0)
ax.axvline(0, color="#666666", linestyle="--", linewidth=1.1, zorder=1)
ax.axvline(x_right, color="#dddddd", linestyle="-", linewidth=1.0, zorder=1)

ax.set_yticks(y_positions)
ax.set_yticklabels(summary["team"], fontsize=9.5, weight="bold")
ax.set_xlim(x_left, col_td + 0.05)
ax.set_ylim(-1.1, n_teams + 0.85)
ax.set_xticks([-0.3, -0.2, -0.1, 0.0, 0.1, 0.2])
ax.grid(axis="y", visible=False)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

fig.canvas.draw()

for y, (_, row) in enumerate(summary.iterrows()):
    epa = row["rz_epa_per_play"]
    stem_color = "#2e7d32" if epa >= 0 else "#c62828"

    if y % 2 == 1:
        ax.axhspan(y - 0.48, y + 0.48, color="#f5f5f5", alpha=0.65, zorder=0)

    img = get_logo_image(row["team"], logo_url_map)
    logo_half_px = 12.5 if img is not None else 5.0

    p0_disp = ax.transData.transform((0.0, y))
    p1_disp = ax.transData.transform((epa, y))
    if abs(p1_disp[0] - p0_disp[0]) > logo_half_px:
        direction = 1.0 if epa >= 0 else -1.0
        end_x = ax.transData.inverted().transform(
            (p1_disp[0] - direction * logo_half_px, y)
        )[0]
        ax.plot(
            [0.0, end_x],
            [y, y],
            color=stem_color,
            linewidth=2.5,
            alpha=0.88,
            solid_capstyle="butt",
            zorder=2,
        )

    #Logo
    if img is not None:
        target_h = 24
        ratio = target_h / img.height
        img_resized = img.resize(
            (max(1, int(img.width * ratio)), target_h),
            Image.Resampling.LANCZOS,
        )
        ab = AnnotationBbox(
            OffsetImage(img_resized, zoom=0.68),
            (epa, y),
            frameon=True,
            pad=0.10,
            bboxprops=dict(
                boxstyle="circle,pad=0.07",
                facecolor="white",
                edgecolor="#d8d8d8",
                linewidth=0.6,
            ),
            zorder=5,
        )
        ax.add_artist(ab)
    else:
        ax.scatter(epa, y, s=80, color="#111111", zorder=5)

    #split & summary columns
    
    pass_txt = fmt_epa(row["rz_pass_epa"])
    rush_txt = fmt_epa(row["rz_rush_epa"])
    epa_txt = fmt_epa(epa)

    ax.text(
        col_pass, y, pass_txt,
        va="center", ha="right", fontsize=8.8, family="monospace", color="#1565c0",
    )
    ax.text(
        col_rush, y, rush_txt,
        va="center", ha="right", fontsize=8.8, family="monospace", color="#ef6c00",
    )
    ax.text(
        col_epa, y, epa_txt,
        va="center", ha="right", fontsize=8.8, family="monospace", weight="bold", color="#222222",
    )
    ax.text(
        col_td, y, f"{row['rz_td_rate'] * 100:.0f}%",
        va="center", ha="right", fontsize=8.8, family="monospace", color="#444444",
    )

#Column headers

header_y = n_teams - 0.15
for x_pos, label, color in [
    (col_pass, "Pass", "#1565c0"),
    (col_rush, "Rush", "#ef6c00"),
    (col_epa, "RZ EPA", "#222222"),
    (col_td, "TD%", "#444444"),
]:
    ax.text(x_pos, header_y, label, va="bottom", ha="right", fontsize=9.5, weight="bold", color=color)

ax.set_title(
    "NFL Red Zone Offensive Effectiveness (Inside 20, 2025)",
    fontsize=14.5,
    weight="bold",
    pad=12,
)
ax.set_xlabel("Overall Red Zone EPA per Play", labelpad=8)
ax.set_ylabel("Team (Highest to Lowest Red Zone EPA/Play)")

plt.tight_layout(rect=[0, 0.045, 1, 1])
fig.text(
    ax.get_position().x0,
    0.012,
    f"Clean RZ pass/run plays (excl. kneels/spikes, min {MIN_RZ_PLAYS} plays) | Columns show split EPA/play & TD rate | Source: nflverse (2025)",
    fontsize=8.5,
    color="#555555",
)

out_path = VISUALS_DIR / "redzone_effectiveness.png"
plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.2, facecolor="white")
print(f"\nChart saved to {out_path}")