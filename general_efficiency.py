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

#2025 play-by-play data (with local caching & SSL fallback)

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
                f"certifi download error: {second_err}\n"
                f"Tip: Download the parquet file in your browser to '{local_path}' and re-run."
            ) from second_err


def load_logo_url_map(teams_url: str) -> dict[str, str]:
    try:
        resp = requests.get(teams_url, verify=certifi.where(), timeout=30)
        resp.raise_for_status()
        teams_df = pd.read_csv(BytesIO(resp.content))
        logo_map = dict(zip(teams_df["team_abbr"], teams_df["team_logo_espn"]))
        # Common alias fallbacks if play-by-play codes differ slightly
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


pbp = load_pbp(DATA_PATH, PBP_URL)
print(f"Loaded {len(pbp):,} rows and {len(pbp.columns)} columns.")

#Filter features

plays = pbp[
    (pbp["play_type"].isin(["pass", "run"]))
    & (pbp["qb_kneel"] == 0)
    & (pbp["qb_spike"] == 0)
    & (pbp["epa"].notna())
    & (pbp["posteam"].notna())
].copy()

plays["success"] = np.where(plays["epa"] > 0, 1, 0)
plays["is_red_zone"] = np.where(plays["yardline_100"] <= 20, "Red Zone", "Open Field")

print(f"Total clean offensive plays: {len(plays):,}")

#Pass vs Rush EPA per play by team

team_eff = plays.groupby(["posteam", "play_type"], as_index=False).agg(
    plays=("epa", "count"),
    epa_per_play=("epa", "mean"),
    success_rate=("success", "mean"),
)

team_pivot = (
    team_eff.pivot(index="posteam", columns="play_type", values="epa_per_play")
    .dropna(subset=["pass", "run"])
    .reset_index()
    .rename(columns={"posteam": "team", "pass": "pass_epa", "run": "rush_epa"})
)

print("\nTop 10 Pass Offenses (EPA/Play):")
print(
    team_pivot.sort_values("pass_epa", ascending=False)
    .head(10)
    .to_string(index=False)
)

#Plot Pass vs Rush EPA with logos & shading

logo_url_map = load_logo_url_map(TEAMS_URL)

sns.set_theme(style="whitegrid")
fig, ax = plt.subplots(figsize=(13, 8.5))

x_min, x_max = team_pivot["pass_epa"].min(), team_pivot["pass_epa"].max()
y_min, y_max = team_pivot["rush_epa"].min(), team_pivot["rush_epa"].max()
x_pad = (x_max - x_min) * 0.08
y_pad = (y_max - y_min) * 0.10
ax.set_xlim(x_min - x_pad, x_max + x_pad)
ax.set_ylim(y_min - y_pad, y_max + y_pad)

xlim, ylim = ax.get_xlim(), ax.get_ylim()

# Red & green shading

ax.fill_between([0, xlim[1]], 0, ylim[1], color="#2ca02c", alpha=0.10, zorder=0)
ax.fill_between([xlim[0], 0], ylim[0], 0, color="#d62728", alpha=0.10, zorder=0)
ax.fill_between([xlim[0], 0], 0, ylim[1], color="#f2c94c", alpha=0.06, zorder=0)
ax.fill_between([0, xlim[1]], ylim[0], 0, color="#f2c94c", alpha=0.06, zorder=0)

ax.axvline(0, color="gray", linestyle="--", linewidth=1, zorder=1)
ax.axhline(0, color="gray", linestyle="--", linewidth=1, zorder=1)

missing_logos = []
for _, row in team_pivot.iterrows():
    team = row["team"]
    img = get_logo_image(team, logo_url_map)
    if img is not None:
        target_h = 36
        ratio = target_h / img.height
        img_resized = img.resize(
            (max(1, int(img.width * ratio)), target_h),
            Image.Resampling.LANCZOS,
        )
        imagebox = OffsetImage(img_resized, zoom=0.60)
        ab = AnnotationBbox(
            imagebox,
            (row["pass_epa"], row["rush_epa"]),
            frameon=False,
            zorder=3,
        )
        ax.add_artist(ab)
    else:
        missing_logos.append(team)
        ax.scatter(row["pass_epa"], row["rush_epa"], s=80, color="#1f77b4", zorder=3)
        ax.text(
            row["pass_epa"] + 0.004,
            row["rush_epa"] + 0.004,
            team,
            fontsize=8,
        )

if missing_logos:
    print(f"Fell back to text labels for: {', '.join(sorted(missing_logos))}")

quad_kw = dict(fontsize=9.5, color="#777777", style="italic", alpha=0.85)
ax.text(xlim[1] - 0.006, ylim[1] - 0.006, "Balanced Elite", ha="right", va="top", **quad_kw)
ax.text(xlim[0] + 0.006, ylim[1] - 0.006, "Run-Heavy", ha="left", va="top", **quad_kw)
ax.text(xlim[1] - 0.006, ylim[0] + 0.006, "Pass-Heavy", ha="right", va="bottom", **quad_kw)
ax.text(xlim[0] + 0.006, ylim[0] + 0.006, "Inefficient", ha="left", va="bottom", **quad_kw)

ax.set_title(
    "NFL Offensive Efficiency: Pass EPA/Play vs. Rush EPA/Play (2025)",
    fontsize=14,
    weight="bold",
)
ax.set_xlabel("Pass EPA per Play")
ax.set_ylabel("Rush EPA per Play")

plt.tight_layout(rect=[0, 0.035, 1, 1])
fig.text(
    ax.get_position().x0,
    0.012,
    "Clean offensive plays (excl. kneels/spikes) | Source: nflverse (2025)",
    fontsize=8.5,
    color="#555555",
)

out_path = VISUALS_DIR / "pass_vs_rush_epa.png"
plt.savefig(
    out_path,
    dpi=300,
    bbox_inches="tight",
    pad_inches=0.18,
    facecolor="white",
)
print(f"\nChart saved to {out_path}")