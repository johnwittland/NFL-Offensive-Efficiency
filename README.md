<p align="left">
  <img src="https://raw.githubusercontent.com/nflverse/nflverse-pbp/master/NFL.png" alt="NFL Logo" width="48" align="absmiddle" />
  <strong style="font-size: 1.6em;">NFL Offensive Analytics (2025)</strong>
<p>NFL 2025 play-by-play analytics (EPA, Red Zone) in Python with publication-style charts.</p>

## Visual Summary

### General Offensive Efficiency (All Downs)
![NFL Offensive Efficiency: Pass EPA/Play vs. Rush EPA/Play](visuals/pass_vs_rush_epa.png)

- **Module:** `general_efficiency.py`
- **Scope:** Clean `pass` and `run` plays across all downs (excluding kneels, spikes, and non-EPA plays).
- **Focus:** Quadrant scatter plot with team logos comparing passing and rushing EPA per play.

### Red Zone Effectiveness (Inside 20)
![NFL Red Zone Offensive Effectiveness](visuals/redzone_effectiveness.png)

- **Module:** `redzone_analysis.py` (or `redzone_efficiency.py`—match your filename)
- **Scope:** Clean `pass` and `run` plays with `yardline_100 <= 20` and a minimum of `25` qualifying Red Zone plays per team.
- **Focus:** Horizontal lollipop ranking paired with split columns for Pass EPA, Rush EPA, Overall RZ EPA, and TD%.

## Dataset & Metric Rules

| Analysis | Filter Scope | Minimum Sample | Key Metrics | Output |
| :--- | :--- | :--- | :--- | :--- |
| General Efficiency | `play_type` in `{pass, run}`, all downs, excl. kneels/spikes | Non-null `epa` & `posteam` | Pass EPA/play, Rush EPA/play | `visuals/pass_vs_rush_epa.png` |
| Red Zone Effectiveness | Same + `yardline_100 <= 20` | `rz_plays >= 25` | RZ EPA/play, Pass/Rush RZ EPA, TD% | `visuals/redzone_effectiveness.png` |

## Project Structure

```text
nfl_efficiency/
├── README.md
├── LICENSE
├── .gitignore
├── requirements.txt
├── general_efficiency.py
├── redzone_efficiency.py
├── assets/
│   └── logos/
├── data/
└── visuals/
    ├── pass_vs_rush_epa.png
    └── redzone_effectiveness.png
