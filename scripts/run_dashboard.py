"""Build the Folium hotspot map and / or launch the Dash dashboard."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.utils import get_logger, load_config  # noqa: E402
from src.visualization.dashboard import build_app  # noqa: E402
from src.visualization.hotspot_map import build_hotspot_map, save_map  # noqa: E402


def _read_events(processed_dir: str) -> pd.DataFrame:
    p = Path(processed_dir) / "events"
    if p.exists():
        return pd.read_parquet(p)
    synth = Path(processed_dir).parent / "synthetic" / "events.parquet"
    if synth.exists():
        return pd.read_parquet(synth)
    raise FileNotFoundError("Run scripts/run_pipeline.py first")


def _read_clusters(reports_dir: str) -> pd.DataFrame | None:
    for name in ("hdbscan_clusters.csv", "dbscan_clusters.csv"):
        f = Path(reports_dir) / name
        if f.exists():
            return pd.read_csv(f)
    return None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--map-only", action="store_true", help="Build map and exit")
    p.add_argument("--port", type=int, default=8050)
    args = p.parse_args()

    cfg = load_config()
    log = get_logger("dashboard")
    events = _read_events(cfg["paths"]["processed_dir"])
    clusters = _read_clusters(cfg["paths"]["reports_dir"])

    fmap = build_hotspot_map(events, clusters)
    out = save_map(fmap, cfg["paths"]["maps_dir"])
    log.info("Hotspot map saved to %s", out)

    if args.map_only:
        return
    log.info("Launching Dash dashboard on port %d ...", args.port)
    app = build_app(cfg["paths"]["processed_dir"])
    app.run(host="0.0.0.0", port=args.port, debug=False)


if __name__ == "__main__":
    main()
