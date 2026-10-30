"""player-scout's data pipeline, orchestrated by Dagster (pipeline/assets.py).

    scripts/pipeline_ui.sh        the Dagster UI on http://127.0.0.1:3000
    python scripts/refresh.py     what the twice-weekly schedule runs
"""
import dagster as dg

from pipeline.assets import (action_values, deploy_job, live_site, refresh_job, site_data,
                             understat_xg, whoscored_events)

defs = dg.Definitions(
    assets=[whoscored_events, understat_xg, action_values, site_data, live_site],
    jobs=[refresh_job, deploy_job],
)
