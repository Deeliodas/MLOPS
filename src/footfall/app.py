"""Read-only Streamlit dashboard for next-day forecasts and live monitoring."""

import logging

import altair as alt
import pandas as pd
import streamlit as st

from footfall.common.config import SETTINGS
from footfall.features.store import load_feature_store
from footfall.inference import next_day_target_timestamps
from footfall.monitoring import match_verified_outcomes, evaluate_monitoring
from footfall.prediction_store import load_predictions, select_latest_forecast


LOCAL_TIMEZONE = SETTINGS["time"]["local_timezone"]


@st.cache_data(ttl=180)
def read_predictions():
    return load_predictions()


@st.cache_data(ttl=180)
def read_features():
    return load_feature_store()


def local_time(timestamp) -> str:
    return pd.Timestamp(timestamp).tz_convert(LOCAL_TIMEZONE).strftime(
        "%d %b %Y, %H:%M %Z"
    )


def forecast_chart(batch: pd.DataFrame):
    chart_data = batch[["target_timestamp", "prediction", "p10", "p50", "p90"]].copy()
    chart_data["local_hour"] = (
        chart_data["target_timestamp"]
        .dt.tz_convert(LOCAL_TIMEZONE)
        .dt.strftime("%H:%M %Z")
    )
    x = alt.X(
        "local_hour:O",
        title="Local hour",
        sort=chart_data["local_hour"].tolist(),
        axis=alt.Axis(labelAngle=-45),
    )
    base = alt.Chart(chart_data).encode(x=x)
    band = base.mark_area(color="#5C9BB4", opacity=0.25).encode(
        y=alt.Y("p10:Q", title="Pedestrians per hour", scale=alt.Scale(zero=True)),
        y2="p90:Q",
        tooltip=[
            alt.Tooltip("local_hour:O", title="Hour"),
            alt.Tooltip("p10:Q", format=".0f", title="P10"),
            alt.Tooltip("p90:Q", format=".0f", title="P90"),
        ],
    )
    point = base.mark_line(color="#176389", point=True, strokeWidth=3).encode(
        y="prediction:Q",
        tooltip=[
            alt.Tooltip("local_hour:O", title="Hour"),
            alt.Tooltip("prediction:Q", format=".0f", title="Point forecast"),
            alt.Tooltip("p50:Q", format=".0f", title="P50"),
        ],
    )
    median = base.mark_line(color="#A56A36", strokeDash=[5, 4]).encode(y="p50:Q")
    return (band + point + median).properties(height=340)


def show_forecast(predictions: pd.DataFrame, now: pd.Timestamp):

    expected = next_day_target_timestamps(now)
    target_date = expected[0].tz_convert(LOCAL_TIMEZONE).date()

    st.subheader(f"Tomorrow's forecast · {target_date:%d %B %Y}")

    batch = select_latest_forecast(predictions, expected, now)

    if batch.empty:
        st.warning("No complete forecast for tomorrow is available yet.")
        return

    issued = batch["forecast_generated_at"].iloc[0]
    age_hours = (now - issued).total_seconds() / 3600

    if age_hours > SETTINGS["prediction_store"]["max_prediction_age_hours"]:
        st.warning(
            "The last forecast is older than the expected update interval. "
            "Use it with caution."
        )

    degraded = int((batch["missing_feature_count"] > 0).sum())
    if degraded:
        st.warning(
            f"{degraded} hourly forecasts used missing historical pedestrian features."
        )

    peak = batch.loc[batch["prediction"].idxmax()]
    col1, col2, col3 = st.columns(3)
    col1.metric("Expected total hourly counts", f"{batch['prediction'].sum():,.0f}")
    col2.metric("Peak hour", local_time(peak["target_timestamp"]).split(", ")[1])
    col3.metric("Served model version", batch["model_version"].iloc[0])

    st.caption(
        f"Issued {local_time(issued)} · {len(batch)} hourly forecasts · "
        "Hourly counts are not unique daily visitors."
    )

    st.altair_chart(forecast_chart(batch), width="stretch")
    st.caption("Blue line: point forecast · Dashed line: P50 · Shaded range: P10–P90 (nominal 80%).")

    table = batch[["target_timestamp", "prediction", "p10", "p50", "p90"]].copy()
    table["target_timestamp"] = table["target_timestamp"].map(local_time)
    table[["prediction", "p10", "p50", "p90"]] = table[
        ["prediction", "p10", "p50", "p90"]
    ].round(0).astype(int)
    table = table.rename(columns={
        "target_timestamp": "Local target hour",
        "prediction": "Forecast",
        "p10": "P10",
        "p50": "P50",
        "p90": "P90",
    })

    with st.expander("Hourly forecast table"):
        st.dataframe(table, hide_index=True, width="stretch")

    st.download_button(
        "Download hourly forecast (CSV)",
        table.to_csv(index=False),
        file_name=f"zurich-footfall-{target_date}.csv",
        mime="text/csv",
    )


def show_monitoring(predictions: pd.DataFrame, features: pd.DataFrame, now: pd.Timestamp):
    st.subheader("Live model monitoring")
    if not features.empty and {"target_unverified", "target_pedestrians", "target_timestamp"}.issubset(features.columns):
        verified = features[
            features["target_unverified"].eq(False).fillna(False)
            & features["target_pedestrians"].notna()
        ]
        if not verified.empty:
            latest_label = verified["target_timestamp"].max()
            st.caption(f"Latest verified source label: {local_time(latest_label)}")
            if (
                now - latest_label
                > pd.Timedelta(hours=SETTINGS["training"]["max_label_age_hours"])
            ):
                st.warning("Verified source labels are stale.")

    matched = match_verified_outcomes(predictions, features, now)
    metrics = evaluate_monitoring(matched, now)

    if not metrics["verified_rows"]:
        st.info(
            "Monitoring is pending until verified pedestrian counts arrive "
            "for previously issued forecasts."
        )
        return

    cols = st.columns(3)
    cols[0].metric("Live MAE", f"{metrics['mae']:.1f}")
    cols[1].metric("P10–P90 coverage", f"{metrics['coverage']:.1%}")
    cols[2].metric("Verified hours evaluated", metrics["verified_rows"])

    st.caption(
        f"Last {SETTINGS['monitoring']['lookback_days']} days; latest pre-target "
        "forecast per hour; potentially multiple deployed models."
    )

    if metrics["baseline_mae"] is not None:
        st.write(
            f"Weekly baseline MAE: **{metrics['baseline_mae']:.1f}** · "
            f"Forecast MAE on those same {metrics['baseline_rows']} hours: "
            f"**{metrics['baseline_comparable_model_mae']:.1f}**"
        )

    plot = matched[["target_timestamp", "prediction", "target_pedestrians"]].copy()
    plot["local_hour"] = plot["target_timestamp"].map(local_time)
    plot = plot.melt(
        id_vars=["target_timestamp", "local_hour"],
        value_vars=["prediction", "target_pedestrians"],
        var_name="series",
        value_name="pedestrians",
    )
    chart = alt.Chart(plot).mark_line().encode(
        x=alt.X("target_timestamp:T", title="Target time (UTC)", scale=alt.Scale(type="utc")),
        y=alt.Y("pedestrians:Q", title="Pedestrians per hour"),
        color=alt.Color(
            "series:N",
            title=None,
            scale=alt.Scale(
                domain=["prediction", "target_pedestrians"],
                range=["#176389", "#A56A36"],
            ),
        ),
        tooltip=["local_hour:N", "series:N", alt.Tooltip("pedestrians:Q", format=".0f")],
    ).properties(height=280)
    st.altair_chart(chart, width="stretch")

    if metrics["drift_detected"] is None:
        st.info("Not enough verified forecasts for the two-window performance drift check.")
    else:
        st.write(
            f"Recent {SETTINGS['monitoring']['drift_window_days']}-day MAE: "
            f"**{metrics['recent_mae']:.1f}** · "
            f"Previous window MAE: **{metrics['previous_mae']:.1f}**"
        )
        if not metrics["drift_detected"]:
            st.success("No performance drift alert in the compared windows.")

    for warning in metrics["warnings"]:
        st.warning(warning)

    st.caption(
        f"Raw quantile crossing rate: {metrics['raw_crossing_fraction']:.1%}. "
        "Served quantiles are clipped to non-negative values and ordered."
    )


def main():
    st.set_page_config(
        page_title="Zurich Footfall Forecast",
        page_icon="🚶",
        layout="wide",
    )
    st.title("Zurich Footfall Forecast")
    st.caption("Bahnhofstrasse Mitte · Next-day pedestrian forecast · Zurich local time")

    try:
        predictions = read_predictions()
        features = read_features()
    except Exception:
        logging.exception("Unable to read the feature or prediction store")
        st.error("Data is temporarily unavailable. Please try again later.")
        return

    now = pd.Timestamp.now(tz="UTC")

    forecast_tab, monitoring_tab = st.tabs(["Forecast", "Monitoring"])
    with forecast_tab:
        show_forecast(predictions, now)
    with monitoring_tab:
        show_monitoring(predictions, features, now)


if __name__ == "__main__":
    main()
