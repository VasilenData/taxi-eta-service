# Taxi Trip Duration Service

[![CI](https://github.com/VasilenData/taxi-eta-service/actions/workflows/ci.yml/badge.svg)](https://github.com/VasilenData/taxi-eta-service/actions/workflows/ci.yml)

**Predicts taxi trip duration at booking time from zones, pickup time, weekday and passenger count, without needing recorded trip distance.**

[Booking report](reports/booking-2023-h1/index.html) · [Public API docs](https://taxi-booking-api-demo.up.railway.app/docs) · [Full evidence](docs/DETAILS.md)

## Result

- **4.07-minute MAE** on 200,000 held-out June 2023 trips, versus 5.57 minutes for the training-only route/hour/global median baseline, **27.02% lower**. Verified 11 November 2026.
- May-calibrated nominal 80% intervals covered 80.59% of June targets, with a mean width of 14.21 minutes.
- Separate historical distance-assisted experiment: **3.52-minute MAE** on 3.35 million October 2023 trips versus 9.33 for a distance-and-speed baseline. It used realized taximeter distance and an older test-driven promotion rule, so this is not booking-time accuracy evidence.
- Historical serving benchmark, before the booking model: **384 req/s** at **p95 57 ms** with 4 workers and 16 clients. The load generator shared the machine, so throughput is a floor; these timings have not been repeated for the booking model.

```mermaid
flowchart LR
    D[TLC parquet] --> T[Booking workflow: fit, validate, calibrate, test]
    T --> G{Validation beats training-only baseline?}
    G -- yes --> R[Verified atomic bundle]
    G -- no --> X[Keep candidate report]
    R --> A[FastAPI]
    A --> M[/metrics/]
    A --> DR[/drift PSI/]
```

## Run it

```bash
pip install -r requirements-dev.txt
PYTHONPATH=src uvicorn tripeta.api:app --port 8000
```

## Decisions

1. **Leave distance out at booking.** Zones, pickup hour, weekday and passenger count are available without recorded trip distance. No route planner is integrated, and accuracy with a planned-route estimate has not been evaluated.
2. **Keep calibration separate from the final test.** The booking workflow uses different months for fitting, validation, calibration and final assessment; June results never control promotion. Repeatedly inspecting the report while tuning would still overfit it.
3. **Publish a model and metadata as one local file bundle.** Atomic replacement lets readers load one snapshot and preserves the previous bundle after a failed publication. The registry is single-writer, not a distributed compare-and-swap service, and cannot guarantee against filesystem or hardware failure.

## Limits

- Results use bounded samples of eligible completed TLC trips, not live traffic or production performance. Interval coverage under future shift is not guaranteed.
- The separate historical model used realized taximeter distance; its results are not booking-time accuracy evidence. Historical serving measurements predate the booking model, and sample-based CI tests verify behavior, not the published 3.35-million-trip performance claim.
- `/drift` returns `insufficient_data` until 200 requests arrive and keeps only the last 5,000 in memory. A production setup would write requests to a log or topic.
- The public API documentation is hosted on a Railway trial. A dated probe on 11 November 2026 observed four endpoint/contract checks, but this is one observation, not continuous monitoring or a latency-percentile or uptime/SLA claim. Trial availability can end; local and Docker setup remain available.

More: [full numbers, segments and limits](docs/DETAILS.md) · [booking workflow](docs/BOOKING.md) · [model card](docs/MODEL_CARD.md) · [probe workflow](.github/workflows/probe.yml)

**Stack:** Python, FastAPI, Pydantic, LightGBM, MLflow, Prometheus, Docker, pytest.
