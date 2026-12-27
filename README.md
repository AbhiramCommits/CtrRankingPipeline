# CtrRankingPipeline

A two-stage ad ranking pipeline: retrieve candidate ads, then predict click-through rate (CTR) for each one.
It covers Spark ingestion, point-in-time features, a two-tower retriever with FAISS, a DLRM ranker with two baselines, offline evaluation and a FastAPI service.
I trained and tested it on 2.1 million real Criteo ad impressions.

Measured on a GitHub Actions runner (4 vCPUs, 16 GB, no GPU).

## Results on real Criteo logs

The data covers the first 21 days of Criteo's click logs: 100,000 random rows from one file per day. The models train on days 0–16, validate on 17–18 and are scored on 19–20 (200,000 rows, 3.4% clicked).

**Ranking**

| Model | AUC | Log loss | Normalized entropy | Calibration error | Predicted / actual clicks |
|---|---|---|---|---|---|
| DLRM | 0.711 | 0.1388 | 0.936 | 0.0065 | 1.12 |
| Logistic regression | 0.728 | 0.1383 | 0.933 | 0.0081 | 0.97 |
| **LightGBM** | **0.744** | **0.1343** | **0.906** | **0.0021** | 0.98 |

LightGBM wins on every measure. The DLRM comes last, behind logistic regression, and predicts 12% too many clicks.

**Retrieval** (54,700 ads; is the clicked ad in the top k?)

| Method | Top 10 | Top 50 | Top 100 |
|---|---|---|---|
| Most-clicked ads, same list for everyone | 0.490 | 0.689 | 0.734 |
| Two-tower, FAISS IVF index | 0.677 | 0.744 | 0.764 |
| Two-tower, exact search | 0.677 | 0.747 | 0.769 |

The retriever helps most in the top 10. At 100 it is only 3 points better than the popularity list. The IVF index returns 84% of the exact top 100 and takes 0.02 ms per query instead of 0.17 ms.

**Serving** (8 clients sending real test rows for 30 seconds)

| Requests/s | p50 | p95 | p99 | Retrieval, mean | Ranking, mean |
|---|---|---|---|---|---|
| 513 | 15.4 ms | 16.4 ms | 18.7 ms | 0.42 ms | 0.91 ms |

Source: [`results/criteo/`](results/criteo).

## Results on synthetic data

The generator makes 1 million rows in the same format, so the pipeline runs offline. It has little signal to learn, so I use it only as a test path.

| | DLRM | Logistic regression | LightGBM |
|---|---|---|---|
| AUC | 0.549 | 0.572 | 0.585 |

The two-tower model finds none of the clicked ads in its top 100 of 278,799. The popularity list finds 19%.

Source: [`results/synthetic/`](results/synthetic).

## Corrections to earlier results

This README used to report retrieval recall of 0.90 to 1.00 on synthetic data. That was wrong for two reasons:

- Recall counted some misses as hits.
- The query included the correct ad's own impression count and CTR, which gave the answer away.

Both are fixed and have tests.

## Validated and not validated

Validated:

- Splits are by day, and scaling and vocabularies are fitted on training days only.
- CTR history uses only events before each row. Tests compare it with values worked out by hand.
- Every number above comes from one workflow run per dataset.

Not validated:

- Any effect on live traffic, revenue or real users.
- The full Criteo logs. I used 2.1 million rows out of billions.
- GPU training, or a tuned DLRM. It ran with one set of settings and one seed.

## How to run

```bash
make install
make data        # synthetic
make features train eval bench
make test
```

For the real data, replace `make data` with:

```bash
python scripts/download_criteo.py
python scripts/run_ingest.py --raw data/raw/criteo.parquet --base-ts "2015-02-15 00:00:00"
```

The `real-criteo` workflow runs both datasets. To serve: `uvicorn ctr.serving.app:app --port 8000`, or `docker compose up --build`.

## Limitations

- Criteo hides what its columns mean. Treating C1, C6 and C9 together as the ad is my assumption, so "ad" here may not be a real ad.
- The days are real, but the logs have no time of day, so the time within a day is made up. The calendar dates are placeholders.
- Criteo sampled clicks and non-clicks at different rates, so 3.4% is not the true click rate.
- The ranker trains only on ads that were shown, not on the ones the retriever returns.
- Batching requests barely raises throughput: 413 requests/s one at a time, 487 in batches of 8, 390 in batches of 512.
- The Criteo data is under CC BY-NC-SA 4.0 and is not included here.

## What I learned

- TODO
- TODO
- TODO
