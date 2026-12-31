# Empirical inputs

Counts exclude headers. SHA-256 covers every byte of the indicated CSV.

| File | Vintage and immediate source | Rows | Columns | SHA-256 |
|---|---|---:|---:|---|
| colon.csv | R survival 3.8-12 dated 2026-09-02, colon trial data | 929 | 8 | 35abce7f46ec1bd9b957143ab391edb7e3afe22bf7b261a28df51394013ec1ef |
| cms_hcris_fy2024_sth.csv | FY 2024 hospital reports, copied unchanged from `/tmp/sota-data/cms_hcris_fy2024_sth.csv` | 2,977 | 18 | 610e1b61c4cbe36a2cca7e1cf853f60874140638bb40924c62bf0945a63dcdf3 |

## Colon trial

From the repository root, run `Rscript scripts/export_colon.R` with that package version to reproduce the extract. See the [survival data dictionary and study references](https://stat.ethz.ch/R-manual/R-devel/library/survival/html/colon.html). The export joins each patient's recurrence and death records by verified matching ID and order. The original table has 1,858 rows and 16 columns. No patient was removed.

- `id,arm,age,sex` come from the death record, with arm taken from rx.
- `time,event` are days to death or last follow-up and the death indicator.
- `dfs_days,dfs_event` are days to recurrence, death or censoring and the composite event indicator. Recurrence follow-up never exceeds death follow-up. All 38 deaths without observed recurrence have matching endpoint times. The composite counts each patient once.
- The PSA uses 365.25 days per year. The stress test splits overall follow-up into consecutive seven-day intervals and a possible shorter final interval. It preserves 1,551,389 days and 452 deaths in 222,012 patient-weeks.

## Hospital reports

The public parent series is [CMS HCRIS Hospital 2552-2010](https://www.cms.gov/data-research/statistics-trends-and-reports/cost-reports/hospital-2552-2010-form). The staged short-term hospital extract is the precise input to this analysis. Its upstream extraction date and selection code were not supplied. The descriptive medians use all report rows and the supplied alos and total_costs columns. No linkage to trial participants is assumed.
