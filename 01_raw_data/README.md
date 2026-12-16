# Raw listings

The raw files are not published, because the descriptions were written by private persons and can contain telephone numbers. The programs expect:

| File | Listings | Columns | SHA-256 |
|---|---|---|---|
| `nhatot/nhatot_raw.csv` | 24,705 | 48 | `68700a2e986b43273447df8c67fa131c1e76e4b95f5b24e28d6963af95bc2863` |
| `alonhadat/alonhadat_raw.csv` | 2,211 | 22 | `26e271164ab3608bcc9e7ddd5e0fc0112f5a6ff97f6ce85028a159dee767bd8e` |

They were made with the programs in `src/collect/`. Websites change every day, so a new collection gives other listings and other results. `phase4_splitting/split.py` stops when the integrated table is not the one of the report; for new data, change `INTEGRATED_SHA256` and the counts in `checks()`.
