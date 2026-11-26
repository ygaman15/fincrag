# Financial statements

Put one Screener.in export per company here, named by ticker:

    data/financials/TCS.xlsx
    data/financials/INFY.xlsx

How to export: log in to screener.in, open
`https://www.screener.in/company/<TICKER>/consolidated/` and click **Export to Excel**.
Always use the `/consolidated/` page: the file itself does not say which view it came from.

The loader checks the company name inside the file against `universe.yaml` and refuses
a file saved under the wrong ticker. Re-export every quarter to pick up new results.
Exports are excluded from git (.gitignore) because the data belongs to Screener.
