import pandas as pd
sheets = pd.read_excel('C:/Users/Admin/Desktop/etf/data/etf_indicators.xlsx', sheet_name=None)
for name, df in sheets.items():
    print(f"=== Sheet: {name} ({len(df)} rows) ===")
    print("Columns:", list(df.columns))
    print(df.head(5).to_string())
    print()
