"""
Run this script ON THE SERVER first to understand actual field names.
Usage: python inspect_data.py

This will print schema, sample data, and dtypes for each key table,
so you can update data_loader.py column names accordingly.
"""
from data_loader import inspect_table, COMMONCACHE, _list_files

KEY_TABLES = [
    "Returns",
    "BaseData",
    "Shares",
    "BSDU",
    "ActDU",
    "ETFT0",
    "ETFT1",
    "Interval5mTickStats",
    "__universe",
]

print(f"Commoncache root: {COMMONCACHE}")
print(f"Exists: {COMMONCACHE.exists()}\n")
print("=" * 70)

for table in KEY_TABLES:
    print(f"\n{'=' * 70}")
    try:
        files = _list_files(table)
        print(f"TABLE: {table}  ({len(files)} files)")
        # Show first file's structure
        inspect_table(table, n_rows=3)
    except FileNotFoundError as e:
        print(f"  [NOT FOUND] {e}")
    except Exception as e:
        print(f"  [ERROR] {e}")

print("\n" + "=" * 70)
print("Done. Update data_loader.py column names based on the above output.")
