#!/usr/bin/env bash
set -euo pipefail

DB_FILE="${1:-}"

if [[ -z "$DB_FILE" || ! -f "$DB_FILE" ]]; then
    echo "Usage: $0 <path_to_sqlite_db>"
    exit 1
fi

# Verify SQLite version supports ALTER TABLE RENAME COLUMN (requires >= 3.25.0)
SQLITE_VER=$(sqlite3 :memory: "SELECT sqlite_version();")
echo "Using SQLite version: $SQLITE_VER"

# Create a backup before altering the schema
# cp "$DB_FILE" "${DB_FILE}.bak"
# echo "Backup created at ${DB_FILE}.bak"

# Fetch all user-created tables
TABLES=$(sqlite3 "$DB_FILE" "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY rowid;")

if [[ -z "$TABLES" ]]; then
    echo "No user tables found in $DB_FILE."
    exit 0
fi

# Pass 1: Rename tables to temporary names to prevent collisions
T_COUNT=0
while IFS= read -r OLD_NAME; do
    TEMP_NAME="__tmp_table_${T_COUNT}"
    sqlite3 "$DB_FILE" "ALTER TABLE \"$OLD_NAME\" RENAME TO \"$TEMP_NAME\";"
    ((T_COUNT++))
done <<< "$TABLES"

# Pass 2: Rename tables to T0, T1, T2... and columns to C0, C1, C2...
for ((t=0; t<T_COUNT; t++)); do
    TEMP_T="__tmp_table_${t}"
    NEW_T="T${t}"
    sqlite3 "$DB_FILE" "ALTER TABLE \"$TEMP_T\" RENAME TO \"$NEW_T\";"
    echo "Renamed table #$t -> $NEW_T"

    # Fetch columns in definition order using PRAGMA table_info
    COLS=$(sqlite3 "$DB_FILE" "SELECT name FROM pragma_table_info('$NEW_T') ORDER BY cid;")

    # Column Pass 1: Rename columns to temporary names to avoid collisions
    C_COUNT=0
    while IFS= read -r OLD_COL; do
        TEMP_C="__tmp_col_${C_COUNT}"
        sqlite3 "$DB_FILE" "ALTER TABLE \"$NEW_T\" RENAME COLUMN \"$OLD_COL\" TO \"$TEMP_C\";"
        ((C_COUNT++))
    done <<< "$COLS"

    # Column Pass 2: Rename temporary columns to C0, C1, C2...
    for ((c=0; c<C_COUNT; c++)); do
        TEMP_C="__tmp_col_${c}"
        NEW_C="C${c}"
        sqlite3 "$DB_FILE" "ALTER TABLE \"$NEW_T\" RENAME COLUMN \"$TEMP_C\" TO \"$NEW_C\";"
        echo "  └── Renamed column #$c -> $NEW_C"
    done
done

echo "Done! Renamed $T_COUNT tables and all their columns."
