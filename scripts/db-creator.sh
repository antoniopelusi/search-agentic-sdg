#!/usr/bin/env bash

set -xeuo pipefail

DB=$1
MIMIC=$2

rm -f $DB

for FILE in $(ls $MIMIC/*.csv); do
  echo $FILE
  TABLE_NAME=$(basename $FILE | cut -f1 -d.)
  # echo "CREATE TABLE $TABLE_NAME($(head -n1 $FILE | tr -d '"' | sed 's/,/, /'))" | sqlite3 $DB
  echo ".import '$FILE' $TABLE_NAME --csv" | sqlite3 $DB
done
