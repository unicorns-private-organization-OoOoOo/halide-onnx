#!/bin/bash
KEYHEX=$(tr '_-' '/+' < /root/scrape/backups/teknox2281ax2/encryption_key.key | base64 -d | od -An -tx1 | tr -d ' \n')
IN="$1"; OUT="$2"
W=/tmp/d.$$
mkdir -p $W
tr '_-' '/+' < "$IN" | base64 -d > $W/t.bin
SIZE=$(stat -c %s $W/t.bin); CTLEN=$((SIZE-57))
dd if=$W/t.bin of=$W/ct.bin bs=1 skip=25 count=$CTLEN status=none
IVHEX=$(dd if=$W/t.bin bs=1 skip=9 count=16 status=none | od -An -tx1 | tr -d ' \n')
openssl enc -aes-128-cbc -d -K "${KEYHEX:32:32}" -iv "$IVHEX" -in $W/ct.bin -out "$OUT"
rm -rf $W
