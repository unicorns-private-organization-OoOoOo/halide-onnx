#!/bin/bash
VVT="$1"
KEYFILE=/root/scrape/backups/teknox2281ax2/encryption_key.key
W=/tmp/fernet.$$
mkdir -p $W
tr '_-' '/+' < "$VVT" | base64 -d > $W/token.bin 2>$W/err1
SIZE=$(stat -c %s $W/token.bin)
echo "token bytes: $SIZE  (err1: $(cat $W/err1))"
CTLEN=$((SIZE - 57))
dd if=$W/token.bin of=$W/head.bin bs=1 count=25 status=none
dd if=$W/token.bin of=$W/ct.bin bs=1 skip=25 count=$CTLEN status=none
dd if=$W/token.bin of=$W/hmac.bin bs=1 skip=$((25+CTLEN)) count=32 status=none
KEYHEX=$(tr '_-' '/+' < $KEYFILE | base64 -d | od -An -tx1 | tr -d ' \n')
echo "key hex len: ${#KEYHEX}"
SIGNHEX=${KEYHEX:0:32}
ENCHEX=${KEYHEX:32:32}
IVHEX=$(dd if=$W/token.bin bs=1 skip=9 count=16 status=none | od -An -tx1 | tr -d ' \n')
CALC=$(cat $W/head.bin $W/ct.bin | openssl dgst -sha256 -mac HMAC -macopt hexkey:$SIGNHEX -binary | od -An -tx1 | tr -d ' \n')
STORED=$(od -An -tx1 $W/hmac.bin | tr -d ' \n')
if [ "$CALC" = "$STORED" ]; then echo "HMAC: OK (this key made this token)"; else echo "HMAC: MISMATCH"; fi
openssl enc -aes-128-cbc -d -K "$ENCHEX" -iv "$IVHEX" -in $W/ct.bin -out $W/plain.bin && echo "aes: decrypted"
echo "plaintext bytes: $(stat -c %s $W/plain.bin)"
echo "--- type ---"
file $W/plain.bin
echo "--- first 200 bytes ---"
head -c 200 $W/plain.bin | od -c | head -14
echo "--- text preview ---"
head -c 300 $W/plain.bin
echo
echo "WORKDIR $W"
