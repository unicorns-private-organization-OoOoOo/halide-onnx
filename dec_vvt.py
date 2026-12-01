import sys
from cryptography.fernet import Fernet

key = open('/root/scrape/backups/teknox2281ax2/encryption_key.key', 'rb').read().strip()
f = Fernet(key)
pt = f.decrypt(open(sys.argv[1], 'rb').read())
print('decrypted bytes:', len(pt))
print('head hex:', pt[:32].hex())
print('head repr:', repr(pt[:120]))
print('ascii-ish first 100k:', all(32 <= b < 127 or b in (9, 10, 13) for b in pt[:100000]))
open('/tmp/iq.dec', 'wb').write(pt)
