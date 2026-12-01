import base64, struct, datetime, collections, math

p = r"C:\converter-project\halide-onnx-lib\iq129-enhanced3.vvt"
raw = open(p, 'rb').read()
print("file bytes:", len(raw))
s = raw.decode('ascii')
print("newlines:", s.count('\n'), "CR:", s.count('\r'), "spaces:", s.count(' '))
allowed = set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_=")
print("chars outside urlsafe-b64 alphabet:", sorted(set(s) - allowed))
print("'=' padding chars:", s.count('='), "last 4 chars:", s[-4:])
print("first 40:", s[:40])
data = base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))
print("decoded bytes:", len(data))
print("version byte: 0x%02x" % data[0])
ts = struct.unpack(">Q", data[1:9])[0]
print("timestamp:", ts, datetime.datetime.fromtimestamp(ts, datetime.timezone.utc).isoformat())
iv = data[9:25]
ct = data[25:-32]
mac = data[-32:]
print("iv:", iv.hex())
print("ciphertext:", len(ct), "multiple of 16:", len(ct) % 16 == 0)
print("hmac:", mac.hex())
print("layout 1+8+16+%d+32 = %d" % (len(ct), 1+8+16+len(ct)+32))
c = collections.Counter(ct)
H = -sum(v/len(ct)*math.log2(v/len(ct)) for v in c.values())
print("ciphertext entropy: %.4f bits/byte, %d distinct symbols" % (H, len(c)))
