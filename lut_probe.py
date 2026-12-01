import numpy as np

path = r"C:\converter-project\halide-onnx-lib\iq129-enhanced3.cube"
N = None
vals = []
for ln in open(path, 'r', errors='replace'):
    s = ln.strip()
    if not s or s[0] == '#':
        continue
    up = s.upper()
    if up.startswith('LUT_3D_SIZE'):
        N = int(s.split()[1]); continue
    if up.startswith(('TITLE', 'LUT_1D', 'DOMAIN_')):
        continue
    p = s.split()
    if len(p) == 3:
        vals.append((float(p[0]), float(p[1]), float(p[2])))

a = np.array(vals)
print('N =', N, 'entries =', a.shape[0], 'expected', N**3)
lut = a.reshape(N, N, N, 3)
print('component min:', np.round(a.min(0), 6), ' max:', np.round(a.max(0), 6))
print('frac <0: %.6f   frac >1: %.6f' % ((a < 0).mean(), (a > 1).mean()))

i = np.arange(N)
x = i / (N - 1)
neu = lut[i, i, i]
print('\n-- neutral axis (r=g=b=x) --')
for k in [0, 1, 2, 3, 4, 6, 8, 10, 13, 16, 19, 23, 26, 32, 39, 45, 52, 58, 62, 64]:
    print('  x=%.4f -> %.6f %.6f %.6f' % (x[k], neu[k,0], neu[k,1], neu[k,2]))

y = neu[:, 0]
m = (x > 0.02) & (x < 0.95) & (y > 1e-6)
gfit = np.polyfit(np.log(x[m]), np.log(y[m]), 1)[0]
print('\nbest-fit gamma y=x^g over 0.02..0.95:  g = %.4f' % gfit)
for gg in (1.0, 1.8, 2.0, 2.2, 2.4, 2.6, 2.8):
    pred = x ** (1.0 / gg)
    err = np.sqrt(np.mean((pred[m] - y[m]) ** 2))
    print('   display gamma %.1f  RMSE %.5f' % (gg, err))
for gg in (1.8, 2.0, 2.2, 2.4, 2.6):
    pred = x ** gg
    err = np.sqrt(np.mean((pred[m] - y[m]) ** 2))
    print('   encode gamma %.1f  RMSE %.5f' % (gg, err))

print('\n-- sRGB --')
def srgb_oetf(v):
    return np.where(v <= 0.0031308, v * 12.92, 1.055 * np.power(np.maximum(v, 0), 1/2.4) - 0.055)
def srgb_eotf(v):
    return np.where(v <= 0.04045, v / 12.92, np.power((v + 0.055) / 1.055, 2.4))
print('   RMSE x^sRGB-oetf vs y: %.5f' % np.sqrt(np.mean((srgb_oetf(x)[m] - y[m])**2)))
print('   RMSE srgb_eotf(x) vs y: %.5f' % np.sqrt(np.mean((srgb_eotf(x)[m] - y[m])**2)))

def pq_oetf(L):  # linear 0..1 (of 10000 nits) -> signal
    m1, m2, c1, c2, c3 = 0.1593017578125, 78.84375, 0.8359375, 18.8515625, 18.6875
    L = np.maximum(L, 0)
    return np.power((c1 + c2*np.power(L, m1)) / (1 + c3*np.power(L, m1)), m2)
print('   RMSE PQ_oetf(x) vs y: %.5f' % np.sqrt(np.mean((pq_oetf(x)[m] - y[m])**2)))

print('\n-- channel axes --')
for name, arr in (('R', lut[i, 0, 0]), ('G', lut[0, i, 0]), ('B', lut[0, 0, i])):
    print('  %s axis: x=0.1->%s  x=0.5->%s  x=1.0->%s' % (name,
          np.round(arr[6], 5), np.round(arr[32], 5), np.round(arr[64], 5)))

print('\n-- white/black corners --')
print('  (0,0,0) ->', np.round(lut[0,0,0], 6))
print('  (1,1,1) ->', np.round(lut[-1,-1,-1], 6))
print('  (1,0,0) ->', np.round(lut[-1,0,0], 5))
print('  (0,1,0) ->', np.round(lut[0,-1,0], 5))
print('  (0,0,1) ->', np.round(lut[0,0,-1], 5))

# derivative smoothness of neutral curve
d = np.diff(y)
print('\nneutral derivative: min %.4f max %.4f, negative steps: %d' % (d.min(), d.max(), (d < 0).sum()))
print('y at x=0.18:', np.round(np.interp(0.18, x, y), 5), ' at x=0.5:', np.round(np.interp(0.5, x, y), 5))
