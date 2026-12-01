import numpy as np

path = r"C:\converter-project\halide-onnx-lib\iq129-enhanced3.cube"
N = None; vals = []
for ln in open(path, 'r', errors='replace'):
    s = ln.strip()
    if not s or s[0] == '#': continue
    up = s.upper()
    if up.startswith('LUT_3D_SIZE'): N = int(s.split()[1]); continue
    if up.startswith(('TITLE','LUT_1D','DOMAIN_')): continue
    p = s.split()
    if len(p) == 3: vals.append([float(p[0]), float(p[1]), float(p[2])])
a = np.array(vals)
lut_rgb = a.reshape(N, N, N, 3)      # index = r*N^2 + g*N + b   (cube spec)
lut_bgr = lut_rgb.transpose(2, 1, 0, 3)  # index = b*N^2 + g*N + r

def jac(L, k):
    h = 2
    def P(r, g, b): return L[r, g, b]
    J = np.zeros((3, 3))
    for c, (dr, dg, db) in enumerate([(1,0,0),(0,1,0),(0,0,1)]):
        hi = P(k+dr*h, k+dg*h, k+db*h); lo = P(k-dr*h, k-dg*h, k-db*h)
        J[:, c] = (hi - lo) / (2*h/(N-1))
    return J

print('Jacobian at neutral 0.5, .cube R-major reading:')
print(np.round(jac(lut_rgb, 32), 3))
print('Jacobian at neutral 0.5, B-major reading (R<->B swapped):')
print(np.round(jac(lut_bgr, 32), 3))

i = np.arange(N); x = i/(N-1)
y = lut_rgb[i, i, i][:, 0]

m1=0.1593017578125; m2=78.84375; c1=0.8359375; c2=18.8515625; c3=18.6875
def pq_dec(n):
    n = np.clip(n, 0, 1); p = np.power(n, 1/m2)
    return np.power(np.maximum(p-c1, 0)/(c2-c3*p), 1/m1)
def pq_enc(L):
    L = np.clip(L, 0, 1); p = np.power(L, m1)
    return np.power((c1+c2*p)/(1+c3*p), m2)
def srgb_dec(v): return np.where(v<=0.04045, v/12.92, np.power((np.maximum(v,0)+0.055)/1.055, 2.4))
def hlg_dec(E):
    a,b,c = 0.17883277, 0.28466892, 0.55991073
    E = np.clip(E,0,1)
    return np.where(E<=0.5, E*E/3.0, (np.exp((E-c)/a)+b)/12.0)
def logc_dec(v):
    cut,aa,bb,cc,dd,ee,ff = 0.010591,5.555556,0.052272,0.247190,0.385537,5.367655,0.092809
    v = np.asarray(v, float)
    return np.where(v > ee*cut+ff, (np.power(10,(v-dd)/cc)-bb)/aa, (v-ff)/ee)
def acescct_dec(v):
    v = np.asarray(v, float)
    return np.where(v<=0.155251141552511, (v-0.0729055341958355)/10.5402377416545, np.power(2, v*17.52-9.72))
def vlog_dec(v):
    v = np.asarray(v, float)
    cut = 0.181; b_, c_, d_ = 0.00873, 0.241514, 0.598206
    lin = np.where(v < cut, (np.power(10,(v-d_)/c_)-b_)/0.9, (v-0.125)/5.6)
    return lin

INS = {
 'linear': lambda v: np.clip(v,0,None),
 'gamma2.0': lambda v: np.power(np.clip(v,0,None),2.0),
 'gamma2.2': lambda v: np.power(np.clip(v,0,None),2.2),
 'gamma2.4': lambda v: np.power(np.clip(v,0,None),2.4),
 'srgb': srgb_dec,
 'PQ': pq_dec,
 'HLG': hlg_dec,
 'LogC3': logc_dec,
 'ACEScct': acescct_dec,
 'VLog': vlog_dec,
}
OUTS = {
 'linear': lambda v: np.clip(v,0,None),
 'gamma2.2': lambda v: np.power(np.clip(v,0,None),2.2),
 'gamma2.4': lambda v: np.power(np.clip(v,0,None),2.4),
 'srgb': lambda v: srgb_dec(v),
 'PQ': pq_dec,
 'HLG': hlg_dec,
 'LogC3': logc_dec,
 'ACEScct': acescct_dec,
 'VLog': vlog_dec,
}

sel = (x >= 0.22) & (x <= 1.0)
rows = []
for ni, fi in INS.items():
    Lin = fi(x)
    for no, fo in OUTS.items():
        Lout = fo(y)
        ok = sel & (Lin > 1e-6) & (Lout > 1e-9)
        if ok.sum() < 20: continue
        r = np.log10(Lout[ok]/Lin[ok])
        rows.append((np.std(r), np.mean(r), ni, no))
rows.sort()
print('\n%-8s %-8s  spread(std log10 ratio)  mean log10 ratio  -> gain' % ('in','out'))
for sd, mn, ni, no in rows[:12]:
    print('%-8s %-8s   %.3f                    %+.2f            x%.3g' % (ni, no, sd, mn, 10**mn))

print('\nwhite (1,1,1) decoded per output space:')
for no, fo in OUTS.items():
    print('   %-8s %.5f' % (no, float(fo(np.array([0.85391]))[0])))
