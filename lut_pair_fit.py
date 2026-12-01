import numpy as np
path = r"C:\converter-project\halide-onnx-lib\iq129-enhanced3.cube"
N=None; vals=[]
for ln in open(path,'r',errors='replace'):
    s=ln.strip()
    if not s or s[0]=='#': continue
    up=s.upper()
    if up.startswith('LUT_3D_SIZE'): N=int(s.split()[1]); continue
    if up.startswith(('TITLE','LUT_1D','DOMAIN_')): continue
    p=s.split()
    if len(p)==3: vals.append([float(p[0]),float(p[1]),float(p[2])])
a=np.array(vals); L=a.reshape(N,N,N,3)
i=np.arange(N); x=i/(N-1); y=L[i,i,i][:,0]

m1=0.1593017578125; m2=78.84375; c1=0.8359375; c2=18.8515625; c3=18.6875
def pq_dec(n):
    n=np.clip(n,0,1); p=np.power(n,1/m2)
    return np.power(np.maximum(p-c1,0)/(c2-c3*p),1/m1)   # 0..1 == 0..10000 nits
def srgb_dec(v): return np.where(v<=0.04045,v/12.92,np.power((np.maximum(v,0)+0.055)/1.055,2.4))
def hlg_dec(E):
    aa,bb,cc=0.17883277,0.28466892,0.55991073; E=np.clip(E,0,1)
    return np.where(E<=0.5,E*E/3.0,(np.exp((E-cc)/aa)+bb)/12.0)
def logc_dec(v):
    cut,aa,bb,cc,dd,ee,ff=0.010591,5.555556,0.052272,0.247190,0.385537,5.367655,0.092809
    v=np.asarray(v,float)
    return np.where(v>ee*cut+ff,(np.power(10,(v-dd)/cc)-bb)/aa,(v-ff)/ee)
def acescct_dec(v):
    v=np.asarray(v,float)
    return np.where(v<=0.155251141552511,(v-0.0729055341958355)/10.5402377416545,np.power(2,v*17.52-9.72))

SP = {
 'linear': lambda v: np.clip(v,0,None),
 'g1.8': lambda v: np.power(np.clip(v,0,None),1.8),
 'g2.0': lambda v: np.power(np.clip(v,0,None),2.0),
 'g2.2': lambda v: np.power(np.clip(v,0,None),2.2),
 'g2.4': lambda v: np.power(np.clip(v,0,None),2.4),
 'sRGB': srgb_dec,
 'PQ': pq_dec,
 'HLG': hlg_dec,
 'LogC3': logc_dec,
 'ACEScct': acescct_dec,
}
sel=(x>=0.14)
rows=[]
for ni,fi in SP.items():
    X=fi(x); 
    for no,fo in SP.items():
        Y=fo(y)
        ok=sel&(X>1e-7)&(Y>1e-12)
        if ok.sum()<40: continue
        lx=np.log(X[ok]); ly=np.log(Y[ok])
        g,b=np.polyfit(lx,ly,1)
        res=ly-(g*lx+b)
        rows.append((np.sqrt(np.mean(res**2)), g, np.exp(b), ni, no))
rows.sort()
print('%-8s %-8s  log10-RMS   exponent   A' % ('in','out'))
for r,g,A,ni,no in rows[:14]:
    print('%-8s %-8s   %.4f      %.3f    %.4g' % (ni,no,r/np.log(10),g,A))
print('\ninput-space black levels (value of x where curve first leaves 0):')
k0=np.argmax(y>0); print('  first nonzero grid x = %.4f' % x[k0])
for ni,fi in SP.items():
    print('   %-8s decode(0.109)=%.4g  decode(0.125)=%.4g' % (ni, float(fi(np.array([0.109]))[0]), float(fi(np.array([0.125]))[0])))
