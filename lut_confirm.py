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
a=np.array(vals); L=a.reshape(N,N,N,3); LB=L.transpose(2,1,0,3)
def jac(M,k,h=1):
    J=np.zeros((3,3))
    for c,(dr,dg,db) in enumerate([(1,0,0),(0,1,0),(0,0,1)]):
        J[:,c]=(M[k+dr*h,k+dg*h,k+db*h]-M[k-dr*h,k-dg*h,k-db*h])/(2*h/(N-1))
    return J
def diag_score(J): return float(np.trace(np.abs(J))/np.abs(J).sum())
for k in (13,26,32,45,52):
    Jr=jac(L,k); Jb=jac(LB,k)
    print('k=%2d (x=%.3f)  diagonality  R-major %.2f   B-major %.2f' % (k,k/(N-1),diag_score(Jr),diag_score(Jb)))
print()
print('R-major J at 0.5:'); print(np.round(jac(L,32),3))
print('B-major J at 0.5:'); print(np.round(jac(LB,32),3))

# monotonicity / stability
ax = [L[i,0,0] for i in range(N)], [L[0,i,0] for i in range(N)], [L[0,0,i] for i in range(N)]
for nm,arr in zip('RGB',ax):
    arr=np.array(arr); own={'R':arr[:,0],'G':arr[:,1],'B':arr[:,2]}[nm]
    print('%s axis own-channel monotone: %s  min step %.5f  max step %.5f' % (nm, bool(np.all(np.diff(own)>=-1e-9)), np.diff(own).min(), np.diff(own).max()))

# best-fit look curve in sRGB space
def srgb_dec(v): return np.where(v<=0.04045,v/12.92,np.power((np.maximum(v,0)+0.055)/1.055,2.4))
def srgb_enc(v): return np.where(v<=0.0031308,v*12.92,1.055*np.power(np.maximum(v,0),1/2.4)-0.055)
i=np.arange(N); x=i/(N-1); y=L[i,i,i][:,0]
m=x>=0.14
g,b=np.polyfit(np.log(srgb_dec(x[m])),np.log(srgb_dec(y[m])),1)
pred=np.clip(np.exp(g*np.log(srgb_dec(x))+b),0,1)
print('\nlook model in sRGB light:  Lout = %.4f * Lin^%.4f' % (np.exp(b), g))
err=np.abs(srgb_enc(pred)-y)
print('  code-domain max err %.4f  mean err %.4f' % (err[m].max(), err[m].mean()))
for k in (8,13,19,26,32,39,45,52,58,64):
    print('   x=%.3f  actual %.4f  model %.4f  diff %+.4f' % (x[k], y[k], srgb_enc(pred)[k], srgb_enc(pred)[k]-y[k]))
