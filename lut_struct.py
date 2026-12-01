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
a=np.array(vals)
L=a.reshape(N,N,N,3)          # index = r*N^2+g*N+b
LB=L.transpose(2,1,0,3)       # index = b*N^2+g*N+r

def jac(M,k,h=1):
    J=np.zeros((3,3))
    for c,(dr,dg,db) in enumerate([(1,0,0),(0,1,0),(0,0,1)]):
        hi=M[k+dr*h,k+dg*h,k+db*h]; lo=M[k-dr*h,k-dg*h,k-db*h]
        J[:,c]=(hi-lo)/(2*h/(N-1))
    return J
print('J at 0.5  (cube R-major):'); print(np.round(jac(L,32),3))
print('J at 0.5  (B-major):');     print(np.round(jac(LB,32),3))
print('J at 0.25 (B-major):');     print(np.round(jac(LB,16),3))
print('J at 0.75 (B-major):');     print(np.round(jac(LB,48),3))

k=32
print('\nper-channel check at r=g=b=0.5 (cube reading):')
for dr,dg,db in [(0,0,0),(2,0,0),(0,2,0),(0,0,2),(-2,0,0),(0,-2,0),(0,0,-2)]:
    v=L[k+dr,k+dg,k+db]
    print('  d(%+d,%+d,%+d) -> %s' % (dr,dg,db,np.round(v,5)))

print('\nsample colours, cube reading (in -> out):')
for c in [(1,0,0),(0,1,0),(0,0,1),(0.5,0.5,0),(0.5,0,0.5),(0,0.5,0.5),(0.25,0.25,0.25),(0.75,0.75,0.75),(0.18,0.18,0.18)]:
    idx=[int(round(v*(N-1))) for v in c]
    print('  %-18s -> %s' % (c, np.round(L[idx[0],idx[1],idx[2]],5)))
