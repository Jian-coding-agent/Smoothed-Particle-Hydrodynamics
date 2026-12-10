#!/usr/bin/env python3
"""Truncation test of the multi-phase model (MULTIPHASE-2026-12-08.md section 3.6).

On a Wendland C2 lattice (h = 1.5 dx), with Gaussian disorder of eps*dx:
  - the interior SurF = sum V gradW.r (-3 when full) and its least negative tail;
  - a half-space with an open surface: per depth row, the largest truncation
    error |E| that each test leaves unflagged.  "own<s" flags a particle whose
    own |SurF| is below s; "nbr" also flags it when any fluid neighbour has
    |SurF| < 2.5 (the model's test).
No arguments; numpy only."""
import numpy as np
HS=0.005; h=1.5*HS; dx=0.005; V=dx**3
C5=-5*42.0/(256*h**4*np.pi)
def dW(r):
    q=r/h; return np.where(q<2, C5*q*(2-q)**3, 0.0)
n=9
g=np.arange(-n,n+1)*dx
X,Y,Z=np.meshgrid(g,g,g,indexing='ij')
L=np.stack([X.ravel(),Y.ravel(),Z.ravel()],1)
def stats(i, Q):
    d=Q[i]-Q; rr=np.linalg.norm(d,axis=1); m=(rr>1e-12)&(rr<2*h)
    d=d[m]; rr=rr[m]; gk=dW(rr)/rr
    return (V*gk*rr**2).sum(), (V*gk[:,None]*d).sum(0), np.nonzero(m)[0]
rng=np.random.default_rng(2)
print("interior, least negative SurF (the misclassification tail)")
for eps in [0.05,0.1,0.2,0.3]:
    Ss=[]
    for t in range(400):
        Q=L+rng.normal(0,eps*dx,L.shape)
        i=len(L)//2
        Ss.append(stats(i,Q)[0])
    Ss=np.array(Ss)
    print("  disorder %.2f dx: SurF max %.3f  p99.9 %.3f  mean %.3f"%(eps,Ss.max(),np.quantile(Ss,0.999),Ss.mean()))
print("open boundary (nodes z<=0 kept), disorder eps; per depth row: worst unflagged |E_trunc|")
for eps in [0.0,0.05,0.1,0.2]:
    worst={}
    for t in range(6):
        Q=L+rng.normal(0,eps*dx,L.shape)
        keep=L[:,2]<=1e-9
        idx=np.nonzero(keep)[0]
        Qk=Q[keep]
        # SurF of every kept particle (central region only matters)
        sur=np.zeros(len(Qk)); E=np.zeros((len(Qk),3)); nb=[None]*len(Qk)
        cen=np.nonzero((np.abs(L[idx,0])<=4*dx)&(np.abs(L[idx,1])<=4*dx)&(L[idx,2]>=-6*dx))[0]
        # need SurF of neighbours of the central set too
        need=set(cen.tolist())
        for c in cen:
            _,_,m=stats(c,Qk); need.update(m.tolist())
        for c in need:
            s,e,m=stats(c,Qk); sur[c]=s; E[c]=e; nb[c]=m
        for c in cen:
            # full-lattice E for the same particle (upper half present)
            j=idx[c]
            _,ef,_=stats(j,Q)
            et=np.linalg.norm(E[c]-ef)
            own=abs(sur[c])<2.5
            nbf=any(abs(sur[q])<2.5 for q in nb[c] if q in need and sur[q]!=0)
            dep=int(round(-L[j,2]/dx))
            for thr in [2.5,2.9,2.95]:
                fl=abs(sur[c])<thr
                key=('own<%.2f'%thr,dep)
                if not fl: worst[key]=max(worst.get(key,0),et)
            if not (own or nbf): worst[('nbr',dep)]=max(worst.get(('nbr',dep),0),et)
    print(" eps %.2f:"%eps)
    for crit in ['own<2.50','own<2.90','own<2.95','nbr']:
        row=[(d,worst.get((crit,d),0.0)) for d in range(0,7)]
        print("   %-9s"%crit+" ".join("d%d:%6.2f"%(d,w) for d,w in row))
