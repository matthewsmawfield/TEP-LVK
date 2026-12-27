"""Prospective tests use the same private-parameter grids for both hypotheses."""
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.signal import fftconvolve
from scipy.special import i0,i1,k0,k1,logsumexp
from scipy.stats import qmc
from scripts.steps import step_09n_mass_population as c

def hosts(count=16,screen=1.,disk=True):
    # Paper 6 Step 14 mass-size ensemble. Preserve within-disk dispersion.
    rng=np.random.default_rng(42)
    m=rng.normal(10.45,.35,50000)
    r=3.6*10**(.32*(m-10.45))*np.exp(rng.normal(0,.12,len(m)))*3.08567758e19
    g=6.6743e-11*10**m*1.98847e30/r**2
    if disk:
        x=np.linspace(.05,12,200)
        y=x/2
        w=x*np.exp(-x)
        w[[0,-1]]*=.5
        radial=2*y*(i0(y)*k0(y)-i1(y)*k1(y))
        # Inverse CDF quadrature using a stratified radial draw for each host.
        g*=1.67834699**2*radial[np.searchsorted(np.cumsum(w/w.sum()),rng.permutation((np.arange(len(m))+.5)/len(m)))]
    u=np.sqrt(1+4*1.20e-10/g)
    eps=(u-1)/(u+1)/screen
    return np.array([s.mean() for s in np.array_split(np.sort(eps),count)])

def clock(step=.002,zmax=20):
    # chi=c integral dz/H. d tau=A d chi/c, A=1/(1+z).
    z=np.linspace(0,zmax,30001)
    hubble=np.sqrt(c.OM_CAT*(1+z)**3+1-c.OM_CAT)
    time=cumulative_trapezoid(977.79222168/c.H0_CAT/hubble/(1+z),z,initial=0)
    t=np.arange(0,time[-1],step)
    return t,np.interp(t,time[-1]-time[::-1],z[::-1])

TILTS = [-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0]

def rates(step=.002,tilt=0.,minimum=.05):
    t,z=clock(step)
    y=1+z
    birth=.015*y**2.7/(1+(y/2.9)**5.6)*y**tilt
    # Exact log-uniform probability per delay cell, zero before onset.
    def delayed(v,lo,hi):
        edges=np.clip(np.arange(len(t)+1)*step-step/2,lo,hi)
        p=np.diff(np.log(edges))/np.log(hi/lo)
        return np.maximum(0,fftconvolve(v,p)[:len(t)])
    one=delayed(birth,minimum,10)
    two=delayed(one,.1,5)
    return z[::-1],one[::-1],two[::-1]

def coordinates(distance,mode):
    # Native rate relative to the reference source-time distance measure.
    zl=np.interp(distance,c._DL_GRID,c._Z_GRID)
    if mode.startswith('GR'):return zl,np.ones_like(zl)
    zt=np.interp(distance,c._DGW_GRID,c._Z_GRID,right=np.inf)
    dlprime=np.interp(zl,c._Z_GRID,np.gradient(c._DL_GRID,c._Z_GRID))
    # (chi^2 dchi/dD)/(1+z) with chi_T=D and chi_GR=D/(1+zl).
    return zt,(1+zl)**4*dlprime/((1+zt)*(dlprime-distance/(1+zl)))

def shapes(m,kind):
    # Density in linear intrinsic secondary mass. Each component has unit integral.
    widths=m*np.log(m[1]/m[0])
    def norm(p):return p/np.sum(p*widths,axis=-1,keepdims=True)
    a,b=np.meshgrid(np.linspace(0,4,9),np.geomspace(5,500,9))
    pl=norm(m**(-a.reshape(-1,1))*np.exp(-m/b.reshape(-1,1)))
    def bump(center,width):return norm(np.exp(-.5*(np.log(m/center)/width)**2)/m)
    if kind=='taper':return pl
    if kind=='peaks':
        return np.concatenate([(1-x-y)*pl+x*bump(lo,.17)+y*bump(hi,.22)
             for lo in (8,12) for hi in (25,40,65) for x in (0,.2) for y in (0,.15,.35)])
    if kind=='flex':
        # Positive piecewise linear perturbations of the log density.
        knots=np.log([5,9,16,30,55,100,200,1000])
        draws=qmc.Sobol(10,scramble=True,seed=2612).random_base2(11)
        basis=np.array([np.interp(np.log(m),knots,v) for v in np.eye(len(knots))])
        return norm(m**(-4*draws[:,0,None])*np.exp(-m/(5*100**draws[:,1,None])+(draws[:,2:]*4-2)@basis))
    raise KeyError(kind)

def response(mode,channel,host,spin,tilt,minimum,ds,ix,d,m,q,base,s1,s2,bins=800,delay_step=.002):
    z,volume=coordinates(d,mode)
    zr,r1,r2=rates(delay_step,tilt,minimum)
    rate=np.interp(z,zr,r1 if channel==1 else r2,right=0.)
    if mode.startswith('GR'):
        eps=[0.]
        power=-1-float(mode[2:])
    else:
        eps=host if channel==1 else [.08]
    # PE prior ratios for spin magnitudes, retaining isotropic angles.
    weights=base*volume*rate*q
    if spin:
        natal=lambda a: 12*(1-a/.99)**2*(a/.99)
        rem=lambda a: np.exp(-.5*((a-.68)/.10)**2)*.99/(np.sqrt(2*np.pi)*.10*.9990323968)
        weights*=natal(s2)*(natal(s1) if channel==1 else rem(s1))
    valid=(weights>0)&np.isfinite(z)&(m>0)
    z,m,weights,ix=[v[valid] for v in (z,m,weights,ix)]
    grid=np.geomspace(5,1000,bins+1)
    hist=np.zeros((int(ds)+1,bins))
    for e in eps:
        j=(1+z)**(power if mode.startswith('GR') else 1-3*e)
        u=m*j
        mask=(u>=5)&(u<1000)
        idx=ix[mask]*bins+np.searchsorted(grid[1:],u[mask],side='right')
        hist+=np.bincount(idx,weights=(weights*j)[mask],minlength=hist.size).reshape(hist.shape)/len(eps)
    return hist

def evidence(totals):
    if np.any(totals[-1]<=0): raise ValueError('empty selection')
    with np.errstate(divide='ignore'):
        per=np.log(totals[:-1])-np.log(totals[-1])
    joint=per.sum(axis=0)
    if not np.isfinite(joint).any():raise ValueError('empty posterior')
    # Prefix and suffix sums avoid subtracting infinities for unsupported grid cells.
    zero=np.zeros_like(per[:1])
    omit=np.vstack([zero,np.cumsum(per[:-1],axis=0)])+np.vstack([np.cumsum(per[:0:-1],axis=0)[::-1],zero])
    loo=logsumexp(joint)-logsumexp(omit,axis=1)
    return dict(logZ=float(logsumexp(joint)-np.log(len(joint))),loo=float(loo.sum()),pointwise=loo.tolist(),peak=int(joint.argmax()))
