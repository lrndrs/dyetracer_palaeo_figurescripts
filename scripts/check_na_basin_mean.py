"""Check: area-weighted surface d18O means over candidate North Atlantic boxes,
published (with waterfix) vs nowaterfix caches, plus grid-cell minima.
The box behind the abstract values (-0.03 to -0.19 permil) is not known yet;
this compares several boxes. Run from repo root in the dyetracer env."""
import xarray as xr, numpy as np, os
base='data/intermediates/dyestuff_modelpaper/'
boxes={'0-70N,80W-20E':(0,70,-80,20),'0-90N,100W-20E':(0,90,-100,20),'20-70N,80W-10E':(20,70,-80,10),'0-65N,80W-0':(0,65,-80,0),'30-80N,70W-30E':(30,80,-70,30),'10-80N,90W-20E':(10,80,-90,20)}
def m(f,b):
    d=xr.open_dataset(f).d18O.isel(depth_1=0)
    lon=((d.longitude+180)%360)-180; d=d.assign_coords(longitude=lon).sortby('longitude')
    s=d.sel(latitude=slice(b[0],b[1]),longitude=slice(b[2],b[3]))
    w=np.cos(np.deg2rad(s.latitude))*xr.ones_like(s)
    w=w.where(np.isfinite(s))
    return float((s*w).sum()/w.sum()), float(d.min())
for name,b in boxes.items():
    out=[]
    for mode in ['cold','zonal','merid']:
        for sc in ['17.8k','18.2k','19.4k','20.7k']:
            f=f'{base}{mode}/{sc}_d18O.nc'
            if os.path.exists(f): out.append((mode,sc,round(m(f,b)[0],3)))
    print(name, [o for o in out if o[0]=='cold'], 'range', min(o[2] for o in out), max(o[2] for o in out))
print('---- ratio nowaterfix/published, and global min')
nw=base+'d18O_nowaterfix/'
for name,b in boxes.items():
    r=[]
    for mode in ['cold','zonal','merid']:
        for sc in ['17.8k','18.2k','19.4k','20.7k']:
            f=f'{base}{mode}/{sc}_d18O.nc'; g=f'{nw}{mode}/{sc}_d18O.nc'
            if os.path.exists(f) and os.path.exists(g): r.append(m(g,b)[0]/m(f,b)[0])
    print(name, 'ratio min %.3f max %.3f'%(min(r),max(r)))
for mode in ['cold','zonal','merid']:
    for sc in ['17.8k','18.2k','19.4k','20.7k']:
        f=f'{base}{mode}/{sc}_d18O.nc'; g=f'{nw}{mode}/{sc}_d18O.nc'
        if os.path.exists(f) and os.path.exists(g): print(mode,sc,'gridmin pub %.2f new %.2f'%(m(f,boxes['0-70N,80W-20E'])[1],m(g,boxes['0-70N,80W-20E'])[1]))
