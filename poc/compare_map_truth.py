#!/usr/bin/env python
"""
DM-only science demo comparison: calibrated MAP `s` vs TRUE `s` at z=0.

Reads RAMSES part_*.out* (Fortran unformatted sequential) particle POSITIONS
from both runs, CIC-deposits to a 128^3 grid -> delta, and reports:
  - P(k) for truth and MAP runs
  - cross-correlation r(k) = <d_t d_m*>/sqrt(P_t P_m)   (phase agreement)
  - transfer ratio sqrt(P_map/P_truth)                  (amplitude / power deficit)

Expectation (honest): MAP = posterior MEAN -> variance deficit (std(s)=0.49 vs
unit). So large-scale (low-k) r(k)~1 and ratio~1 (constrained), small-scale
(high-k) r(k) drops and ratio<1 (suppressed power). This is the Wiener-filter
shrinkage, the reason production constrained ICs add a posterior-covariance
random component (constrained realization) on top of the mean.
"""
import numpy as np, glob, sys

N = 128
BOX = 512.0  # Mpc/h

def read_positions(part_glob):
    """Return (npart,3) positions in [0,1] box units from all part files."""
    xs = []
    for fn in sorted(glob.glob(part_glob)):
        with open(fn, "rb") as f:
            buf = f.read()
        off = 0
        def rec():
            nonlocal off
            n = np.frombuffer(buf, np.int32, 1, off)[0]; off += 4
            data = buf[off:off+n]; off += n
            n2 = np.frombuffer(buf, np.int32, 1, off)[0]; off += 4
            assert n == n2, f"record marker mismatch {n}!={n2} in {fn}"
            return data
        ncpu = np.frombuffer(rec(), np.int32)[0]
        ndim = np.frombuffer(rec(), np.int32)[0]
        npart = np.frombuffer(rec(), np.int32)[0]
        rec()  # localseed
        rec()  # nstar_tot
        rec()  # mstar_tot
        rec()  # mstar_lost
        rec()  # nsink
        pos = np.empty((npart, 3))
        for idim in range(3):
            pos[:, idim] = np.frombuffer(rec(), np.float64, npart)
        xs.append(pos)
    return np.concatenate(xs, axis=0)

def cic(pos):
    """CIC-deposit particles (box units [0,1]) onto N^3 -> overdensity delta."""
    g = pos * N
    i = np.floor(g).astype(int); d = g - i
    rho = np.zeros((N, N, N))
    for dx in (0, 1):
        wx = (d[:,0] if dx else 1-d[:,0])
        ix = (i[:,0]+dx) % N
        for dy in (0, 1):
            wy = (d[:,1] if dy else 1-d[:,1])
            iy = (i[:,1]+dy) % N
            for dz in (0, 1):
                wz = (d[:,2] if dz else 1-d[:,2])
                iz = (i[:,2]+dz) % N
                np.add.at(rho, (ix, iy, iz), wx*wy*wz)
    delta = rho / rho.mean() - 1.0
    return delta

def spectra(dt, dm):
    kf = 2*np.pi/BOX
    ft = np.fft.rfftn(dt); fm = np.fft.rfftn(dm)
    kx = np.fft.fftfreq(N, d=1.0/N); kz = np.fft.rfftfreq(N, d=1.0/N)*N
    KX,KY,KZ = np.meshgrid(kx,kx,kz, indexing='ij')
    kmag = np.sqrt(KX**2+KY**2+KZ**2)*kf
    Pt = (ft*ft.conj()).real; Pm = (fm*fm.conj()).real
    Cx = (ft*fm.conj()).real
    kbins = np.arange(1, N//2+1)*kf
    edges = np.concatenate([[0.5*kf],(kbins[:-1]+kbins[1:])/2,[kbins[-1]+0.5*kf]])
    idx = np.digitize(kmag.ravel(), edges)-1
    out=[]
    for b in range(len(kbins)):
        m = idx==b
        if m.sum()==0: continue
        pt=Pt.ravel()[m].mean(); pm=Pm.ravel()[m].mean(); cx=Cx.ravel()[m].mean()
        r = cx/np.sqrt(pt*pm) if pt>0 and pm>0 else np.nan
        out.append((kbins[b], pt, pm, r, np.sqrt(pm/pt) if pt>0 else np.nan))
    return np.array(out)

if __name__ == "__main__":
    tdir = "/home/kjhan/BACKUP/CIRCLE/poc/musicrun/output_00002"
    mdir = "/home/kjhan/BACKUP/CIRCLE/poc/musicrun_map/output_00002"
    print("reading truth...", flush=True)
    pt = read_positions(tdir+"/part_00002.out*")
    print("reading MAP...", flush=True)
    pm = read_positions(mdir+"/part_00002.out*")
    print(f"npart truth={len(pt)}  map={len(pm)}")
    dt = cic(pt); dm = cic(pm)
    print(f"std(delta) truth={dt.std():.3f}  map={dm.std():.3f}")
    sp = spectra(dt, dm)
    print(f"\n{'k[h/Mpc]':>9} {'P_truth':>11} {'P_map':>11} {'r(k)':>7} {'sqrt(Pm/Pt)':>12}")
    for k,ptk,pmk,r,ratio in sp:
        print(f"{k:9.4f} {ptk:11.3e} {pmk:11.3e} {r:7.3f} {ratio:12.3f}")
    # band summaries
    kk = sp[:,0]
    for lo,hi,lbl in [(0,0.1,"large (k<0.1)"),(0.1,0.4,"mid (0.1-0.4)"),(0.4,1.0,"small (0.4-1.0)")]:
        m=(kk>=lo)&(kk<hi)
        if m.sum():
            print(f"  {lbl:18s} <r>={np.nanmean(sp[m,3]):.3f}  <sqrt(Pm/Pt)>={np.nanmean(sp[m,4]):.3f}  (n={m.sum()})")
    np.savez("/home/kjhan/BACKUP/CIRCLE/poc/map_vs_truth_z0.npz",
             k=sp[:,0], P_truth=sp[:,1], P_map=sp[:,2], r=sp[:,3], ratio=sp[:,4],
             std_delta_truth=dt.std(), std_delta_map=dm.std())
    print("\nsaved map_vs_truth_z0.npz")
