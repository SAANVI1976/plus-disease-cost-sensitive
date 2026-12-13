"""Automatic vessel features for one fundus image (FARFUM-RoP or Ostrava).

feats(path) returns a dict of measurements. The models use the 18 listed in config.VESSEL;
the remaining values (fov_frac, green_contrast, brightness, mean_B/G/R, sharpness) are
image-quality measures that are computed but not used by any model.
"""
import numpy as np, cv2
from skimage.filters import frangi
from skimage.morphology import skeletonize, remove_small_objects
from scipy import ndimage as ndi
OFFS = [(0,1,1.0),(1,0,1.0),(1,1,2**.5),(1,-1,2**.5)]
def feats(path):
    bgr = cv2.imread(path); h,w = bgr.shape[:2]; s = 640/max(h,w)
    bgr = cv2.resize(bgr,(int(w*s),int(h*s)),interpolation=cv2.INTER_AREA)
    fov = (bgr.max(axis=2)>20).astype(np.uint8)
    fov = cv2.erode(fov,np.ones((15,15),np.uint8)).astype(bool)
    G = bgr[:,:,1]; cl = cv2.createCLAHE(2.0,(8,8)).apply(G)
    v = frangi(cl.astype(float)/255, sigmas=[1,1.5,2,3,4], black_ridges=True); v[~fov]=0
    thr = np.percentile(v[fov],88); m = remove_small_objects((v>thr)&fov, max_size=60)
    sk = skeletonize(m); dt = ndi.distance_transform_edt(m)
    k = np.ones((3,3)); k[1,1]=0
    nb = ndi.convolve(sk.astype(int), k, mode="constant")*sk
    junc = sk & (nb>2)
    seg = sk & ~ndi.binary_dilation(junc, np.ones((3,3)))
    L, n = ndi.label(seg, np.ones((3,3)))
    F = {}; A = fov.sum()
    F["fov_frac"]=fov.mean(); F["vessel_frac"]=m[fov].mean(); F["skel_density"]=sk.sum()/A
    F["branch_density"]=junc.sum()/max(sk.sum(),1)
    wd = 2*dt[sk]
    for q in [50,75,90,98]: F[f"width_p{q}"]=np.percentile(wd,q) if wd.size else 0
    F["width_mean"]=wd.mean() if wd.size else 0
    F["vesselness_mean"]=v[fov].mean(); F["vesselness_skel"]=v[sk].mean() if sk.any() else 0
    F["green_contrast"]=cl[fov].std(); F["brightness"]=G[fov].mean()
    for i,c in enumerate("BGR"): F[f"mean_{c}"]=bgr[:,:,i][fov].mean()
    F["sharpness"]=cv2.Laplacian(cl,cv2.CV_64F)[fov].var()
    tort=[]; lens=[]; wseg=[]
    if n:
        H,W = L.shape; arc = np.zeros(n+1)
        for dy,dx,d in OFFS:
            if dx>=0: a = L[0:H-dy, 0:W-dx]; b = L[dy:H, dx:W]
            else: a = L[0:H-dy, -dx:W]; b = L[dy:H, 0:W+dx]
            same = (a>0)&(a==b); arc += np.bincount(a[same], minlength=n+1)*d
        nbs = ndi.convolve((L>0).astype(int), k, mode="constant")
        ep = (L>0)&(nbs==1)
        ys,xs = np.nonzero(ep); ls = L[ys,xs]
        o = np.argsort(ls, kind="stable"); ls,ys,xs = ls[o],ys[o],xs[o]
        u, st, cnt = np.unique(ls, return_index=True, return_counts=True)
        wsum = np.bincount(L[L>0], weights=2*dt[L>0], minlength=n+1); npx = np.bincount(L[L>0], minlength=n+1)
        for lab_,s0,c in zip(u,st,cnt):
            if c!=2 or arc[lab_]<20: continue
            ch = np.hypot(ys[s0]-ys[s0+1], xs[s0]-xs[s0+1])
            if ch<5: continue
            tort.append(arc[lab_]/ch); lens.append(arc[lab_]); wseg.append(wsum[lab_]/npx[lab_])
    tort=np.array(tort); lens=np.array(lens); wseg=np.array(wseg)
    F["n_segments"]=len(tort)
    if len(tort):
        F["tort_mean"]=tort.mean(); F["tort_median"]=np.median(tort); F["tort_p90"]=np.percentile(tort,90)
        F["tort_lenweighted"]=(tort*lens).sum()/lens.sum()
        top = np.argsort(lens)[-10:]
        F["tort_top10"]=tort[top].mean(); F["width_top10"]=wseg[top].mean(); F["seglen_mean"]=lens.mean()
    else:
        for kk in ["tort_mean","tort_median","tort_p90","tort_lenweighted","tort_top10","width_top10","seglen_mean"]: F[kk]=np.nan
    return F
