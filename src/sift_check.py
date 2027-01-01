"""Leakage check: SIFT + RANSAC on every image pair, both mirror states (slow, run once).
ua and ub count distinct inlier keypoints; ub near 4 marks a degenerate match."""
import time
import cv2,numpy as np,pandas as pd,data
from multiprocessing import Pool
cv2.setNumThreads(1)
def init():
    global A,B
    im=[data.read_rgb(p) for p in data.list_images(data.load_config()).path]
    f=lambda x:(lambda k,d:(np.float32([q.pt for q in k]),d))(*data.sift_features(x))
    A=[f(x) for x in im];B=[f(x[:,::-1].copy()) for x in im]
def row(i):
    o=[];bf=cv2.BFMatcher();ka,da=A[i]
    if da is None or len(ka)<4:return o
    for j in range(i+1,len(A)):
        for fl,(kb,db) in enumerate((A[j],B[j])):
            if db is None or len(kb)<4:continue
            g=[m[0] for m in bf.knnMatch(da,db,k=2) if len(m)==2 and m[0].distance<.75*m[1].distance]
            if len(g)<12:continue
            cv2.setRNGSeed(0);_,k=cv2.findHomography(ka[[m.queryIdx for m in g]],kb[[m.trainIdx for m in g]],cv2.RANSAC,5.)
            n=0 if k is None else int(k.sum())
            if n>=12:o.append((i,j,fl,n,len({(*map(int,ka[m.queryIdx]),) for m,z in zip(g,k.ravel()) if z}),len({(*map(int,kb[m.trainIdx]),) for m,z in zip(g,k.ravel()) if z})))
    return o
if __name__=="__main__":
    t=time.time();r=[]
    with Pool(10,init) as p:
        for x in p.imap_unordered(row,range(1091),chunksize=4): r+=x
    pd.DataFrame(r,columns=["i","j","flip","inliers","ua","ub"]).to_csv(data.ROOT/"data/sift_all_pairs.csv",index=False);print("done",len(r),time.time()-t)
