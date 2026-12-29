import sys,struct
def f(h): return struct.unpack('<f',struct.pack('<I',int(h,16)))[0]
R=[l.rstrip().split('|') for l in open(sys.argv[1])]
pos=0
for l in open(sys.argv[2]):
    n,v=l[l.index('@')+1:].rstrip().split('|'); v=v.split()
    x=[f(a) for a in v]
    best=None
    for i in range(max(0,pos-90),min(len(R),pos+90)):
        r=R[i][3].split()
        if len(r)!=len(v): continue
        y=[f(a) for a in r]; d=max(abs(a-b) for a,b in zip(x,y))
        if best is None or d<best[0]: best=(d,sum(a!=b for a,b in zip(v,r)),i)
    if best and best[0]<1e-2: at=best[2]; pos=max(pos,at); print(f"{n:16} {R[at][0]:24}{R[at][1]:14} max {best[0]:.1e} differ {best[1]}/{len(v)}")
    else: print(n,"unmatched",best)
