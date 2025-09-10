import glob, math
bad=[]
for p in glob.glob(r"..\\data\\baseline\\**\\labels\\*.txt", recursive=True):
    for i,l in enumerate(open(p),1):
        t=l.split();
        if len(t)!=5: bad.append((p,i,"cols",l.strip())); continue
        try: c,x,y,w,h=map(float,t)
        except: bad.append((p,i,"parse",l.strip())); continue
        if any(map(math.isnan,[x,y,w,h])) or not(0<=x<=1) or not(0<=y<=1) or not(0<w<=1) or not(0<h<=1):
            bad.append((p,i,f"vals={x,y,w,h}"))
print("OK" if not bad else f"Bad labels (showing first 20):\n{bad[:20]}")