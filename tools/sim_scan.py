import sys, math, cv2, numpy as np
from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from turics.scan import Scanner, fine_aim, wrap180
from turics.color_select import cup_color
W,H,HF,VF=320,240,62.2,48.8
FX=160/math.tan(math.radians(HF/2)); FY=120/math.tan(math.radians(VF/2))
ang=lambda cx,cy:(math.degrees(math.atan((cx-160)/FX)),math.degrees(math.atan((120-cy)/FY)))
WHITE,RED=(225,225,225),(40,40,210)
cups=[(20,-35,WHITE),(95,-8,WHITE),(170,28,RED),(250,-30,WHITE),(320,25,WHITE)]  # (az, el)
rng=np.random.default_rng(0)
def render(pan, tilt=0):
    img=np.full((H,W,3),(80,95,90),np.uint8); dets=[]
    for az,el,col in cups:
        dx=wrap180(az-pan); dy=el-tilt
        if abs(dx)>HF/2-2 or abs(dy)>VF/2-3: continue
        cx=160+FX*math.tan(math.radians(dx)); cy=120-FY*math.tan(math.radians(dy))
        w,h=26,34; x1,y1=int(cx-w/2),int(cy-h/2)
        c=tuple(int(np.clip(v+rng.normal(0,8),0,255)) for v in col)  # lighting noise
        cv2.rectangle(img,(x1,y1),(x1+w,y1+h),c,-1)
        jit=rng.normal(0,1.0,2)
        dets.append({'xyxy':(x1,y1,x1+w,y1+h),'center':(cx+jit[0],cy+jit[1]),'conf':.8,'cls':0})
    return img,dets
TILTS=[-25.0,15.0]
sc=Scanner(); pan=137.0; step=60/30  # 60 deg/s at 30 fps
for ri,tilt in enumerate(TILTS):
    if ri: sc.new_row()
    while True:
        img,d=render(pan,tilt); hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
        for x in d: x['color']=cup_color(hsv,x['xyxy'])
        if sc.update(pan,d,ang,HF/W,tilt)>=365: break
        pan=(pan+step)%360
    print(f'row tilt {tilt:+.0f}: cups so far {len(sc.cups())}')
for c in sc.cups(): print(f"az {c.az:6.1f} el {c.el:+.1f} hits {c.hits}")
t,why=sc.pick(); print('pick', round(t.az,1), why)
# goto with 3 deg motor error, then fine aim
pan,tilt=t.az+3.0,t.el-1.5
for i in range(10):
    img,d=render(pan,tilt); hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
    for x in d: x['color']=cup_color(hsv,x['xyxy'])
    e=fine_aim(d,t.feature,ang)
    print(f"step {i} err {e[0]:+.2f},{e[1]:+.2f}")
    if abs(e[0])<0.7 and abs(e[1])<0.7: print('FIRE at pan',round(pan,2),'tilt',round(tilt,2),'(true az 170, el 28)'); break
    pan+=0.8*e[0]; tilt+=0.8*e[1]
