"""Offline ACT 200k review, using saved control and telemetry; no policy calls."""
import os
os.environ.setdefault('MUJOCO_GL','egl')
import sys,json,time,math
from pathlib import Path
from dataclasses import dataclass
from functools import lru_cache
from contextlib import ExitStack
import numpy as np
import mujoco as mj
import av
from PIL import Image, ImageDraw
from telepix.phase2.video import camera,render
from telepix.phase2.views import text,font
from telepix.phase2.recorder import create,load
from tools.phase2_review_samples import sample

EVAL=Path("outputs/phase2/cp4/act200k/eval")
RAW=Path("outputs/phase2/cp3/v1/raw")
WORK=Path("outputs/phase2/cp4/review_work")
OUT=Path("results/phase2/cp4/review")
OUT.mkdir(exist_ok=True,parents=True)
W,H=1600,900
PW,PH=750,398
INK,GRAY,GREEN,RED,BLUE,ORANGE,PAPER,LINE,WHITE='#102a40','#4b6576','#007862','#b24323','#285fad','#c07113','#f2f6f8','#cfdee5','#ffffff'
FPS=20
@dataclass
class Story:
 name:str
 title:str
 left:str
 right:str
 ids:tuple
 sync:str
 clock:tuple
 plot:str
 camera:str
 notes:list
 headline:str
 explain:str
 poster:int

S={
1:Story('01-transfer','기판을 든 뒤, 왜 제자리에서 멈췄을까','IK 전문가','ACT 200K',('e04_01','t04_01'),'동일한 시작 위치  ·  같은 시각',(300,(18000,50)),'transport','wide',[
(300,'두 실행 모두 같은 위치에서 출발한다. 청록색 기판을 들어 오른쪽 프레임 위에 놓는 작업이다.'),
(3700,'기판이 실제로 움직이는지 확인한다. 양쪽 모두 50 mm 이상 들어 올리고 1초 동안 유지한다.'),
(5700,'오른쪽은 5.728초에 수평 변위 5 mm를 넘지만, 프레임으로 이동하지 못한다.'),
(9300,'왼쪽은 프레임까지 이동해 안착을 시작한다. 오른쪽은 양쪽 패드에 계속 힘이 걸려 있다.'),
(13500,'전문가는 정밀 조립을 마쳤다. 오른쪽은 제한 시간 18초까지 기판을 들고 있다.')],
'상승 유지 이후에 운반을 시작하는 동작을 따로 점검한다.',
'ACT의 기판 수평 변위는 최대 6.35 mm다. 6.300초의 관측에서 파지를 유지한 채 목표 방향으로 움직일 수 있는지 확인한다.',8500),
2:Story('02-approach','기판에 닿기 전에 손가락이 닫힌다','IK 전문가','ACT 200K',('e12_00','t12_00'),'동일한 시작 위치  ·  같은 시각',(1000,(1800,25),(3800,10),(5500,25)),'z','medium',[
(1000,'고정 위치 학습에 사용한 기판이다. 같은 시각에 그리퍼의 높이와 패드 사이 간격을 비교한다.'),
(1800,'오른쪽은 기판까지 거리가 남아 있는 상태에서 그리퍼가 닫히기 시작한다.'),
(2600,'왼쪽은 기판 양옆으로 하강한다. 오른쪽 그리퍼 기준점의 최저 위치는 기판 중심 위 41.65 mm다.'),
(3850,'전문가는 좌우 패드에 하중이 걸린 뒤 들어 올린다. ACT는 전체 18초 동안 기판에 닿지 않았다.')],
'파지 명령을 내리기 전에 하강을 마칠 수 있도록 교정하는 후보',
'같은 시작점에서 그리퍼가 닫히기 시작하는 시점과 높이를 함께 본다. 영상은 5.50초까지 발췌했다.',3350),
3:Story('03-collision','같은 충돌이라도 필요한 보정 방향은 반대다','ACT 200K  ·  왼쪽 패드','ACT 200K  ·  오른쪽 패드',('t24_00','t15_00'),'충돌 시점 기준',( -750,(-250,5),(0,2)),'x','collision',[
(-750,'두 배치의 충돌 순간을 맞췄다. X 편차는 그리퍼 중심에서 기판 중심을 뺀 값이다.'),
(-410,'좌우 패드가 기판의 양옆을 지나갈 수 있는지 본다. 양쪽 모두 손가락을 거의 최대로 벌린 상태다.'),
(-180,'왼쪽 실행은 그리퍼가 +X로, 오른쪽 실행은 −X로 치우쳐 있다. 두 사례의 충돌 방향을 구분한다.'),
(0,'왼쪽 패드와 오른쪽 패드가 각각 기판 윗면을 건드려 시뮬레이션이 종료됐다.')],
'같은 하강 구간에서 X축 양쪽 편차를 짝지어 비교한다.',
'충돌 이전 관측에서 보정 방향을 구분할 수 있는지 먼저 확인한다. 이미 충돌한 상태는 복구 시작점에서 제외한다.',0),
4:Story('04-contact','두 패드에 힘이 걸려도 파지가 성립하지 않은 사례','ACT 200K  ·  파지 판정 미달','ACT 200K  ·  파지 후 상승',('t04_00','t04_01'),'시작점 거리 1.42 mm  ·  같은 시각',(2800,(3500,10),(4100,3),(4900,10)),'support','contact',[
(2800,'시작 위치가 1.42 mm 떨어진 두 사례다. 패드와 받침대가 기판에 가하는 힘을 비교한다.'),
(3500,'판정 조건은 기판이 받침대에 닿은 상태에서 양쪽 패드에 100 ms 연속으로 힘이 걸리는 것이다.'),
(3830,'오른쪽은 3.830초에 파지 판정을 통과한다. 왼쪽은 패드 하중이 유지돼도 받침대의 하중이 끊긴다.'),
(4069,'왼쪽은 파지 판정 전 상승이 0.1 mm를 초과해 종료됐다. 오른쪽은 50 mm 상승까지 이어진다.')],
'그리퍼를 닫는 동안 기판이 받침대에서 너무 일찍 뜨는지 본다.',
'정지 시간을 늘리기 전에 패드 하중과 기판 지지 상태를 함께 점검한다. 그래프는 접촉력이며 판정에는 접촉 여부도 쓰인다.',3995),
5:Story('05-load-loss','들어 올린 지 352 ms 뒤 한쪽 하중이 사라진다','IK 전문가','ACT 200K',('e23_00','t23_00'),'동일한 시작 위치  ·  이탈 시점 기준',(-400,(-100,5),(352,2)),'force','macro',[
(-400,'기판이 받침대에서 처음 떨어지는 순간을 0으로 맞췄다. 아래 그래프는 양쪽 패드 중 더 작은 접촉력이다.'),
(-100,'받침대에서 떨어지기 직전부터 두 실행의 그리퍼 닫힘 명령과 접촉력을 비교한다.'),
(0,'양쪽 모두 파지에 성공했다. 오른쪽은 상승 중 패드에 걸리는 힘이 줄어든다.'),
(230,'오른쪽은 결국 한쪽 접촉력을 잃는다. 아직 기판이 들려 있을 때 어떤 관측으로 이상을 알 수 있을지 본다.')],
'이미 떨어뜨린 상태보다 하중이 감소하기 시작한 구간을 먼저 본다.',
'ACT는 이탈 352 ms 뒤 종료됐다. 표시된 힘은 분석용이다. 실제 정책은 두 카메라 영상과 관절각, 그리퍼 내폭만 관측한다.',300),
6:Story('06-separation','4 ms 만의 재접촉과 200 ms 뒤의 파지 상실','ACT 200K  ·  받침대 재접촉','ACT 200K  ·  한쪽 하중 상실',('v19_00','v22_00'),'검증 전용  ·  이탈 시점 기준',(-120,(200,1)),'height','macro',[
(-120,'두 검증 위치의 받침대 이탈 순간을 맞췄다. 화면 한 프레임이 물리 시뮬레이션 1 ms다.'),
(0,'왼쪽은 4 ms 만에 다시 받침대에 닿는다. 오른쪽은 계속 상승한다.'),
(30,'왼쪽의 마지막 장면을 고정했다. 오른쪽은 양쪽 패드에 걸리는 힘이 점점 줄어든다.'),
(160,'오른쪽도 50 mm까지 상승하지 못한다. 10.47 mm까지 올라간 뒤 한쪽 패드의 하중이 사라진다.')],
'이탈 후 4 ms는 다음 제어 명령을 보낼 수 있는 50 ms보다 짧다.',
'이런 실패를 줄이려면 들어 올리기 전에 알아차려야 한다. 검증 위치 두 곳의 원본과 파생 장면은 학습에 사용하지 않는다.',150),
7:Story('07-checkpoints','전체 파지율이 올라도 같은 위치에서 다시 실패한다','ACT 151,325회','ACT 200,000회',('p13_00','v13_00'),'검증 전용  ·  동일한 시작 위치와 시각',(1200,(2200,25),(4100,10),(4240,2),(4260,1),(4300,2),(6000,25)),'z','medium',[
(1200,'같은 검증 위치에서 두 체크포인트를 비교한다. 어느 시점에 하강 동작이 달라지는지 본다.'),
(2600,'왼쪽 모델은 기판까지 내려간다. 오른쪽 모델은 이 위치에서 18초 동안 접촉하지 못했다.'),
(4100,'왼쪽은 4.251초에 파지한다. 4.253초에 받침대에서 떨어지고 1 ms 뒤 다시 닿는다.'),
(4300,'왼쪽은 4.254초에 종료됐다. 오른쪽은 6초까지 발췌했다. 두 모델 모두 조립에는 실패했다.')],
'개선과 퇴행을 같은 위치에서 함께 평가한다.',
'전체 검증 파지는 1건에서 6건으로 늘었지만 이 위치에서는 사라졌다. 복구 학습 후에도 같은 위치별 변화를 비교한다.',3960),
9:Story('09-empty-hand','빈손은 목표에 가고, 기판을 든 손은 제자리에 남는다','ACT 200K  ·  접촉 없음','ACT 200K  ·  파지 유지',('t20_01','t04_01'),'서로 다른 학습 위치  ·  같은 시각',(300,(6100,50),(8000,25),(11000,50),(18000,100)),'empty','wide',[
(300,'하늘색 기판과 그리퍼를 따로 추적한다. 숫자는 각각의 중심에서 목표 조립 위치까지 남은 수평 거리다.'),
(3100,'왼쪽은 기판과 접촉하지 않고 움직인다. 오른쪽은 기판을 쥐고 50 mm 이상 들어 올린다.'),
(6200,'왼쪽 그리퍼가 목표에 도달해도 기판은 출발점에 남는다. 기판을 든 오른쪽 그리퍼는 출발점 근처에 있다.'),
(8000,'왼쪽은 다시 출발점 쪽으로 돌아온다. 기판이 함께 이동했는지와 그리퍼가 움직였는지를 구분한다.')],
'손의 위치만으로 운반 성공을 판단할 수 없다.',
'왼쪽의 목표까지 수평 거리는 7.475초에 0.29 mm다. 이때 기판은 목표에서 231.24 mm 떨어져 있다.',7475)
}

def folder(key):
 part=('val_' if key[0] in 'vp' else 'train_')+key[1:]
 if key[0]=='e':return RAW/part
 return EVAL/('151325' if key[0]=='p' else '200000')/('val20' if key[0] in 'vp' else 'train50')/'raw'/('act_'+part)
def schedule(st):
 first,*pieces=st.clock
 for end,dt in pieces:
  for i in range(first,end,dt):yield i,dt
  first=end
 yield end,0
class Run:
 def __init__(self,key,st):
  self.key=key
  self.folder=folder(key)
  self.r,self.z=load(self.folder)
  self.id=self.r['placement_id']
  self.end=self.r['elapsed_ms']
  self.events=self.r['events_ms']
  self.tele=self.z['telemetry']
  assert self.tele.shape[0]==self.end
  self.base=self.end if st.plot=='x' else self.events['liftoff'] if st.plot in ('force','height') else 0
  self.times=[self.tick(t) for t,_ in schedule(st)]
  self.window=(self.times[0],st.clock[-1][0]+self.base)
 def tick(self,rel):return min(self.base+rel,self.end)
 def applied(self,t):return self.z["action"][int(np.searchsorted(self.z["ms"],t,side="left"))-1,6]
 def cam(self,mode):
  pcb=self.tele[299,12:15]*.001
  if mode=='wide':return camera([.6,0,.106],.481,151,-32)
  if mode=='medium':return camera(pcb+[.0,.005,.043],.267,105,-17)
  if mode=='collision':return camera(pcb+[.0,.0,.014],.146,90,-9)
  if mode=='contact':return camera(pcb+[.0,.0,.015],.159,101,-12)
  return camera(pcb+[.0,.0,.008],.143,91,-7)
 def cache(self,st):
  return WORK/f"{st.name}-{self.key}.npy"
 def prep(self,st):
  poses=sample(self.folder,self.times)
  sim=create(self.r);d=sim.data
  sim.model.vis.headlight.ambient[:]=[.58,.58,.58]
  sim.model.vis.headlight.diffuse[:]=[.65,.65,.65]
  cam=self.cam(st.camera)
  tmp=WORK/(self.cache(st).name+'.tmp')
  imgs=np.lib.format.open_memmap(tmp,mode="w+",dtype=np.uint8,shape=(len(poses),PH,PW,3))
  with mj.Renderer(sim.model,PH,PW) as ren:
   for i,(t,q) in enumerate(poses.items()):
    d.qpos[:]=q;d.time=t/1000;mj.mj_fwdPosition(sim.model,d)
    ren.update_scene(d,camera=cam)
    imgs[i]=ren.render()
  imgs.flush();del imgs
  tmp.replace(self.cache(st))
  print('replayed',st.name,self.key,len(poses),flush=True)
def prep(n):
 for key in S[n].ids:Run(key,S[n]).prep(S[n])

def metrics(r,t,mode):
 a=r.tele[t-1];x,y,z=a[9:12]-a[12:15]
 grip=('좌우 패드',f"{a[2]:.2f} / {a[3]:.2f} N")
 gap=('패드 내폭',f"{a[1]:.2f} mm")
 rise=a[7]-r.tele[299,7]
 lift=('기판 상승',f"{0 if abs(rise)<.0005 else rise:.3f} mm")
 dist=('기판 → 목표 XY',f"{np.linalg.norm(a[12:14]-[600,120]):.2f} mm")
 close=('닫힘 명령',f'{r.applied(t):.5f}')
 support=('받침대 하중',f'{a[15]:.3f} N')
 if mode=='transport':return [lift,dist,grip]
 if mode=='empty':return [('손 → 목표 XY',f'{np.linalg.norm(a[9:11]-[600,120]):.2f} mm'),dist,grip]
 if mode=='z':return [('손과 기판 높이 차',f'{z:.2f} mm'),gap,close]
 if mode=='x':return [('손 X − 기판 X',f'{x:+.2f} mm'),('손 Y − 기판 Y',f'{y:+.2f} mm'),gap]
 if mode=='support':return [grip,support,lift]
 if mode=='height':return [grip,lift,support]
 return [grip,close,lift]

def label(p,x,y,s,sz=20,c=INK,b=True,a='lm',maxw=500):
 while font(sz,b).getlength(s)>maxw and sz>14:sz-=1
 assert font(sz,b).getlength(s)<=maxw,(s,maxw)
 text(p,x,y,s,sz,c,b,a)

def series(r,st):
 lo,hi=r.window
 a=r.tele[lo-1:min(hi,r.end)]
 return {
  'transport':('기판과 목표의 수평 거리  ·  mm',np.linalg.norm(a[:,12:14]-[600,120],axis=1),0,260),
  'empty':('손과 목표의 수평 거리  ·  mm',np.linalg.norm(a[:,9:11]-[600,120],axis=1),0,265),
  'z':('손과 기판의 높이 차  ·  mm',a[:,11]-a[:,14],0,165),
  'x':('손과 기판의 X 편차  ·  mm',a[:,9]-a[:,12],-4,4),
  'support':('받침대가 기판에 가하는 힘  ·  N',a[:,15],0,2.5),
  'force':('더 작은 쪽의 패드 접촉력  ·  N',np.minimum(a[:,2],a[:,3]),0,2.0),
  'height':('기판 상승 높이  ·  mm',a[:,7]-r.tele[299,7],-.1,11)
 }[st.plot]

def plot(r,st,scale):
 lo,hi=r.window
 name,arr,*_=series(r,st);ymin,ymax=scale
 card=Image.new('RGB',(PW,122),WHITE);p=ImageDraw.Draw(card)
 label(p,18,14,name,18,GRAY)
 label(p,PW-16,14,(('충돌' if st.plot=='x' else '이탈')+' 기준  ·  ms') if r.base else '시뮬레이션 시간  ·  s',16,GRAY,False,'rm')
 x=lambda t:64+round((PW-90)*(t-lo)/(hi-lo))
 y=lambda v:88-round(54*(float(v)-ymin)/(ymax-ymin))
 for k in (ymax,0 if -.5<ymin<0 else ymin):
  label(p,51,y(k),f"{k:g}",15,GRAY,False,'rm')
  p.line((64,y(k),PW-26,y(k)),fill=LINE,width=1)
 if ymin<=-1:p.line((64,y(0),PW-26,y(0)),fill=GRAY,width=1)
 for t in [lo,r.base if lo<r.base<hi else (lo+hi)//2,hi]:
  tick=(str(t-r.base) if r.base else f"{t/1000:.2f}")
  label(p,x(t),108,tick,16,GRAY,True,'rm' if t==hi else 'mm')
  if r.base==t:p.line((x(t),32,x(t),90),fill=ORANGE,width=2)
 p.line([(x(lo+i),y(v)) for i,v in enumerate(arr)],fill=BLUE,width=2)
 return card,x,y,arr

def band(canvas,number,st,step,note,final):
 p=ImageDraw.Draw(canvas)
 p.rectangle((0,0,W,128),fill=INK)
 label(p,38,28,f'ORESAT     /     ACT     /     {number:02d}',19,'#79e3ce')
 label(p,36,83,st.title,38,WHITE,True,'lm',1230)
 label(p,1562,28,st.sync,19,'#d2e3ef',True,'rm')
 label(p,1562,82,f'{step/50:g}배속' if step else '장면 정지',24,'#b3efdf',True,'rm',225)
 p.rectangle((0,811,W,900),fill='#dfedf0' if final else '#e4ecf2')
 label(p,40,836,st.headline if final else '관찰 포인트',18,GREEN if final else BLUE,True,'lm',1516)
 label(p,40,869,note,22,INK,True,'lm',1516)

def status(r,t):
 if t>=r.end:
  return '정밀 성공' if r.r['success'] else {'no_grasp':'파지 미달','drop':'받침대 재접촉','slip':'한쪽 하중 상실','collision':'충돌','unstable_seat':'안착 미달'}[r.r['failure']]
 for k,label_ in [('strict','정밀 성공'),('retreat','후퇴'),('release','해제'),('seat','안착'),('align','정렬'),('transfer','수평 변위 5 mm 통과'),('hold','1초 유지'),('lift','50 mm 상승'),('liftoff','받침대 이탈'),('grasp','파지 확인'),('touch','접촉 이력')]:
  if t>=r.events.get(k,99999):return label_
 return '접촉 전'

def video(name,images):
 with av.open(str(OUT/(name+'.mp4')),'w',options={'movflags':'+faststart'}) as dest:
  stream=dest.add_stream('libx264',rate=FPS)
  stream.width,stream.height,stream.pix_fmt=W,H,'yuv420p'
  stream.options={'crf':'17','preset':'fast','threads':'3','g':'40'}
  for im,count in images:
   for _ in range(count):
    for packet in stream.encode(av.VideoFrame.from_image(im)):dest.mux(packet)
  for packet in stream.encode():dest.mux(packet)

def frames(number,preview=False):
 st=S[number];rs=[Run(k,st) for k in st.ids]
 if number in (1,2,5,7): assert rs[0].r["xy_um"]==rs[1].r["xy_um"]
 data=[series(r,st) for r in rs]
 scale=(min(min(ymin,math.floor(min(a))) if st.plot=='x' else ymin for _,a,ymin,_ in data),
        max(max(ymax,math.ceil(max(a))) for _,a,_,ymax in data))
 for r in rs:
  if not r.cache(st).exists():r.prep(st)
  r.raw=np.load(r.cache(st),mmap_mode='r')
  assert len(r.raw)==len(set(r.times))
  r.graph=plot(r,st,scale)
 ticks=list(schedule(st));best=min(range(len(ticks)),key=lambda i:abs(ticks[i][0]-st.poster))
 for i,(rel,speed) in enumerate(ticks):
  if preview and i not in [0,best,len(ticks)-1]:continue
  final=i==len(ticks)-1
  canvas=Image.new('RGB',(W,H),PAPER);p=ImageDraw.Draw(canvas)
  note=next(note for start,note in reversed(st.notes) if rel>=start)
  band(canvas,number,st,speed,st.explain if final else note,final)
  for side,r in enumerate(rs):
   t=r.tick(rel)
   x=(38,812)[side]
   tone=GREEN if r.key[0]=='e' else (BLUE if not side else RED)
   p.rounded_rectangle((x-1,143,x+PW,803),radius=12,fill=WHITE,outline=LINE)
   p.rounded_rectangle((x+14,158,x+21,186),radius=3,fill=tone)
   label(p,x+36,171,[st.left,st.right][side],23,INK,True,'lm',383)
   label(p,x+PW-16,172,r.id+'    /    '+f'{t/1000:.3f} s',20,tone,True,'rm',314)
   canvas.paste(Image.fromarray(r.raw[min(i,len(r.raw)-1)]),(x,200))
   tag=status(r,t)+('  ·  종료' if t==r.end else '')
   width=round(font(18,True).getlength(tag))+26
   p.rounded_rectangle((x+12,212,x+12+width,246),radius=6,fill=INK)
   label(p,x+25,228,tag,18,WHITE)
   if r.base:
    tag=f'{t-r.base:+d} ms'
    p.rounded_rectangle((x+PW-136,212,x+PW-12,246),radius=6,fill=INK)
    label(p,x+PW-74,228,tag,19,'#b7f4e6',True,'mm')
   for j,(title,val) in enumerate(metrics(r,t,st.plot)):
    u=x+18+j*249
    label(p,u,621,title,18,GRAY,False)
    label(p,u,652,val,25,tone if j==0 else INK,True,'lm',228)
   card,fx,fy,a=r.graph
   canvas.paste(card,(x,678));p.line((x+16,674,x+PW-16,674),fill=LINE)
   u,v=x+fx(t),678+fy(a[t-r.window[0]])
   p.line((u,709,u,769),fill=INK,width=2);p.ellipse((u-5,v-5,u+5,v+5),fill=tone,outline=WHITE)
  if i==best or preview:canvas.save(WORK/(st.name+('-first' if i==0 else '-last' if final and i!=best else '')+'.png'))
  yield canvas,55 if final else 16 if i==0 else 1

def produce(n):
 video(S[n].name,frames(n));print("encoded",n,flush=True)

def rgb_frames(number):
 early=number==10
 keys=('e12_00','t12_00') if early else ('t04_01','t23_00')
 rs=[Run(k,S[2]) for k in keys]
 for r in rs:
  r.rgbs=[np.load(r.folder/(c+'.npy'),mmap_mode="r") for c in ("external","wrist")]
  assert len(r.rgbs[0])==len(r.rgbs[1])==len(r.z['rgb_ms'])
 title='하강 중 정책이 실제로 본 장면' if early else '마지막 관측에서 파지 상실을 예측할 수 있을까'
 for t in range(1500 if early else 2900,5101 if early else 4501,200):
  im=Image.new("RGB",(W,H),PAPER);p=ImageDraw.Draw(im)
  p.rectangle((0,0,W,112),fill=INK)
  label(p,36,26,f'ORESAT    /    ACT    /    {number}     ·     저장된 두 카메라 영상',19,'#79e3ce',True,'lm',930)
  label(p,36,75,title,35,WHITE,True,'lm',1220)
  label(p,1562,26,'관측 간격  0.20초    /    원본 320 × 240',19,'#d2e3ef',True,'rm')
  label(p,1562,75,f'{t/1000:.3f} s',34,WHITE,True,'rm')
  for x,cap in ((36,"외부 카메라"),(476,"손목 카메라"),(931,"관측 상태와 이어지는 네 명령")):label(p,x,135,cap,19,GRAY)
  for j,r in enumerate(rs):
   y=156+j*331;col=(GREEN if early else BLUE) if j==0 else RED
   z=r.z
   assert t in z['query_ms']
   i=int(np.searchsorted(z['rgb_ms'],t));assert int(z['rgb_ms'][i])==t
   idx=int(np.searchsorted(z['ms'],t));assert int(z['ms'][idx])==t
   for l,arr in enumerate(r.rgbs):
    im.paste(Image.fromarray(arr[i]).resize((428,321),Image.Resampling.BILINEAR),(36+440*l,y))
   p.rounded_rectangle((916,y,1564,y+321),radius=10,fill=WHITE,outline=LINE)
   label(p,938,y+32,('IK 전문가' if r.key[0]=='e' else 'ACT 200K')+'    /    '+r.id,25,col)
   label(p,1542,y+33,('전문가 시연' if r.key[0]=='e' else '정책 관측'),18,GRAY,True,'rm')
   label(p,938,y+85,'실측 내폭',19,GRAY)
   label(p,1540,y+84,f"{z['state'][idx,6]*1000:.3f} mm",24,INK,True,'rm')
   label(p,938,y+130,'닫힘 명령',18,GRAY)
   for k,name in enumerate(('요청','적용','제한 축 수')):
    label(p,938,y+171+k*37,name,18,GRAY,False)
   for q in range(4):
    pos=idx+q
    u=1106+q*125
    label(p,u,y+130,f'+{q*50} ms',17,GRAY,True,'mm')
    label(p,u,y+171,f'{z["request"][pos,6]:.5f}',18,INK,False,'mm')
    label(p,u,y+208,f'{z["action"][pos,6]:.5f}',18,col,True,'mm')
    count=int(z['limited'][pos].sum())
    label(p,u,y+245,f'{count} / 7',18,RED if count else GRAY,True,'mm')
   a=r.tele[t-1]
   label(p,938,y+292,f'분석용    높이 차 {a[11]-a[14]:.2f} mm     ·     좌우 패드 {a[2]:.2f} / {a[3]:.2f} N',18,GRAY,True,'lm',600)
  p.rectangle((0,822,W,900),fill='#e4ecf2')
  if early:
   note=('같은 기판 위치에서 같은 시각의 두 영상을 대조한다. 명령과 높이 차, 힘은 분석을 위해 덧붙였다.' if t<2100 else
         '실제 내폭과 손목 영상 속 기판 크기를 비교한다. ACT는 기판까지 내려가기 전에 그리퍼를 닫기 시작한다.' if t<3700 else
         '위쪽은 파지로 이어지고 아래쪽은 기판과 접촉하지 못한다. 닫힘 명령이 비슷해도 실제 기판 위치가 다르다.')
  else:
   note=('서로 다른 학습 위치에서 같은 시각의 영상을 비교한다. 아래쪽은 4.655초에 한쪽 패드의 하중이 사라진다.' if t<4100 else
         '아래쪽의 닫힘 명령이 줄어든다. 접촉력은 정책 입력에 포함되지 않는다. 내폭과 영상만으로 이상을 알 수 있을까?' if t<4500 else
         '아래쪽의 마지막 관측이다. 155 ms 뒤에 파지를 잃는다. 다음 영상 관측 예정 시각은 4.700초다.')
  label(p,36,860,note,23,INK,True,'lm',1528)
  if t==(3300 if early else 4500):im.save(WORK/f'{number}.png')
  yield im, (55 if t==(5100 if early else 4500) else 16 if early else 32)

def rgb():
 for n,name in [(10,"10-camera-approach"),(11,"11-camera-lift")]:
  video(name,rgb_frames(n))

if __name__=='__main__':
 for n in S:
  prep(n)
  produce(n)
 rgb()
