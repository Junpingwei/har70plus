from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.font_manager import FontProperties


root=Path(__file__).resolve().parent
folder=Path(sys.argv[1]) if len(sys.argv)>1 else root/'results'
out=Path(sys.argv[2]) if len(sys.argv)>2 else root/'figures'
out.mkdir(exist_ok=True,parents=True)
cn=len(sys.argv)>3 and sys.argv[3]=='zh'
def tr(en,zh):
    return zh if cn else en

ink='#142f49'
gray='#42576a'
edge='#cbd7df'
teal='#006e63'
blue='#235f9d'
orange='#ad4f10'
purple='#855497'
pale='#f1f5f8'
soft='#def2ed'
colors=[blue,purple,teal,orange]
markers=['o','v','s','D']
models=['LR','DT','RF','MLP']
activities=['Walking','Shuffling','Upstairs','Downstairs','Standing','Sitting','Lying']
zhacts=['行走','拖步','上楼','下楼','站立','坐姿','卧姿']
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'svg.fonttype':'path','svg.hashsalt':'HAR70plus','text.color':ink})
def reader(n):
    return pd.read_csv(folder/'main'/(n+'.csv'))
def start(h):
    global fig,a
    fig=plt.figure(figsize=(5.5,h/72))
    a=fig.add_axes([0,0,1,1])
    a.set(xlim=(0,396),ylim=(h,0))
    a.axis('off')
def write(x,y,v,size=8,c=ink,b=False,ha='center',angle=0):
    kw={}
    if cn and any(ord(x)>10000 for x in str(v)):
        suffix='Bold' if b else 'Regular'
        ff=Path(sys.argv[4])/('cn'+suffix+'.otf') if len(sys.argv)>4 else Path('cn'+suffix+'.otf')
        kw['fontproperties']=FontProperties(fname=ff) if ff.is_file() else FontProperties(family='Noto Sans CJK SC',weight='bold' if b else 'normal')
    return a.text(x,y,str(v),ha=ha,va='center',size=size,color=c,weight='bold' if b else 'normal',rotation=angle,zorder=6,**kw)
def box(x,y,w,h,color):
    a.add_patch(Rectangle((x,y),w,h,facecolor=color,edgecolor='none',zorder=0))
def line(x1,y1,x2,y2,color=edge,lw=.55,z=1):
    a.plot([x1,x2],[y1,y2],color=color,lw=lw,zorder=z,solid_capstyle='butt')
def dot(x,y,m='o',c=teal,size=4.5):
    a.plot(x,y,marker=m,mfc=c,mec='white',ms=size,mew=.35,linestyle='none',zorder=5)
def fmt(v,n=2,plus=False):
    return (('%+.*f' if plus else '%.*f')%(n,v*100)).replace('-','−')
def ci(lo,hi,n=2):
    return '['+fmt(lo,n)+', '+fmt(hi,n)+']'
def whisker(x0,x1,v,lo,hi,y,domain,col=teal,marker='o',ms=4.6):
    def pos(u):
        return x0+(x1-x0)*(100*u-domain[0])/(domain[1]-domain[0])
    line(pos(lo),y,pos(hi),y,col,1.3,3)
    for bound in [lo,hi]:
        line(pos(bound),y-2,pos(bound),y+2,col,.75,3)
    dot(pos(v),y,marker,col,ms)
def finish(n):
    if cn:
        fig.savefig(out/(n+'.svg'),metadata={'Date':None})
    else:
        fig.savefig(out/(n+'.pdf'),metadata={'CreationDate':None,'Title':n,'Creator':'Matplotlib'})
    plt.close(fig)
def validation():
    f=next(s for s in json.loads((folder/'splits.json').read_text()) if s['fold']==6)
    start(99)
    for k,(ids,title) in enumerate(zip([q['validation'] for q in f['inner']]+[f['test']],tr(['Group A','Group B','Group C','Test group'],['A 组','B 组','C 组','外层测试组']))):
        x=54+86*k
        write(x+42,6,title,8,ink,True)
        write(x+42,17,' '.join(map(str,ids)),7.1,gray)
        for j in range(4):
            y=25+j*17+(5 if j==3 else 0)
            if k==0:
                write(50,y+7.6,tr('Inner fold '+str(j+1),'内层第 '+str(j+1)+' 折') if j<3 else tr('Final fit','最终拟合'),7.6,ink,True,'right')
            t,b,c=tr('Train','训练'),'#deebf6',ink
            if k==j:t,b,c=tr('Validate','验证'),'#fce6cd','#863b07'
            if k==3:t,b,c=tr('Set aside','留出不用'),pale,gray
            if j==3:
                t,b,c=(tr('Refit','重新拟合'),blue,'white') if k<3 else (tr('Test once','仅测试一次'),teal,'white')
            box(x,y,84,15.4,b)
            write(x+42,y+7.7,t,7.7,c,k==j or j==3)
    finish('validation')
def sensors():
    mean=reader('summary').query("metric=='error'").set_index(['model','sensor'])
    effects=reader('sensor_pairs').query("metric=='error' and sensor=='both'").set_index(['model','reference'])
    start(212)
    y0=24; dy=21.3
    x0=278;x1=391
    box(0,0,396,22,'#e6eef4')
    write(15,11,tr('Model','模型'),7.4,ink,True)
    write(59,6.5,tr('Start with','起始配置'),7.4,ink,True)
    write(59,15.9,tr('Sensor added','新增传感器'),6.8,gray)
    for x,n in [(119,tr('One sensor','单传感器')),(177.5,tr('Both sensors','双传感器'))]:
        write(x,6.5,n,7.25,ink,True)
        write(x,15.9,tr('Error (%)','错误率（%）'),6.9,gray)
    write(240.5,6.5,tr('Drop (pp)','降幅（百分点）'),7.4,ink,True)
    write(240.5,15.9,tr('[95% CI]','[95% 区间]'),7,gray)
    write(334,6.5,tr('Error reduction (pp)','错误率降幅（百分点）'),7.5,ink,True)
    write(334,16,tr('0 = no change','0 表示没有变化'),7,gray)
    for i,m in enumerate(models):
        if not i%2:box(0,y0+i*2*dy,396,dy*2,pale)
        y=y0+(2*i+1)*dy
        write(15,y,m,8.3,ink,True)
        line(0,y0+2*i*dy,396,y0+2*i*dy)
        line(31,y,396,y,'#dbe4ea',.42)
        for k,side in enumerate(['back','thigh']):
            yt=y+(k-.5)*dy
            col=[blue,orange][k]
            write(59,yt-4.25,[tr('Back only','仅背部'),tr('Thigh only','仅大腿')][k],7.45,ink,True)
            write(59,yt+4.5,[tr('+ thigh','加大腿传感器'),tr('+ back','加背部传感器')][k],7.05,col)
            for where,sx in [(side,119),('both',177.5)]:
                q=mean.loc[m,where]
                write(sx,yt-4,fmt(q.estimate)+'%',8,ink)
                write(sx,yt+4.6,ci(q.lo,q.hi),6.28,gray)
            p=effects.loc[m,side]
            write(240.5,yt-4,fmt(p.improvement),8.7,col,True)
            write(240.5,yt+4.6,ci(p.lo,p.hi),6.55,gray)
            whisker(x0,x1,p.improvement,p.lo,p.hi,yt,[0,18],col,['o','s'][k],5.25)
    bottom=y0+8*dy
    line(0,bottom,396,bottom,edge,.7)
    for v in [0,5,10,15]:
        xt=x0+v/18*(x1-x0)
        line(xt,y0,xt,bottom,gray if v==0 else edge,.85 if v==0 else .45)
        write(xt,bottom+7.2,v,7.1,gray)
    write(2,bottom+8,tr('Drop = one-sensor error minus two-sensor error.','降幅 = 单传感器错误率 − 双传感器错误率。'),7.6,teal,True,'left')
    finish('sensors')
def participants():
    ds=reader('participants').query('sensor=="both"')
    dd=reader('vs_lr').query('sensor=="both" and metric=="error"').set_index('model')
    start(188)
    left=27;right=394;w=(right-left)/18
    write(1,6,tr('A   Error by participant (%)','A   每位参与者的错误率（%）'),8.3,ink,True,'left')
    for j,m in enumerate(models):
        x=231+j*41
        dot(x,6,markers[j],colors[j],4.6)
        write(x+6,6,m,7.7,colors[j],True,'left')
    def fy(percent):
        return 96-2.38*percent
    for j in range(6):
        if j%2==0:box(left+3*j*w,16,3*w,80,pale)
    for y in range(0,31,10):
        line(left,fy(y),right,fy(y))
        write(left-4,fy(y),str(y),7.4,gray,False,'right')
    for i in range(18):
        x=left+w*(i+.5)
        write(x,103,501+i,7.15,ink,(i+501) in [509,514,515])
    for q in ds.itertuples():
        j=models.index(q.model)
        x=left+w*(q.subject-501+.5)+(j-1.5)*3.8
        dot(x,fy(q.error*100),markers[j],colors[j],4.3)
    write(206,114,tr('Held-out participant ID','留出测试的参与者编号'),7.4,gray)
    write(1,128,tr('B   Reduction vs. LR (pp)','B   相对 LR 的降幅（百分点）'),8.2,ink,True,'left')
    write(251,128,tr('Interval includes 0 = tie','区间含 0 则判为并列'),7.5,gray)
    for i,m in enumerate(models[1:]):
        col=colors[i+1]
        y=140+13*i
        if i!=1:box(0,y-6.5,396,13,pale)
        r=dd.loc[m]
        write(3,y,m,7.8,col,True,'left')
        write(33,y,fmt(r.improvement)+'  '+ci(r.lo,r.hi),7.5,ink,False,'left')
        whisker(131,361,r.improvement,r.lo,r.hi,y,[-3,4],col,markers[i+1],4.9)
        write(378,y,tr('Tie','并列'),7.4,gray,True)
    for v in range(-3,5):
        x=131+(v+3)/7*230
        line(x,133,x,173,gray if v==0 else edge,.8 if v==0 else .48)
        write(x,180,str(v).replace('-','−'),7.2,gray)
    finish('participants')
def classes():
    start(169)
    data=reader('activities').query('sensor=="both"').set_index(['activity','model'])
    box(0,0,249,22,'#e6eef4')
    box(250,0,146,22,'#d9edea')
    write(29,6,tr('Activity','活动'),7.35,ink,True)
    write(29,16,tr('People','人数'),6.9,gray)
    write(153,6,tr('Mean error (%)','平均错误率（%）'),7.7,ink,True)
    write(323,6,tr('Reduction vs. LR (pp)','对比 LR 的降幅（百分点）'),7.7,teal,True)
    xp=[81,129,177,225,286,359]
    for i,m in enumerate(models+models[2:]):
        write(xp[i],16,m,7.5,ink,True)
    for k,act in enumerate(activities):
        y=22.5+20.8*k
        r=data.loc[act]
        n=int(r.people.iloc[0])
        if k%2==0:box(0,y,396,20.8,pale)
        write(28,y+6.5,tr(act,zhacts[k]),7.65,ink,True)
        write(28,y+15.2,str(n),7,gray)
        line(249.4,y,249.4,y+20.8)
        for j,m in enumerate(models+models[2:]):
            q=r.loc[m]
            if j<4:
                write(xp[j],y+6.4,fmt(q.mean_error,1),8,ink)
                write(xp[j],y+15.2,ci(q.lo,q.hi,1).replace(' ',''),6.12,gray)
            else:
                high=q.delta_lo>0
                if high:box(xp[j]-35.7,y+.4,71.4,20,soft)
                write(xp[j],y+6.2,fmt(q.reduction_vs_LR,2,True),8.25,teal if high else ink,high)
                write(xp[j],y+15,ci(q.delta_lo,q.delta_hi),6.7,teal if high else gray)
    line(0,168.1,396,168.1)
    finish('activity')
def confusion():
    start(236)
    data=reader('confusion').query('sensor=="both"').set_index(['model','true','predicted'])
    nam=tr(['Walk','Shuf','Up','Down','Stand','Sit','Lie'],zhacts)
    for j,m in enumerate(models):
        x=27+200*(j%2)
        y=22+118*(j//2)
        w=24.1;h=13.2
        write(x-25,y-16.5,tr(['Logistic regression','Decision tree','Random forest','Multilayer perceptron'][j],['逻辑回归','决策树','随机森林','多层感知机'][j])+' ('+m+')',8.1,ink,True,'left')
        write(x-3,y-5.7,tr('True','真实'),6.75,gray,True,'right')
        for k,t in enumerate(nam):
            write(x-3,y+h*(k+.5),t,6.96,ink,False,'right')
            write(x+w*(k+.5),y-5.7,t,6.9,ink)
        for i,ac in enumerate(activities):
            for k,pr in enumerate(activities):
                q=data.loc[m,ac,pr]
                v=int(q['count'])
                u=q.fraction**.60
                col='#'+''.join('%02x'%round(bg*(1-u)+fg*u) for bg,fg in zip([241,246,249],[16,65,100]))
                box(x+k*w,y+i*h,w-.6,h-.6,col)
                write(x+(k+.5)*w-.3,y+h*(i+.5)-.25,v if v else '·',6.35 if v>9999 else 7.15,'white' if u>.56 else ink if v else '#889cad',i==k)
    finish('confusion')
validation()
participants()
classes()
confusion()
sensors()
