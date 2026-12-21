"""Data-derived figures. Run python figures.py in this directory."""
from replay import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.ticker import NullLocator
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap

font='Times New Roman' if 'Times New Roman' in {f.name for f in fm.fontManager.ttflist} else 'DejaVu Serif'
mpl.rcParams.update({'font.family':font,'font.size':9,'axes.labelsize':9,'axes.titlesize':10,
    'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,
    'axes.linewidth':.65,'axes.edgecolor':'#687384','xtick.major.size':2.3,'ytick.major.size':2.3,
    'axes.labelcolor':'black','text.color':'black','xtick.color':'black','ytick.color':'black',
    'legend.frameon':False,'legend.fontsize':8.2})
out=BASE/'plots'
out.mkdir(exist_ok=True)
blue='#1C539F';red='#BB3822';gray='#6C7C90';gold='#C27812';grid='#D9E1EC'
M=index('main')
D=[a for a in M.values() if a['suite']=='dynamic']
def save(f,n):
    f.savefig(out/('Figure_'+n+'.pdf'),metadata={'Creator':'LER-PCR analysis','CreationDate':None})
    f.savefig(out/('Figure_'+n+'.png'),dpi=480)
    plt.close(f)
def title(ax,t):ax.set_title(t,loc='left',weight='bold',pad=5)
def axis(ax):
    ax.set_axisbelow(True)
    ax.grid(True,color=grid,linewidth=.38)
    ax.yaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_locator(NullLocator())
    ax.tick_params(labelsize=8,pad=2)
def cdf(ax,v,**kw):
    x=np.sort(v);p=(np.arange(len(x))+1)/len(x)
    return ax.step(np.r_[x[0],x],np.r_[0,p],where='post',**kw)[0]
def mainfig():
    fig,axs=plt.subplots(1,2,figsize=(6.45,3.35))
    fig.subplots_adjust(.103,.255,.977,.888,wspace=.20)
    for j,ds in enumerate(DSETS):
        a=axs[j]
        v=[r for r in D if r['dataset']==ds and r['condition']==CONDS[2] and int(r['replaced'])]
        x=np.array([float(r['initial_rte_m']) for r in v])
        y=np.array([float(r['final_rte_m']) for r in v])
        labels=np.array([ok(r,'final')-ok(r) for r in v])
        a.set_xscale('log');a.set_yscale('log')
        a.set_xlim(.015,7);a.set_ylim(.015,7)
        a.plot([.015,7],[.015,7],color=gray,lw=.8)
        a.axhline(.2,color=gray,lw=.8,ls=':');a.axvline(.2,color=gray,lw=.8,ls=':')
        for k,l,mark,color,size in [(0,'Unchanged status','o',gray,13),(1,'Recovered','D',blue,16),(-1,'Regressed','x',red,21)]:
            a.scatter(x[labels==k],y[labels==k],s=size,c=color,marker=mark,alpha=.78 if k==0 else .94,lw=.95 if k<0 else .1,label=l)
        for fn in (a.set_xticks,a.set_yticks):fn([.02,.05,.2,1,5],['0.02','0.05','0.2','1','5'])
        axis(a)
        title(a,f'({chr(97+j)})  {ds}   ·   {len(v)} replacements')
        a.text(.04,.95,'Median reduction\n%.3f m'%np.median(x-y),va='top',fontsize=8.6,transform=a.transAxes)
    axs[0].set_ylabel('Final translation error (m)')
    fig.text(.535,.129,'Initial translation error (m)',ha='center')
    fig.legend(*axs[1].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.515,0),ncol=3)
    save(fig,'3')
def paired():
    fig,axs=plt.subplots(1,2,figsize=(6.65,2.63))
    fig.subplots_adjust(.092,.20,.974,.769,wspace=.205)
    for j,ds in enumerate(DSETS):
        a=axs[j]
        G=groups([r for r in D if r['dataset']==ds],lambda r:(r['parent'],r['seed']))
        v=[]
        for group in G.values():
            c={r['condition']:r for r in group}
            d,t=c[CONDS[1]],c[CONDS[2]]
            v.append((float(t['initial_rte_m'])-float(d['initial_rte_m']),ok(d)-ok(t)))
        q=np.asarray(v);x=q[:,0];dif=q[:,1]
        a.set_xscale('symlog',linthresh=.1,linscale=.56)
        for xx,lab,cl,ls in [(x,'All',gray,'-'),(x[dif>0],'Deletion only',red,'-'),(x[dif<0],'Translation only',blue,'--')]:
            cdf(a,xx*1e0,label=f'{lab} ({len(xx):,})',lw=1.0,color=cl,linestyle=ls)
        val=np.median(x[dif>0]);a.scatter(val,.5,color=red,s=16,zorder=4)
        a.annotate(f'{val:.3f} m',(val,.5),xytext=(5,-10),textcoords='offset points',fontsize=8)
        a.axvline(0,c='#AAB6C4',lw=.45)
        a.set_xlim(-10,10);a.set_ylim(0,1.015)
        a.set_xticks([-5,-1,-.2,0,.2,1,5],['−5','−1','−0.2','0','0.2','1','5'])
        a.set_yticks([0,.25,.5,.75,1],['0%','25%','50%','75%','100%']);axis(a)
        a.legend(loc='lower left',bbox_to_anchor=(-.042,1.012),ncol=3,handlelength=1.35,handletextpad=.38,columnspacing=.8,fontsize=7.2,borderaxespad=0)
        a.text(0,1.196,f'({chr(97+j)})  {ds}',weight='bold',transform=a.transAxes,fontsize=10)
    axs[0].set_ylabel('Cumulative share')
    fig.text(.524,.033,'Difference in initial translation error (translation − deletion, m)',ha='center')
    save(fig,'S1')
def heat():
    f,axs=plt.subplots(1,2,figsize=(6.45,2.6))
    f.subplots_adjust(.088,.22,.87,.844,wspace=.17)
    cmap=LinearSegmentedColormap.from_list('support',['#F8FBFF','#D6E9F5','#A6CEE4','#78ABCD'])
    xs=[.05,.1,.15,.2,.3,.4];ys=[2,3,5,7,10]
    for j,ds in enumerate(DSETS):
        a=axs[j]
        L=[r for r in D if r['dataset']==ds and r['condition']==CONDS[2]]
        q=np.array([[np.diff(rates(L,lambda v,p:ok(v,p,y,x)).mean(axis=0))[0] for x in xs] for y in ys])
        im=a.imshow(q,vmin=0,vmax=.8,cmap=cmap,aspect='auto')
        for row in range(5):
            for col in range(6):a.text(col,row,f'{q[row,col]:.2f}',ha='center',va='center',fontsize=8.1)
        a.add_patch(Rectangle((2.5,1.5),1,1,lw=1.25,ec='black',fc='none'))
        a.set_xticks(range(6),[f'{x:.2f}' for x in xs]);a.set_yticks(range(5),ys)
        a.tick_params(labelsize=8.1);a.set_xlabel('Translation threshold (m)')
        title(a,f'({chr(97+j)})  {ds}')
    axs[0].set_ylabel('Rotation threshold (°)')
    bar=f.colorbar(im,cax=f.add_axes([.893,.22,.014,.624]))
    bar.ax.tick_params(labelsize=8);bar.set_label('Gain (percentage points)')
    save(f,'S2')
def motion():
    f,axs=plt.subplots(2,2,figsize=(6.65,3.77))
    f.subplots_adjust(.112,.202,.976,.913,wspace=.18,hspace=.48)
    v=read('motion')
    for j,(key,lab) in enumerate([('d60','0.60 m translation'),('r15','15° rotation'),('r30','30° rotation'),('mixed','30° rotation + 0.60 m')]):
        a=axs.flat[j];L=[r for r in v if r['condition']==key]
        a.set_xscale('log');a.set_yscale('symlog',linthresh=.30,linscale=.65)
        a.set_xlim(.0018,7);a.set_ylim(-.085,239)
        a.add_patch(Rectangle((.0018,0),.2-.0018,5,ec='none',fc='#DFEEE8',label='Joint success'))
        for ds,cl,mk in zip(DSETS,[blue,gold],['o','D']):
            g=[r for r in L if M[int(r['id'])]['dataset']==ds]
            assert len(g)==64
            a.scatter([num(r['initial_rte_m']) for r in g],[num(r['initial_rre_deg']) for r in g],s=6.8,alpha=.77,color=cl,lw=0,marker=mk,label=ds+' (64 pairs)')
        for r in L:
            if r['replaced']=='1':
                a.annotate('',(num(r['final_rte_m']),num(r['final_rre_deg'])),(num(r['initial_rte_m']),num(r['initial_rre_deg'])),arrowprops=dict(arrowstyle='-|>',lw=1.2,color=red,shrinkA=0,shrinkB=0))
        a.axvline(.20,ls=':',lw=.75,color=gray);a.axhline(5,ls=':',lw=.75,color=gray)
        a.set_yticks([0,.3,1,5,30,180],['0','0.3','1','5','30','180'])
        a.set_xticks([.01,.05,.2,1,5],['0.01','0.05','0.20','1','5'])
        axis(a);a.tick_params(labelsize=7.6)
        a.text(0,1.065,f'({chr(97+j)})  {lab}',weight='bold',fontsize=8.7,transform=a.transAxes)
        a.text(1,1.065,'%d → %d'%(sum(ok(t) for t in L),sum(ok(t,'final') for t in L)),ha='right',fontsize=8.7,transform=a.transAxes)
    f.text(.018,.57,'Relative rotation error (°)',va='center',rotation=90)
    f.text(.537,.097,'Relative translation error (m)',ha='center')
    handles,labs=a.get_legend_handles_labels()
    f.legend(handles+[Line2D([],[],color=red,marker='>',ms=4)],labs+['Pose replacement'],ncol=4,loc='lower center',bbox_to_anchor=(.52,-.006),fontsize=8)
    save(f,'S3')
def costs():
    x=np.array([[1000*num(v['native_s']),1000*num(v['extra_s']),int(v['passes'])] for v in D])
    f=plt.figure(figsize=(4.35,4.48));a=f.add_axes([.155,.596,.81,.33]);b=f.add_axes([.155,.125,.81,.235])
    a.set_xscale('log')
    for idx,(v,lab,cl,ls) in enumerate([(x[:,0],'Tuned CAST',gray,'--'),(x[:,0]+x[:,1],'LER-PCR',blue,'-')]):
        cdf(a,v,label=lab,color=cl,ls=ls,lw=1.3)
        q=np.quantile(v,[.5,.95])
        a.scatter(q,[.5,.95],zorder=4,color=cl,s=15)
        yy=.217-.119*idx
        a.plot([.479,.555],[yy,yy],ls=ls,transform=a.transAxes,color=cl,lw=1.25)
        for u,txt,side in [(.573,lab,'left'),(.844,f'{q[0]:,.0f}','right'),(.994,f'{q[1]:,.0f}','right')]:
            a.text(u,yy,txt,transform=a.transAxes,ha=side,va='center',fontsize=8)
    for xx,t in [(.818,'Median'),(.955,'P95')]:a.text(xx,.325,t,transform=a.transAxes,ha='center',weight='bold',fontsize=8)
    a.set_yticks([0,.25,.5,.75,.95],['0','25','50','75','95'])
    a.set_xlim(70,6500);a.set_ylim(0,1.04)
    a.set_xticks([100,200,500,1000,2000,5000],['100','200','500','1,000','2,000','5,000'])
    a.set_ylabel('Cumulative share (%)');a.set_xlabel('Registration time (ms, log scale)')
    for zz in [.50,.95]:a.axhline(zz,c=gray,lw=.6,ls=':',zorder=0)
    a.xaxis.set_minor_locator(NullLocator());title(a,'(a)  Total registration time')
    b.set_xscale('log');b.set_xlim(15,3000);b.set_ylim(-.52,1.49);b.set_yticks([])
    b.spines['left'].set_visible(False)
    for i,sel in enumerate([x[:,2]>0,x[:,2]==0]):
        q=np.quantile(x[sel,1],[.1,.5,.9])
        b.errorbar(q[1],i,xerr=[[q[1]-q[0]],[q[2]-q[1]]],fmt='o',color=blue if not i else gray,capsize=3,ms=4)
        b.text(q[1],i+.19,f'{q[1]:,.0f} ms',weight='bold',ha='center',fontsize=8.6)
        b.text(q[1],i-.31,f'{q[0]:,.0f}–{q[2]:,.0f}',ha='center',fontsize=8.3)
        b.text(.98 if i else .02,i,('No erasure' if i else 'Six erasures')+f'\n{sum(sel):,} observations',transform=b.get_yaxis_transform(),ha='right' if i else 'left',va='center',fontsize=8.7)
    b.set_xticks([25,50,100,200,400,800,1600],['25','50','100','200','400','800','1,600'])
    b.xaxis.set_minor_locator(NullLocator());b.set_xlabel('Additional time (ms, log scale)')
    title(b,'(b)  Time added by verification and rematching')
    save(f,'S4')
if __name__=='__main__':
    mainfig();paired();heat();motion();costs()
