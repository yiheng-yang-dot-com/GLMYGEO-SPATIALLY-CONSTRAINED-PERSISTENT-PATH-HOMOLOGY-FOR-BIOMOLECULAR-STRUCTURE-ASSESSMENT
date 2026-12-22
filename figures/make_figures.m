% GLMYgeo | Source data for each panel are listed in figures/README.md.
here = fileparts(mfilename('fullpath'));
root = fileparts(here);
out = fullfile(here,'plots');
if ~exist(out,'dir'), mkdir(out); end
navy = [.085 .255 .410];
rust = [.645 .213 .104];
gray = [.27 .30 .32];
filtration(here,root,out,navy,rust)
junction(here,root,out,navy,rust)
ranking(root,out,navy,rust,gray)
coordination(here,root,out,navy,rust,gray)
docking(root,out,navy,rust,gray)
sensitivity(root,out,navy,rust,gray)

function filtration(here,root,out,navy,rust)
folder=fullfile(root,'results','separation');
t=readtable(fullfile(folder,'rhombus.csv'));
graphs=jsondecode(fileread(fullfile(folder,'path_chain_mechanism.json')));
f=page(6.68,4.66);
panel([.034 .556 .227 .37],'\bf a\rm   Short diagonal')
rhombus(t(1,:),false,navy,rust)
panel([.301 .556 .227 .37],'\bf b\rm   Long diagonal')
rhombus(t(end,:),true,navy,rust)
panel([.636 .597 .335 .329],'\bf c\rm   Fixed contact lengths')

plot(t.angle_deg,t.common_A,'-','Color',rust,'LineWidth',1.4)
plot(t.angle_deg,t.edge_A,'--','Color',navy,'LineWidth',1.15)
idx=1:10:61;
plot(t.angle_deg(idx),t.analytic_A(idx),'o','color',rust,'MarkerFaceColor','w','markersize',3.6)
set(gca,'xlim',[58 122],'ylim',[-.055 1],'xtick',60:15:120,'ytick',0:.2:1)
xlabel('Intermediate angle (deg)');ylabel('First filling (Å)')
text(63,.78,'Common witness','fontsize',8,'Color',rust)
text(101,.115,'Edge','fontsize',8,'Color',navy)

panel([.092 .168 .365 .275],'\bf d\rm   Molecular contact graphs')
data=readtable(fullfile(here,'kernel.csv'));
groups={'rna','pd'}; colors={rust,navy}; ls={'-','--'};
for j=1:2
 v=data(strcmp(data.dataset,groups{j}),:);
 fill([v.scale;flipud(v.scale)],[v.lower;flipud(v.upper)],.82+.18*colors{j},'EdgeColor','none');
end
for j=1:2
 v=data(strcmp(data.dataset,groups{j}),:);
 lines(j)=plot(v.scale,v.median,ls{j},'Color',colors{j},'LineWidth',1.35);
end
axis([0 3 0 1]);set(gca,'xtick',0:.5:3)
xlabel('Expansion (Å)');ylabel('Excess cycles per birth')
key(lines,{'RNA','Protein–DNA'},.01)
panel([.591 .168 .38 .275],'\bf e\rm   Competing routes in RNA')
n=[graphs.globally_distinguished]';
b=bar([n,12-n],.73,'stacked','EdgeColor',[.18 .19 .22],'LineWidth',.6);
b(1).FaceColor=navy; b(2).FaceColor=[.845 .87 .88];
set(gca,'ylim',[0 12.7],'ytick',0:3:12,'xtick',1:8,'xticklabel',{'D 3IVN','D 3L0U','D 3RKF','F 5SWD','S 3IVN','S 3L0U','S 3RKF','S 5SWD'})
xtickangle(40); ylabel('Selected cycles')
key(b,{'Open','Filled'},.01)
savepdf(f,out,'filtration')
end

function rhombus(row,alongLong,navy,rust)
 x=1.5; y=sqrt(3)*x;
 q=[-x 0;0 y;0 -y;x 0];
 a=linspace(0,2*pi,241);
 if alongLong
    q=q([3 1 4 2],:); centers=[0 0];
 else
    centers=[0 row.witness_offset_A;0 -row.witness_offset_A];
 end
 for k=1:size(centers,1)
    plot(centers(k,1)+row.radius_A*cos(a),centers(k,2)+row.radius_A*sin(a),'--','LineWidth',.72,'color',[.55 .57 .59])
 end
 for e=[1 2;2 4;1 3;3 4]'
  u=q(e(1),:); d=q(e(2),:)-u;
  plot(u(1)+[0 d(1)],u(2)+[0 d(2)],'-','Color',navy,'LineWidth',1.15)
  t=u+.59*d; n=.046*[-d(2) d(1)]; z=[t;t-.138*d+n;t-.138*d-n];
  fill(z(:,1),z(:,2),navy,'EdgeColor','none')
 end
 plot(q(:,1),q(:,2),'o','color',navy,'markerfacecolor','w','linewidth',1,'markersize',4.5)
 plot(centers(:,1),centers(:,2),'d','color',rust,'markerfacecolor',rust,'markersize',4.5)
 labels={'a','b','c','d'};
 for j=1:4
  xy=q(j,:)+.50*sign(q(j,:));tag(xy(1),xy(2),labels{j},navy)
 end
 axis equal;axis([-3.15 3.15 -3.53 3.53]);set(gca,'xtick',[],'ytick',[])
end

function junction(here,root,out,navy,rust)
site=jsondecode(fileread(fullfile(root,'results','separation','junction.json')));
f=page(6.68,4.33);
panel([.015 .583 .225 .36],'\bf a\rm   3L0U')
mol(here,'trna',[1 950],[1 1000])
for j=1:2
 names={'crystal','prediction'}; heads={'\bf b\rm   Crystal junction','\bf c\rm   Predicted junction'};
 panel([.266+.365*(j-1) .583 .343 .36],heads{j})
 mol(here,names{j},[150 1630],[1 1000])
 ink=[.14 .16 .18];
 tag(355,204,'A31',navy);tag(1490,197,'A38',[.38 .31 .22])
 tag(818,130,'U39',ink)
 plot([941 1035],[255 136],'-','Color',[.25 .25 .25],'LineWidth',.55)
 tag(1118,110,'O4',ink);
 plot([983 894],[760 853],'-','Color',[.25 .25 .25],'LineWidth',.55)
 tag(812,886,'O2',ink)
end
panel([.091 .165 .351 .272],'\bf d\rm   Oxygen choice on the N7 route')
values=[site.crystal.N7.joint_scales,site.prediction.N7.joint_scales]';
b=bar(values,.72,'EdgeColor',[.2 .2 .2],'LineWidth',.6);
b(1).FaceColor=navy; b(2).FaceColor=[.75 .80 .84];
set(gca,'XTick',1:2,'XTickLabel',{'Crystal','Prediction'},'ylim',[0 1.63],'ytick',0:.4:1.6)
ylabel('Required expansion (Å)'); key(b,{'U39 O2','U39 O4'},.018)
panel([.629 .165 .341 .272],'\bf e\rm   Cycle filling across graphs')
v=[site.crystal.all_events site.prediction.all_events site.prediction.sparse];
sc=[[v.pairwise]' [v.common]'];
for i=1:3
 plot(sc(i,:),[i i],'-','color',[.25 .27 .29],'linewidth',1.15)
 text(mean(sc(i,:)),i-.31,sprintf('+%.3f',diff(sc(i,:))),'HorizontalAlignment','center','fontsize',7.7)
end
u=plot(sc(:,1),1:3,'o','markerfacecolor','w','color',navy,'linewidth',1.1);
v=plot(sc(:,2),1:3,'s','markerfacecolor',rust,'color',rust,'markersize',4.7);
set(gca,'ydir','reverse','YTick',1:3,'YTickLabel',{'Crystal, all','Model, all','Model, quota'},'ylim',[.37 3.47],'xlim',[.57 1.55],'xtick',.6:.2:1.4)
xlabel('Expansion (Å)'); key([u v],{'Pairwise','Common'},.018)
savepdf(f,out,'junction')

f=page(3.24,1.70);
for i=1:2
 y=.565-.48*(i-1);
 axes('position',[.001 y-.04 .42 .45]);hold on
 mol(here,names{i},[174 1615],[116 896]);axis off
end
ax=axes('position',[.48 .292 .49 .615],'box','on','tickdir','in','linewidth',.72);
hold on
for i=1:2
 j=3-i;
 plot(sc(i,:),[j j],'-','color',navy,'linewidth',1.6)
 plot(sc(i,1),j,'o','color',navy,'markerfacecolor','w','markersize',4)
 plot(sc(i,2),j,'d','color',rust,'markerfacecolor',rust,'markersize',4.8)
 titles={'Crystal','Prediction'};
 text(mean(sc(i,:)),j+.29,titles{i},'HorizontalAlignment','center','fontsize',8)
end
set(ax,'YTick',[],'XTick',[.6 1 1.4],'XLim',[.47 1.61],'YLim',[.65 2.64],'fontsize',7.7);
xlabel('Cycle filling (Å)','fontsize',8)
savepdf(f,out,'toc')
end

function ranking(root,out,navy,rust,gray)
folder=fullfile(root,'results','rna');
f=page(6.68,5.1);
t=readtable(fullfile(folder,'h1_targets.csv'));
r=readtable(fullfile(folder,'h1_persistence_targets.csv'));
for i=1:2
 titles={'\bf a\rm   Cycle statistics and RNA quality','\bf b\rm   Matched persistence features'};
 panel([.101+.491*(i-1) .591 .372 .324],titles{i})
 if i==1
   plot([0 0],[-1 1],':','color',[.43 .45 .48],'linewidth',.85)
   plot([-1 1],[0 0],':','color',[.43 .45 .48],'linewidth',.85)
   v=unstack(r(:,{'edition','target','measure','rho'}),'rho','measure');
   x=v.finite_per_nt;y=v.extra_per_finite;
   axis([-1 1 -1 1]);set(gca,'xtick',-1:.5:1,'ytick',-1:.5:1);
   xlabel('\rho  (finite births per nt, lDDT)');ylabel('\rho  (excess per finite birth, lDDT)')
 else
   plot([0 1],[0 1],'--','color',gray,'linewidth',.85)
   v=t; x=t.edge_abs_rho; y=t.common_abs_rho;
   axis([-.027 1 -.027 1]);set(gca,'xtick',0:.2:1,'ytick',0:.2:1)
   xlabel('Edge   |\rho|');ylabel('Common witness   |\rho|')
 end
 sel=strcmp(v.edition,'CASP16');
 u=plot(x(sel),y(sel),'o','markersize',4.6,'color',navy,'markerfacecolor',[.835 .89 .93],'linewidth',.85);
 w=plot(x(~sel),y(~sel),'^','markersize',5,'color',rust,'markerfacecolor','w','linewidth',1.05);
 if i==2
  lg=legend([u w],{'CASP16','CASP15'},'Location','southeast','box','off','fontsize',7.8);
  lg.ItemTokenSize=[10 8];
 end
end
sets={'CASP16','CASP15'}; data=readtable(fullfile(folder,'target_ranking.csv'));
for j=1:2
 panel([.101+.491*(j-1) .145 .372 .29],['\bf ' char(98+j) '\rm   ' sets{j} '  model ranking'])
 methods={'GLMYgeo','Without consensus','rsRNASP'};
 styles={'-','--',':'}; cols={navy,rust,gray};
 for k=3:-1:1
   x=data.abs_rho(strcmp(data.method,methods{k})&strcmp(data.edition,sets{j}));
   hh(k)=curve(x,styles{k},cols{k});
 end
 set(gca,'xlim',[0 1],'ylim',[0 1.025],'xtick',0:.2:1,'ytick',0:.25:1)
 xlabel('Within-target   |\rho|');ylabel('Fraction of targets')
 key(hh,{'GLMYgeo','No consensus','rsRNASP'},.008)
end
savepdf(f,out,'ranking')
end

function coordination(here,root,out,navy,rust,gray)
f=page(6.68,4.97);
panel([.031 .572 .448 .37],'\bf a\rm   9G0J    Zn 701, chain A')
mol(here,'9g0j',[1 1800],[1 1150])
tag(523,557,'His153',navy);tag(749,944,'His157',navy);tag(1380,784,'Glu197',rust);
tag(1335,294,'Bicine',gray);
plot([207 534],[698 698],':','color',gray,'linewidth',.7)
plot([1220 1560],[698 698],':','color',gray,'linewidth',.7)
plot([980 818],[806 899],'-','color',gray,'linewidth',.55)
plot([1120 1240],[735 772],'-','color',gray,'linewidth',.55)
panel([.535 .572 .448 .37],'\bf b\rm   12UM    Zn 503, chain A')
mol(here,'12um',[1 1800],[1 1150])
tag(1024,265,'His445',navy);tag(451,592,'His449',navy);
tag(1135,898,'Cys429',[.42 .26 .08]);tag(1297,454,'Cys432',[.42 .26 .08]);
axes('position',[.196 .512 .65 .045]);hold on;axis off
labs={'Crystal Zn','Refined','Centroid'};c={gray,navy,rust};
for i=1:3
 plot(.351*(i-1),.5,'o','markerfacecolor',c{i},'color',c{i},'markersize',4.4)
 text(.351*(i-1)+.04,.5,labs{i},'fontsize',8)
end
axis([-.015 1 0 1])
folder=fullfile(root,'results','zinc');
panel([.09 .128 .372 .319],'\bf c\rm   Same 64 ions')
t=readtable(fullfile(folder,'fixed_ions.csv'));
a=strcmp(t.status,'shared');
h1=curve(t.GLMYgeo_error_A(a),'-',navy); h2=curve(t.centroid_error_A(a),'--',rust);
axis([0 1 0 1.025])
set(gca,'xtick',0:.2:1,'ytick',0:.25:1)
xlabel('Position error (Å)');ylabel('Fraction within error')
key([h1 h2],{'Refined','Centroid'},.014)
panel([.589 .128 .381 .319],'\bf d\rm   Same 80 predictions')
t=readtable(fullfile(folder,'fixed_tolerances.csv'));
plot([1 1],[0 90],':','color',gray,'LineWidth',.9)
h1=plot(t.radius_A,t.GLMYgeo_TP,'-','Color',navy,'linewidth',1.4);
h2=plot(t.radius_A,t.centroid_TP,'--','Color',rust,'linewidth',1.4);
plot(1,t.GLMYgeo_TP(t.radius_A==1),'o','color',navy,'markerfacecolor','w','markersize',4.2)
plot(1,t.centroid_TP(t.radius_A==1),'s','color',rust,'markerfacecolor','w','markersize',4.2)
set(gca,'xlim',[.22 2.02],'xtick',[.25 .5 1 1.5 2],'ylim',[24 79],'ytick',30:10:70)
xlabel('Matching tolerance (Å)');ylabel('Matched ions')
key([h1 h2],{'Refined','Centroid'},.014)
savepdf(f,out,'coordination')
end

function docking(root,out,navy,rust,gray)
folder=fullfile(root,'results','docking');
f=page(6.68,4.68);
data=readtable(fullfile(folder,'budget_sensitivity.csv'));
t=readtable(fullfile(folder,'top10_rmsd.csv'));
for j=1:2
 cols={navy,gray,rust};
 styles={'-','-.','--'};
 field={'descriptors','full','ftdmp'};
 modes={'bound','unbound'};
 titles={'\bf a\rm   Bound partners','\bf b\rm   Unbound partners'};
 panel([.092+.501*(j-1) .595 .374 .314],titles{j})
 v=data(strcmp(data.mode,modes{j}),:);
 ymax=[45 20];ymin=[25 0];
 plot([10 10],[ymin(j) ymax(j)],'-','Color',[.78 .79 .81])
 for k=1:3
   h(k)=stairs(v.top_k,v.(field{k}),styles{k},'color',cols{k},'linewidth',1.3);
 end
 plot([1 20],[1 1]*v.available(1),':','Color',gray,'linewidth',1.1)
 set(gca,'xlim',[1 20],'xtick',[1 5 10 15 20],'ylim',[ymin(j) ymax(j)])
 xlabel('Number of poses retained');ylabel('Targets solved')
 key(h,{'Direct','Composite','FTDMP'},.456)
 panel([.092+.501*(j-1) .126 .374 .265],['\bf ' char(98+j) '\rm   Best pose among ten'])
 a=t(strcmp(t.mode,modes{j}),:);
 plot([.73 66],[.73 66],'--','Color',[.28 .30 .33],'LineWidth',.8)
 plot([10 10],[.73 66],':','Color',[.48 .49 .51])
 plot([.73 66],[10 10],':','Color',[.48 .49 .51])
 p=a.ftdmp>10 & a.descriptors<=10;
 plot(a.ftdmp(~p),a.descriptors(~p),'o','color',navy,'MarkerFaceColor',[.83 .89 .93],'MarkerSize',4.6)
 plot(a.ftdmp(p),a.descriptors(p),'d','color',rust,'MarkerFaceColor',rust,'MarkerSize',4.2)
 ticks=[1 2 5 10 20 50];
 axis([.73 66 .73 66]);set(gca,'xscale','log','yscale','log','xtick',ticks,'ytick',ticks,'XminorTick','off','YminorTick','off')
 xlabel('FTDMP  RMSD (Å)');ylabel('Direct  RMSD (Å)')
end
savepdf(f,out,'docking')
end

function sensitivity(root,out,navy,rust,gray)
folder=fullfile(root,'results','rna');
s=readtable(fullfile(folder,'h1_sensitivity.csv'));
b=readtable(fullfile(folder,'matched_differences.csv'));
f=page(6.68,2.55);
titles={'\bf a\rm   Witness minus edge','\bf b\rm   Full descriptors minus control'};
sets={'CASP16','CASP15'};
cols={navy,rust}; sym={'o','s'};
for p=1:2
 if p==1
   panel([.144 .295 .33 .55],titles{p})
   labels={'|\rho|','Signed \rho','Kendall \tau_b','|\rho|, screened'};
   use=[-.115 .345];ticks=-.1:.1:.3;
 else
   panel([.645 .295 .318 .55],titles{p})
   labels={'Graph','Rips','Čech','Dowker','Lower star','GLMY'};
   use=[-.25 .48];ticks=-.2:.2:.4;
 end
 n=numel(labels);
 plot([0 0],[0 n+1],':','color',gray,'linewidth',.95);
 for j=1:2
   if p==1
     v=s(strcmp(s.edition,sets{j}),:);
     a=v(strcmp(v.cohort,'all'),:);
     d=v(strcmp(v.cohort,'no_cross_hits') & strcmp(v.metric,'abs_rho'),:);
     v=[a(strcmp(a.metric,'abs_rho'),:);a(strcmp(a.metric,'rho'),:);a(strcmp(a.metric,'tau_b'),:);d];
     mid=v.mean;
   else
     v=b(strcmp(b.edition,sets{j}) & strcmp(b.model,'descriptors'),:);
     mid=v.gain;
   end
   h(j)=intervals((1:n)+.29*(j-1.5),mid,v.low,v.high,cols{j},sym{j},'w');
 end
 set(gca,'ydir','reverse','ytick',1:n,'yticklabel',labels,'ylim',[.46 n+.54],'xlim',use,'xtick',ticks)
 if p==1, xlabel('Mean paired difference');else, xlabel('Mean difference in |\rho|');end
 key(h,sets,.01)
end
savepdf(f,out,'rna_controls')

folder=fullfile(root,'results','zinc');
s=readtable(fullfile(folder,'holdout_paired.csv'));
f=page(6.68,4.78);
here=fullfile(root,'figures');
panel([.015 .582 .225 .36],'\bf a\rm   12UM')
mol(here,'fingers',[1 950],[1 1000])
for i=1:2
 names={'zinc502','zinc503'}; heads={'\bf b\rm   Zn 502     0.291 Å','\bf c\rm   Zn 503     0.513 Å'};
 panel([.266+.365*(i-1) .582 .343 .36],heads{i})
 mol(here,names{i},[85 1715],[1 1100])
 if i==1
  tag(368,410,'His477',navy);tag(491,231,'His473',navy);tag(741,851,'Cys457',[.42 .26 .08]);tag(1412,622,'Cys460',[.42 .26 .08])
 else
  tag(439,214,'His445',navy);tag(1270,811,'His449',navy);tag(502,788,'Cys429',[.42 .26 .08]);tag(1180,210,'Cys432',[.42 .26 .08])
 end
end

titles={'\bf d\rm   All 32 structures','\bf e\rm   Ions found by both methods'};
a=sortrows(s(s.radius_A==1,:),'delta_F1');
for p=1:2
 panel([.15+.495*(p-1) .142 .325 .315],titles{p})
 plot([0 0],[0 8],':','color',gray,'linewidth',.95)
 if p==1
  intervals(1:7,a.delta_F1,a.delta_low,a.delta_high,navy,'o','w');
  set(gca,'xlim',[-.11 .89],'xtick',0:.2:.8);
  xlabel('F1 difference')
 else
  intervals(1:7,a.mean_paired_delta_A,a.mean_delta_low_A,a.mean_delta_high_A,rust,'s','w');
  set(gca,'xlim',[-.46 .26],'xtick',-.4:.2:.2)
  xlabel('Mean error difference (Å)')
 end
 set(gca,'ytick',1:7,'yticklabel',a.comparator,'ydir','reverse','ylim',[.4 7.6])
end
savepdf(f,out,'zinc_controls')
folder=fullfile(root,'results','docking');
s=readtable(fullfile(folder,'unbound_gains.csv'));
f=page(6.68,2.77);
panel([.023 .244 .435 .637],'\bf a\rm   Unbound 1AZP')
mol(fullfile(root,'figures'),'poses',[170 1480],[112 988])
panel([.598 .244 .366 .637],'\bf b\rm   First acceptable pose')
for i=1:height(s)
 plot([s.descriptors_first(i) s.ftdmp_first(i)],[i i],'-','color',[.67 .69 .71],'linewidth',.94)
end
plot([10 10],[0 10],':','color',gray,'linewidth',.8)
plot(s.descriptors_first,1:height(s),'o','color',navy,'markerfacecolor',navy,'markersize',4.1);
plot(s.ftdmp_first,1:height(s),'s','color',rust,'markerfacecolor','w','markersize',4.3);
set(gca,'ydir','reverse','ytick',1:9,'yticklabel',s.target,'ylim',[.34 9.66],'xlim',[-1 61],'xtick',[1 10 20 30 40 50 60])
xlabel('Rank in the candidate list')
axes('position',[.06 .07 .36 .08]);hold on; axis off
plot(.036,.5,'o','markerfacecolor',navy,'markersize',4.1,'color',navy,'linewidth',.9)
text(.095,.5,'Direct','fontsize',8);
plot(.565,.5,'s','markerfacecolor','w','markersize',4.3,'color',rust,'linewidth',.9)
text(.637,.5,'FTDMP','fontsize',8);axis([-.01 1 0 1])
savepdf(f,out,'pose_selection')
end
function f=page(w,h)
 f=figure('visible','off','color','w','Units','inches','Position',[.3 .3 w h],'PaperUnits','inches','PaperSize',[w h],'PaperPosition',[0 0 w h]);
 set(f,'defaultAxesFontName','Arial','defaultTextFontName','Arial','defaultAxesFontSize',8.15,'defaultAxesLineWidth',.65,'defaultAxesXColor',[.1 .1 .1],'defaultAxesYColor',[.1 .1 .1],'defaultTextColor',[.08 .09 .1],'defaultAxesLabelFontSizeMultiplier',1.04);
end

function panel(pos,heading)
 ax=axes('position',pos,'box','on','tickdir','in','ticklength',[.019 .019],'layer','top');
 hold on
 if ~isempty(heading)
   title(heading,'FontSize',9,'FontWeight','normal')
 end
 ax.TitleHorizontalAlignment='left';
end

function key(h,labels,where)
 ax=gca; old=ax.Position;
 l=legend(h,labels,'box','off','fontsize',7.8,'location','southoutside','orientation','horizontal');
 l.ItemTokenSize=[13 8];
 drawnow; l.Units='normalized'; xy=l.Position; ax.Position=old;
 if ischar(where), y=.008; else, y=where; end
 l.Position=[old(1)+old(3)/2-xy(3)/2 y xy(3:4)];
end

function savepdf(f,out,name)
 print(f,fullfile(out,[name '.pdf']),'-dpdf','-painters','-r600')
 close(f)
end

function tag(x,y,t,c)
 text(x,y,t,'color',c,'fontsize',7.9,'fontweight','normal','horizontalalignment','center')
end

function mol(here,name,xlimits,ylimits)
 im=imread(fullfile(here,[name '.png']));
 image(im)
 set(gca,'YDir','reverse','XLim',xlimits,'YLim',ylimits,'XTick',[],'YTick',[],'DataAspectRatio',[1 1 1],'LineWidth',.55);
end

function h=curve(v,linestyle,ink)
 y=(1:numel(v))'/numel(v);
 h=stairs([0;sort(v);1],[0;y;1],linestyle,'Color',ink,'LineWidth',1.35);
end

function h=intervals(y,v,lo,hi,c,m,fc)
 for i=1:numel(y)
    plot([lo(i) hi(i)],[y(i) y(i)],'-','color',c,'LineWidth',1.08)
 end
 h=plot(v,y,m,'markerfacecolor',fc,'color',c,'LineWidth',.9,'markersize',4.4);
end
