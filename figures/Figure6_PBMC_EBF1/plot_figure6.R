#!/usr/bin/env Rscript
# Rscript plot_figure6.R [--preview]
suppressPackageStartupMessages(library(grid))
args <- commandArgs(trailingOnly = TRUE)
out <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(), value=TRUE)[1])))
src <- file.path(out,"source_data")
prefix <- file.path(out,"Figure6_PBMC_EBF1")
read <- function(f) read.csv(f,stringsAsFactors=FALSE)
files <- file.path(src,c("A_umap.csv","B_regulators.csv","C_ebf1_targets.csv",
                         "D_ebf1_go.csv","E_matched.csv","F_regression.csv"))
views <- c("all","prior_unseen")
models <- c("crude","three_factors_plus_degree")
cell <- c("B","CD4")
shared <- c("CTCF","BCL6","CREBBP")
# Selected regulators are grouped by cell type.
focus <- list(c(shared,"POU2AF1","SPI1","POU2F2","EBF1","BACH2","FOXO1"),
              c(shared,"CEBPB","ETS1","FOSL2","BATF","JUNB","IRF4"))
umap <- read(files[1])
a <- read(files[2])
b <- read(files[3])
go <- read(files[4])
m <- read(files[5])
d <- read(files[6])
if (length(args) && !identical(args,"--preview")) stop("Unexpected arguments")
b$CisSupported <- as.logical(b$CisSupported)
stopifnot(!anyDuplicated(umap$cell),nrow(umap)==10739,all(is.finite(umap$UMAP1)),
          all(is.finite(umap$UMAP2)),nrow(go)==3,all(go$TF1=="EBF1"),all(go$CellType=="B"),
          all(go$RawForegroundSize==nrow(b)),all(go$FDR<.05),
          all(abs(go$FoldEnrichment-go$GeneRatio/go$BackgroundRatio)<1e-6))
stopifnot(nrow(a)==18,all(a$OutDegree==a$RecoveredPriorOutEdges+a$PriorUnseenOutEdges),
          nrow(b)==210,!anyDuplicated(b$Target),all(b$ModuleRank==1:210),
          all(diff(b$EnsembleMean)<=0),all(b$TrainingPriorEdge %in% 0:1),
          all(b$contacts[b$CisSupported]>0),sum(b$CisSupported)==158,
          nrow(m)==2, setequal(m$view,views), nrow(d)==4, all(table(d$view,d$adjustment)==1))
for(i in 1:2) stopifnot(setequal(a$TF[a$CellType==cell[i]],focus[[i]]))
eb <- subset(a,CellType=="B" & TF=="EBF1")
stopifnot(nrow(eb)==1,eb$OutDegree==nrow(b),eb$PriorUnseenOutEdges==sum(!b$TrainingPriorEdge))
m <- m[match(views,m$view),]
d <- d[match(paste(rep(views,each=2),models),paste(d$view,d$adjustment)),]
stopifnot(!anyNA(m),!anyNA(d),all(d$n==rep(m$n_candidates,each=2)),
          all(d$ci_low>0.25 & d$ci_high<12),all(d$ci_low<d$OR & d$OR<d$ci_high),
          all(m$matched_supported_fg-m$matched_supported_bg==m$discordant_fg_only-m$discordant_bg_only),
          all(m$matched_p<=m$matched_q),all(m$pairs<=m$foreground))
for(i in 1:2) {
  g <- if(i==1) b else b[b$TrainingPriorEdge==0,]
  stopifnot(sum(g$contacts>0)==m$foreground[i],sum(g$CisSupported)==m$foreground_supported[i],
            abs(binom.test(m$discordant_fg_only[i],m$discordant_fg_only[i]+m$discordant_bg_only[i])$p.value -
                m$matched_p[i])<1e-9)
}

W <- 178
H <- 177
ink <- "#202832"
muted <- "#45525F"
rule <- "#DFE6EC"
blue <- "#326E9D"
teal <- "#44836C"
plum <- "#986084"
orange <- "#C0803D"
grey <- "#D8E0E7"
mm <- function(v) unit(v,"mm")
yy <- function(y) mm(H-y)
lab <- function(txt,x,y,sz=7.35,bold=FALSE,align="centre",col=ink,rot=0) {
  grid.text(txt,mm(x),yy(y),just=c(align,"centre"),rot=rot,
    gp=gpar(fontsize=sz,fontfamily="Arial",fontface=if(bold) "bold" else "plain",
            col=col,lineheight=1.03))
}
seg <- function(x,y,u,v,col=ink,lwd=.7,lty=1) {
  grid.segments(mm(x),yy(y),mm(u),yy(v),gp=gpar(col=col,lwd=lwd,lty=lty,lineend="butt"))
}
box <- function(x,y,w,h,fill) {
  grid.rect(mm(x),yy(y),mm(w),mm(h),gp=gpar(fill=fill,col=NA))
}
panel <- function(id,title,x,y) {
  lab(id,x,y,10,TRUE,"left")
  lab(title,x+6,y,8.7,TRUE,"left")
}
key <- function(x,y,col,txt) {
  box(x,y,3.6,2.5,col)
  lab(txt,x+3.1,y,7.1,align="left")
}
panel.a <- function() {
  panel("A","PBMC cell types",3,4.5)
  pal <- c(B=blue,CD4=plum,CD8="#82B7DA",CD14="#D79445",DC="#685F97",NK=teal,Other="#AEB5BF")
  legend <- c("B cells","CD4 T cells","CD8 T cells","CD14 monocytes",
              "Dendritic cells","NK cells","Other cells")
  stopifnot(setequal(names(pal),umap$cell_type))
  zx <- range(umap$UMAP1)
  zy <- range(umap$UMAP2)
  k <- min(45/diff(zx),44.5/diff(zy))
  xp <- function(v) 31.8+k*(v-mean(zx))
  yp <- function(v) 31.6-k*(v-mean(zy))
  col <- adjustcolor(pal[umap$cell_type],alpha.f=.80)
  grid.circle(mm(xp(umap$UMAP1)),yy(yp(umap$UMAP2)),r=mm(.155),
              gp=gpar(col=NA,fill=col))
  seg(8.5,8.8,8.5,55.3)
  seg(8.5,55.3,55,55.3)
  lab("UMAP 1",31.8,60,7.6)
  lab("UMAP 2",4.1,32,7.6,rot=90)
  y <- seq(14,50,6)
  grid.circle(mm(58.1),yy(y),r=mm(1.03),gp=gpar(fill=pal,col=NA))
  lab(legend,60.7,y,7.2,align="left")
}
panel.b <- function() {
  panel("B","Representative regulators",92,4.5)
  for(i in 1:2) {
    z <- subset(a,CellType==cell[i])
    z <- z[order(-z$OutDegree),]
    L <- c(107.3,150)[i]
    R <- L+24.1
    col <- c(blue,plum)[i]
    y <- seq(15.4,49.0,length.out=nrow(z))
    x <- function(k) L+k/1500*(R-L)
    lab(c("B cells","CD4 T cells")[i],L+5,10.1,7.7,TRUE,col=col)
    ticks <- c(0,750,1500)
    seg(x(ticks),13.4,x(ticks),51.5,rule,.6)
    lab(z$TF,L-1.3,y,7.05,align="right")
    w <- x(z$OutDegree)-L
    box(L+w/2,y,w,2.35,col)
    seg(L,51.5,R,51.5)
    seg(L,13.4,L,51.5)
    seg(x(ticks),51.5,x(ticks),52.3)
    lab(c("0","750","1,500"),x(ticks),54.8,7.05)
  }
  lab("Number of predicted targets",134,60,7.6)
}
panel.c <- function() {
  panel("C","Cis support for B-cell EBF1 targets",3,67)
  lab(sprintf("All targets: %d/%d (%.1f%%)",sum(b$CisSupported),nrow(b),
              mean(b$CisSupported)*100),45,73.5,7.65)
  # One tile per gene; retain the score order within each subset.
  for(i in 1:2) {
    s <- b[b$TrainingPriorEdge==(2-i),]
    mid <- c(24,66)[i]
    idx <- seq_len(nrow(s))-1L
    status <- ifelse(s$CisSupported,teal,ifelse(s$contacts>0,orange,grey))
    lab(c("In prior","Prior-unseen")[i],mid,79,7.6,TRUE)
    box(mid+(idx%%15-7)*2.35,83.5+idx%/%15*2.35,2.04,2.04,status)
    lab(sprintf("%d/%d (%.1f%%)",sum(s$CisSupported),nrow(s),100*mean(s$CisSupported)),
        mid,104.4,7.5,TRUE)
  }
  key(6,110.8,teal,"Cis support")
  key(28.5,110.8,orange,"Contact only")
  key(53.2,110.8,grey,"No recorded contact")
}
panel.d <- function() {
  panel("D","GO enrichment in the EBF1 module",92,67)
  ids <- c("GO:0045087","GO:0051607","GO:0042127")
  z <- go[match(ids,go$GO_ID),]
  stopifnot(!anyNA(z$FoldEnrichment),all(z$FoldEnrichment>1 & z$FoldEnrichment<5))
  x <- function(v) 125+(v-1)*7.2
  y <- c(81.5,91.5,101.5)
  terms <- c("Innate immune\nresponse","Defense response\nto virus",
             "Regulation of cell\npopulation proliferation")
  lab(c("Fold enrichment","Genes","FDR"),c(139.4,161,172),73.5,7.2,TRUE)
  lab(terms,121.9,y,7.1,align="right")
  seg(x(2:5),77,x(2:5),106.5,rule,.55)
  seg(x(1),77,x(1),106.5,muted,.8,"33")
  seg(x(1),y,x(z$FoldEnrichment),y,"#9BBBAD",1.4)
  grid.circle(mm(x(z$FoldEnrichment)),yy(y),r=mm(1.25),gp=gpar(col=NA,fill=teal))
  box(x(z$FoldEnrichment)+5,y,6.6,3.5,"white")
  lab(sprintf("%.2f",z$FoldEnrichment),x(z$FoldEnrichment)+5,y,7.05)
  lab(z$QueryOverlap,161,y,7.2)
  lab(sprintf("%.3f",z$FDR),172,y,7.05)
  seg(x(1),106.5,x(5),106.5)
  seg(x(1:5),106.5,x(1:5),107.4)
  lab(1:5,x(1:5),110.2,7.15)
}
panel.e <- function() {
  panel("E","EBF1 targets and matched controls",3,67)
  key(20,73.6,blue,"SPARK-GRN")
  key(50,73.6,"#96A6B6","Matched controls")
  L <- 15.3
  R <- 85
  mids <- c(33.1,67.1)
  y <- function(k) 111.7-k*.286
  ticks <- seq(0,100,25)
  lab("Cis support (%)",4,97.4,7.6,rot=90)
  seg(L,y(ticks),R,y(ticks),rule,.55)
  lab(ticks,L-1.6,y(ticks),7.1,align="right")
  seg(L-.75,y(ticks),L,y(ticks))
  for(i in 1:2) {
    counts <- c(m$matched_supported_fg[i],m$matched_supported_bg[i])
    pct <- counts/m$pairs[i]*100
    centers <- mids[i]+c(-6.9,6.9)
    box(centers,(y(pct)+y(0))/2,12.3,y(0)-y(pct),c(blue,"#96A6B6"))
    lab(sprintf("%.1f%%",pct),centers,y(pct)-2.3,7.2,TRUE)
    lab(sprintf("%d/%d",counts,m$pairs[i]),centers,106.8,7.05,TRUE,
        col=c("white",ink))
    lab(c("All targets","Prior-unseen")[i],mids[i],115.3,7.45,TRUE)
    lab(sprintf("+%.1f pp, q = %.4f",pct[1]-pct[2],m$matched_q[i]),mids[i],120.6,7.05)
  }
  seg(L,y(100),L,y(0))
  seg(L,y(0),R,y(0))
}
panel.f <- function() {
  panel("F","Cis support and EBF1 module selection",92,67)
  mark <- function(x,y,adjusted) {
    grid.points(mm(x),yy(y),pch=if(adjusted) 18 else 1,size=mm(if(adjusted) 4 else 3.2),
                gp=gpar(col=if(adjusted) blue else muted,lwd=1.05))
  }
  mark(108,73.6,FALSE)
  mark(141,73.6,TRUE)
  lab(c("Unadjusted","Adjusted"),c(111,144),73.6,7.3,align="left")
  x <- function(k) 115+log(k/.25)/log(12/.25)*37
  ticks <- c(.25,.5,1,2,5,10)
  ys <- c(84,91,101,108)
  seg(x(ticks),80,x(ticks),111.7,rule,.55)
  seg(x(1),80,x(1),111.7,muted,.78,"33")
  seg(92,96,175,96,rule,.6)
  lab(c("All eligible","Prior-unseen"),102.6,c(85.2,102.2),7.15,TRUE)
  lab(sprintf("n = %s",prettyNum(m$n_candidates,big.mark=",")),102.6,c(89.8,106.8),7.05,col=muted)
  lab("OR (95% CI)",164.4,78.6,7.15,TRUE)
  for(i in 1:4) {
    adj <- d$adjustment[i]==models[2]
    col <- if(adj) blue else muted
    left <- x(d$ci_low[i])
    right <- x(d$ci_high[i])
    seg(left,ys[i],right,ys[i],col,1.15)
    seg(c(left,right),ys[i]-1,c(left,right),ys[i]+1,col,.78)
    box(x(d$OR[i]),ys[i],2,1.95,"white")
    mark(x(d$OR[i]),ys[i],adj)
    lab(sprintf("%.2f (%.2f\u2013%.2f)",d$OR[i],d$ci_low[i],d$ci_high[i]),
        164.4,ys[i],7.05,col=col)
  }
  seg(x(.25),111.7,x(12),111.7)
  seg(x(ticks),111.7,x(ticks),112.5)
  lab(ticks,x(ticks),115.5,7)
  lab("Odds ratio (log scale)",133.5,120.6,7.55)
}
export <- function(device,...) {
  device(...,width=W/25.4,height=H/25.4)
  on.exit(dev.off())
  grid.newpage()
  panel.a()
  panel.b()
  panel.c()
  panel.d()
  pushViewport(viewport(y=mm(-51),just="bottom"))
  panel.e()
  panel.f()
  popViewport()
}
export(ragg::agg_png,filename=paste0(prefix,"_preview.png"),units="in",res=180,background="white")
if (!identical(args,"--preview")) {
  export(cairo_pdf,filename=paste0(prefix,".pdf"),family="Arial",bg="white")
  export(svglite::svglite,file=paste0(prefix,".svg"),bg="white")
  export(ragg::agg_tiff,filename=paste0(prefix,".tif"),units="in",res=1200,background="white",compression="lzw")
}
message("Verified ",nrow(b)," EBF1 targets, ",paste(m$pairs,collapse="/")," matched pairs; ",W," x ",H," mm.")
