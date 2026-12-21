#!/usr/bin/env Rscript
# Run Rscript plot_figure5.R to draw from the bundled source data.
suppressPackageStartupMessages(library(grid))
out <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])))
args <- commandArgs(trailingOnly = TRUE)
src <- file.path(out, "source_data")
path <- function(ext) file.path(out, paste0("Figure5_A549_NR3C1", ext))
times <- c("0 h","1 h","3 h")
states <- gsub(" ", "", times)
arms <- c("clean","rna_shuffled")
genes <- c("FKBP5","SLC7A5")
comparisons <- c("0h_vs_1h","0h_vs_3h")
csv <- function(dir, file) read.csv(file.path(dir,file), stringsAsFactors = FALSE)

if (length(args) && !identical(args,"--preview")) stop("Only --preview is optional.")

a <- csv(src,"A_matched_refits.csv")
b <- csv(src,"B_refit_enrichment.csv")
cc <- csv(src,"C_matched_refits.csv")
d <- csv(src,"D_refit_percentiles.csv")
e <- csv(src,"D_external_evidence.csv")
all_tests <- csv(src,"B_all_24_tests.csv")
# Cross-check all enrichment tests, including those not displayed in panel B.
with(all_tests, {
  one.sided <- phyper(HC_Supported-1,background_supported,background_n-background_supported,HC_N,lower.tail=FALSE)
  stopifnot(length(one.sided)==24L, all(abs(one.sided-Fisher_P)<1e-12),
            all(abs(p.adjust(one.sided,method="BH")-Fisher_FDR_BH)<1e-12))
})
stopifnot(all(b$arm=="clean"),all(d$arm=="clean"), nrow(a)==6L, setequal(a$arm,arms), setequal(a$state,states),
          all(table(a$arm,a$state)==1), all(a$n_candidates==1244), all(a$n_supported==17),
          all(a$view=="all"), all(a$ap>0 & a$ap<.16),
          nrow(b)==6L, all(table(b$Evidence,b$State)==1L),
          all(abs(b$HC_Lift-b$HC_Supported/b$HC_N*b$background_n/b$background_supported)<1e-6),
          nrow(cc)==4L, setequal(cc$arm,arms), setequal(cc$contrast,comparisons),
          all(table(cc$arm,cc$contrast)==1L), nrow(d)==60L,
          setequal(d$Target,genes), setequal(d$State,times),
          all(table(d$Target,d$State,d$Member)==1L), all(d$Percentile>=.5 & d$Percentile<=1),
          nrow(e)==6L, all(table(e$Target,e$Evidence)==1L))

W <- 178
H <- 128
trim_top <- 8
ink <- "#202832"
muted <- "#45525F"
grid.col <- "#E0E6EB"
blue <- "#326E9D"
orange <- "#B46A32"
plum <- "#986084"
green <- "#4A876D"
tcol <- c(blue, orange, green)
acol <- c(blue,plum)
mm <- function(x) unit(x,"mm")
yy <- function(y) mm(H+trim_top-y)
lab <- function(text,x,y,sz=7.5,bold=FALSE,align="centre",col=ink,rot=0) {
  grid.text(text,mm(x),yy(y),rot=rot,just=c(align,"centre"),
            gp=gpar(fontsize=sz,fontfamily="Arial",fontface=if(bold) "bold" else "plain",
                    lineheight=1.02,col=col))
}
seg <- function(x,y,x2,y2,col=ink,lwd=.72,lty=1) {
  grid.segments(mm(x),yy(y),mm(x2),yy(y2),gp=gpar(col=col,lwd=lwd,lty=lty,lineend="butt"))
}
rect <- function(x,y,w,h,fill,col=NA,lwd=.8) {
  grid.rect(mm(x),yy(y),width=mm(w),height=mm(h),gp=gpar(fill=fill,col=col,lwd=lwd))
}
dot <- function(x,y,size,col,border=NA,lwd=1) {
  grid.circle(mm(x),yy(y),r=mm(size/2),gp=gpar(fill=col,col=border,lwd=lwd))
}
panel <- function(letter,title,x,y) {
  lab(letter,x,y,10,TRUE,"left")
  lab(title,x+6,y,8.7,TRUE,"left")
}
panel.a <- function() {
  panel("A","NR3C1 target ranking",3,12.2)
  left <- 16
  right <- 85
  y <- function(v) 57-v/.16*36
  ticks <- seq(0,.16,.04)
  seg(left,y(ticks),right,y(ticks),grid.col,.55)
  seg(left-.9,y(ticks),left,y(ticks))
  lab(sprintf("%.2f",ticks),left-1.8,y(ticks),7.1,align="right")
  lab("Average precision",4.4,39,7.8,rot=90)
  x0 <- left+(seq_len(3)-.5)*(right-left)/3
  for(i in 1:2) {
    aa <- a[a$arm==arms[i],]
    ap <- aa$ap[match(states,aa$state)]
    x <- x0 + c(-5.25,5.25)[i]
    rect(x,(57+y(ap))/2,9.2,57-y(ap),acol[i])
    rect(x,y(ap)-2.4,9.3,3.0,"white")
    lab(sprintf("%.4f",ap),x,y(ap)-2.4,7.05)
  }
  y0 <- y(a$n_supported[1]/a$n_candidates[1])
  seg(left,y0,right,y0,"white",1.6)
  seg(left,y0,right,y0,ink,.95,"42")
  seg(left,19,left,57)
  seg(left,57,right,57)
  lab(times,x0,60.1,7.6)
  rect(c(5.6,28.3),66,4.3,2.6,acol)
  lab(c("Intact RNA","Shuffled RNA"),c(9.1,31.8),66,7.35,align="left")
  seg(52.6,66,58,66,ink,.95,"42")
  lab(sprintf("Prevalence (%.2f%%)",100*a$n_supported[1]/a$n_candidates[1]),59.5,66,7.35,align="left")
}
panel.b <- function() {
  panel("B","High-confidence targets outside the training prior",92,12.2)
  x <- function(v) 123+(v-1)*40/15
  ticks <- c(1,4,8,12,16)
  y <- c(22,28,34,41.5,47.5,53.5)
  groups <- c("Strict GR ChIP","ChIP + perturbation")
  key <- paste(rep(groups,each=3),times)
  z <- b[match(key,paste(b$Evidence,b$State)),]
  stopifnot(!anyNA(z),all(z$HC_Lift<16 & z$HC_Lift>1))
  lab("Fold enrichment",143,17.1,7.4,TRUE)
  lab("Hits",170.5,17.1,7.4,TRUE)
  seg(x(ticks[-1]),19.8,x(ticks[-1]),57,grid.col,.55)
  seg(x(1),19.8,x(1),57,muted,.7,"33")
  seg(92,37.75,175,37.75,grid.col,.55)
  lab("Strict GR\nChIP",102,28,7.45,TRUE)
  lab("ChIP +\nperturbation",102,47.5,7.45,TRUE)
  lab(rep(times,2),120.3,y,7.35,align="right")
  seg(x(1),y,x(z$HC_Lift),y,"#ACBBC6",1.3)
  dot(x(z$HC_Lift),y,2.6,ifelse(z$Fisher_FDR_BH<.05,rep(tcol,2),"white"),rep(tcol,2),1)
  label.x <- x(z$HC_Lift)+2.35
  label.w <- ifelse(z$HC_Lift<10,5.35,6.8)
  rect(label.x+label.w/2-.15,y,label.w,3.1,"white")
  lab(sprintf("%.2f",round(z$HC_Lift+1e-10,2)),label.x,y,7.15,align="left")
  lab(sprintf("%d/%d",z$HC_Supported,z$HC_N),170.5,y,7.2)
  seg(x(1),57,x(16),57)
  seg(x(ticks),57,x(ticks),57.85)
  lab(ticks,x(ticks),60.2,7.2)
  dot(c(111,139.3),66,2.4,c(muted,"white"),muted,.9)
  lab(c("FDR < 0.05","FDR \u2265 0.05"),c(114,142.3),66,7.35,align="left")
}
panel.c <- function() {
  panel("C","Cross-state rank agreement",3,74)
  centers <- c(51.3,73.9)
  yc <- c(89,98.2,109.6,118.8)
  lab(c("All edges","NR3C1 edges"),3.4,c(93.6,114.2),7.6,TRUE,"left")
  lab(rep(c("0 h vs 1 h","0 h vs 3 h"),2),38.4,yc,7.35,align="right")
  grad <- colorRampPalette(c("#F4F7FA","#CADDEB","#7DA6C3","#28567D"))(301)
  key <- function(v) grad[1+round((v-.97)*10000)]
  for(i in 1:2) {
    z <- cc[cc$arm==arms[i],]
    z <- z[match(comparisons,z$contrast),]
    rho <- c(z$global_rho,z$nr3c1_rho)
    stopifnot(all(rho >= .97 & rho <= 1))
    lab(c("Intact RNA","Shuffled RNA")[i],centers[i],81,7.55,TRUE)
    rect(centers[i],yc,22.2,8.85,key(rho))
    lab(sprintf("%.4f",rho),centers[i],yc,8.0,col=ifelse(rho >=.992,"white",ink))
  }
  seg(3.4,103.9,85,103.9,grid.col,.55)
  lab("Spearman\u2019s \u03c1",36,128.1,7.6,TRUE,"right")
  grid.raster(as.raster(matrix(grad,nrow=1)),mm(61.5),yy(128.1),width=mm(44),height=mm(2.5),interpolate=TRUE)
  xx <- seq(39.5,83.5,length.out=4)
  seg(xx,129.35,xx,130,muted,.6)
  lab(sprintf("%.2f",seq(.97,1,.01)),xx,132,7.0)
}
panel.d <- function() {
  panel("D","Held-out NR3C1 targets",92,74)
  x0 <- c(123.3,158)
  y <- function(p) 109-(p-.5)*48
  ticks <- seq(.5,1,.1)
  lab(genes,x0,81,7.8,TRUE)
  lab("Within-TF percentile",93.6,97,7.6,rot=90)
  lab(sprintf("%.0f",ticks*100),104,y(ticks),7.1,align="right")
  seg(105.5,y(ticks),174.5,y(ticks),grid.col,.55)
  seg(105.5,y(.95),174.5,y(.95),muted,.8,"43")
  seg(105.5,84,105.5,109)
  seg(105.5,109,174.5,109)
  seg(140,84,140,109,grid.col,.55)
  for (i in 1:2) {
    xx <- x0[i]+c(-10,0,10)
    lab(times,xx,112,7.3)
    for (j in 1:3) {
      v <- sort(d$Percentile[d$Target==genes[i] & d$State==times[j]])
      q <- quantile(v,c(.25,.5,.75),names=FALSE)
      w <- range(v[v>=q[1]-1.5*diff(q[c(1,3)]) & v<=q[3]+1.5*diff(q[c(1,3)])])
      x <- xx[j]
      seg(x,y(w[1]),x,y(w[2]),tcol[j],.8)
      seg(x-1.35,y(w),x+1.35,y(w),tcol[j],.8)
      rect(x,mean(y(q[c(1,3)])),5.8,diff(y(q[c(3,1)])),c("#E1EDF6","#FAECDF","#E3F0E9")[j],tcol[j],.8)
      seg(x-2.9,y(q[2]),x+2.9,y(q[2]),tcol[j],1.15)
      # Pack tied ranks horizontally without changing their percentiles.
      offsets <- numeric(length(v))
      slots <- c(0,as.vector(rbind(-(1:4),1:4))) * .99
      for (k in seq_along(v)) {
        prev <- seq_len(k-1L)
        free <- vapply(slots,function(s)
          all((offsets[prev]-s)^2+(y(v[prev])-y(v[k]))^2 >= .97^2),logical(1))
        offsets[k] <- slots[which(free)[1]]
      }
      stopifnot(all(is.finite(offsets)))
      dot(x+offsets,y(v),.99,tcol[j],"white",.25)
    }
  }
  rows <- c("ChIP","DEX","Perturbation")
  ys <- c(118.2,124.8,131.4)
  lab(rows,109.7,ys,7.1,align="right")
  for(i in 1:2) {
    z <- e[e$Target==genes[i],]
    yes <- as.logical(z$Supported[match(rows,z$Evidence)])
    stopifnot(!anyNA(yes))
    rect(c(125.3,158)[i],ys,28.5,6.2,ifelse(yes,"#D1E6DE","#EFF1F3"))
    lab(ifelse(yes,"Yes","No"),c(125.3,158)[i],ys,7.3,TRUE,col=ifelse(yes,"#214E40",muted))
  }
}
draw <- function() {
  grid.newpage()
  panel.a()
  panel.b()
  panel.c()
  panel.d()
}
export <- function(device,...) {
  device(...,width=W/25.4,height=H/25.4)
  on.exit(dev.off())
  draw()
}
export(ragg::agg_png,filename=path("_preview.png"),units="in",res=180,background="white")
if (!identical(args,"--preview")) {
  export(cairo_pdf,filename=path(".pdf"),family="Arial",bg="white")
  export(svglite::svglite,file=path(".svg"),bg="white")
  export(ragg::agg_tiff,filename=path(".tif"),units="in",res=1200,background="white",compression="lzw")
}
message("Matched refits: A/C both arms, B/D intact RNA. ",W," x ",H," mm.")
