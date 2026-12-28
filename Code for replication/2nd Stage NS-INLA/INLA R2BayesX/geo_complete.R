# 5 x 3 Poisson example. Source this file once after loading INLA and Matrix.
# geo <- read_geo(dir_path)  # extracted folder containing manifest.json
# fit <- fit_ns_inla(dir_path, smooth_rows=TRUE)  # full NS design
# effects <- recover_ns_effects(fit)
# Optional independent INLA comparison, requiring GCC (Rtools on Windows)
# fit_inla <- fit_geo_inla(geo, isotropic=FALSE)
# fit_inla_iso <- fit_geo_inla(geo, isotropic=TRUE)
# comparison <- assess_geo(dir_path, fit, fit_inla, iso=fit_inla_iso, truth=truth)
# See the end of the file for the standalone anisotropic model in C.
# The Poisson offset is already log(E). The model uses it once.
# Optional BayesX fit after library(R2BayesX)
# rookMap <- geo$graph
# fit_bayesx <- fit_geo_bayesx(geo)
# comparison <- assess_geo(dir_path,fit,fit_inla,fit_bayesx,iso=fit_inla_iso,truth=truth)
# Poisson, one x2 smooth, three fixed effects, free anisotropy in Python.
# Evidence is raw. Check intrinsic spatial normalization before absolute comparisons.

prepare_spline_coordinates <- function(geo) {
  m <- nrow(geo$K)
  j <- 3+seq_len(m)
  A <- as.matrix(geo$A[1:2,j,drop=FALSE])
  K <- as.matrix(geo$K)
  B <- as.matrix(geo$F[,j,drop=FALSE])
  qrA <- qr(t(A))
  stopifnot(m>2,qrA$rank==2, ncol(geo$F)==3+m+nrow(geo$K0))
  V <- qr.Q(qrA,complete=TRUE)[,3:m,drop=FALSE]
  N <- V %*% backsolve(chol(crossprod(V,K%*%V)),diag(m-2))
  stopifnot(max(abs(A%*%N))<1e-8,max(abs(crossprod(N,K%*%N)-diag(m-2)))<1e-7)
  geo$C <- list(X=as.matrix(geo$F[,1:3]),B=B,W=B%*%N,N=N,P=ncol(N))
  geo
}

read_geo <- function(dir_path) {
  if (!file.exists(file.path(dir_path,"manifest.json")))
    stop("Point dir_path at the extracted folder containing manifest.json and structure/.")
  meta <- jsonlite::fromJSON(file.path(dir_path,"manifest.json"))
  path <- function(x) file.path(dir_path,"structure",x)
  mat <- function(x) as(Matrix::readMM(path(x)), "CsparseMatrix")
  obs <- read.csv(path("observations.csv"))
  F <- mat("F.mtx")
  A <- as.matrix(mat("A.mtx"))
  K <- mat("K_smooth_1.mtx")
  K0 <- mat("K_spatial_0.mtx")
  K1 <- mat("K_spatial_1.mtx")
  sp <- meta$spatial
  m <- nrow(K); g <- nrow(K0)
  stopifnot(meta$family=="poisson", sp$kind=="anisotropic",is.null(sp$fixed_value),
            identical(meta$fixed_effects,c("Intercept","x1","x2")),
            nrow(meta$smooths)==1, meta$smooths$name=="x2",
            nrow(F)==nrow(obs),ncol(F)==3+m+g, all(dim(A)==c(3,ncol(F))),
            prod(sp$grid)==g,all(F[,1]==1),all(is.finite(obs$offset)))
  df <- data.frame(y=obs$y,x1=as.numeric(F[,2]),x2=as.numeric(F[,3]),
                   area=obs$spatial_column_1based,logexp=obs$offset)
  # At a=1 the exported precision is the unweighted rook graph Laplacian.
  gr <- as.matrix(K0+K1)
  stopifnot(all(rowSums(gr)==0),all(gr[row(gr)!=col(gr)] %in% c(0,-1)))
  dimnames(gr) <- list(as.character(seq_len(g)),as.character(seq_len(g)))
  class(gr) <- "gra"
  prepare_spline_coordinates(list(meta=meta,df=df,F=F,A=A,K=K,K0=K0,K1=K1,graph=gr))
}

# Half-normal prior on SD, converted to t=log(precision) with Jacobian.
.geo_prior <- function(s) {
  list(prec=list(initial=-2*log(s),fixed=FALSE,
    prior=sprintf("expression: z = theta; lp = -0.5*z - 0.5*exp(-z)/%.17g - %.17g; return(lp);",
                  s^2,log(s*sqrt(2*pi)))))
}

.geo_aniso <- function(cmd=c("graph","Q","mu","initial","log.norm.const",
                             "log.prior","quit"),theta=NULL) {
  a <- function() bounds[1]+diff(bounds)*stats::plogis(theta[2])
  graph <- function() abs(K0)+abs(K1)
  Q <- function() exp(theta[1])*(K0+a()*K1)
  mu <- function() numeric(0)
  initial <- function() c(-2*log(s),0)
  log.norm.const <- function() {
    ev <- outer(a()*er,(2-a())*ec,"+")
    0.5*(sum(log(ev[-1]))+(length(ev)-1)*(theta[1]-log(2*pi)))
  }
  log.prior <- function() {
    # logit of rescaled Beta, including the logit Jacobian
    t <- theta[1]; z <- theta[2]
    -0.5*t-exp(-t)/(2*s^2)-log(s*sqrt(2*pi)) +
      shapes[1]*stats::plogis(z,log.p=TRUE)+
      shapes[2]*stats::plogis(-z,log.p=TRUE)-lbeta(shapes[1],shapes[2])
  }
  quit <- function() invisible(NULL)
  do.call(match.arg(cmd),list())
}

fit_geo_inla <- function(geo,isotropic=FALSE,verbose=FALSE,
                         engine=c("cgeneric","rgeneric")) {
  engine <- match.arg(engine)
  meta <- geo$meta; sp <- meta$spatial
  sdprior <- function(k) {
    pr <- meta$prior_variances[[k]]
    if (!identical(pr$family,"half_normal_sd")) stop("Expected half_normal_sd for ",k)
    pr$x
  }
  sf <- sdprior("tau2_x2"); sg <- sdprior("tau_gamma2")
  geo <- prepare_spline_coordinates(geo)
  m <- geo$C$P
  g <- nrow(geo$K0)
  spatial_cols <- ncol(geo$F)-g+seq_len(g)
  Fnew <- cbind(Matrix::Matrix(geo$C$X,sparse=TRUE),
                Matrix::Matrix(geo$C$W,sparse=TRUE),
                geo$F[,spatial_cols,drop=FALSE])
  d <- ncol(Fnew)
  j <- 3+seq_len(m); h <- 3+m+seq_len(g)
  dat <- list(y=geo$df$y,b0=as.numeric(seq_len(d)==1),
              x1=as.numeric(seq_len(d)==2),x2=as.numeric(seq_len(d)==3),
              smooth_id=replace(rep(NA_integer_,d),j,seq_len(m)),
              area_id=replace(rep(NA_integer_,d),h,seq_len(g)))

  ag <- list(A=geo$A[3,spatial_cols,drop=FALSE],e=0)
  hf <- .geo_prior(sf)
  if (isotropic) {
    Kg <- geo$K0+geo$K1; hg <- .geo_prior(sg)
    form <- y ~ -1+b0+x1+x2+
      f(smooth_id,model="iid",hyper=hf,constr=FALSE)+
      f(area_id,model="generic0",Cmatrix=Kg,hyper=hg,rankdef=1,constr=FALSE,extraconstr=ag)
  } else {
    if (engine=="cgeneric") {
      spatial_rg <- .geo_cmodel(geo,sg)
    } else {
      # Original reference implementation for compatible embedded R runtimes.
      eig <- function(n) 2-2*cos(pi*(seq_len(n)-1)/n)
      spatial_rg <- INLA::inla.rgeneric.define(.geo_aniso,K0=geo$K0,K1=geo$K1,
         er=eig(sp$grid[1]),ec=eig(sp$grid[2]),bounds=sp$bounds,shapes=sp$beta_shapes,s=sg)
    }
    form <- y ~ -1+b0+x1+x2+
      f(smooth_id,model="iid",hyper=hf,constr=FALSE)+
      f(area_id,model=spatial_rg,rankdef=1,constr=FALSE,extraconstr=ag)
  }
  fixed <- c("b0","x1","x2")
  ans <- INLA::inla(form,data=dat,family="poisson",offset=geo$df$logexp,
    control.fixed=list(mean=setNames(as.list(meta$beta_mean),fixed),
                       prec=setNames(as.list(1/meta$beta_sd^2),fixed)),
    control.predictor=list(A=Fnew,compute=TRUE,link=1),
    control.inla=list(strategy="simplified.laplace",int.strategy="ccd"),
    inla.mode="classic",verbose=verbose)
  attr(ans,"geo_transform") <- geo$C$N
  ans
}

# Isotropic benchmark: BayesX uses its own spline, centering and priors.
# The centered P-spline includes a linear trend. Compare total x2 effects.
fit_geo_bayesx <- function(geo,iterations=52000L,burnin=12000L,step=10L,seed=2026L) {
  if (!identical(get0("rookMap",envir=.GlobalEnv),geo$graph))
    stop("First run rookMap <- geo$graph in your R console.")
  stopifnot(nrow(geo$K)==27,geo$meta$smooths$degree==3,iterations>burnin,step>0)
  R2BayesX::bayesx(y ~ x1 + sx(x2,bs="ps",degree=3,order=2,knots=25) +
                    sx(area,bs="mrf",map=rookMap),
    data=geo$df,offset=logexp,family="poisson",method="MCMC",
    iterations=iterations,burnin=burnin,step=step,seed=seed)
}

.geo_stat <- function(x,w) {
  stopifnot(length(x)==length(w),all(is.finite(c(x,w))),all(w>=0),sum(w)>0)
  i <- order(x)
  x <- x[i]
  w <- w[i]/sum(w)
  m <- sum(w*x)
  q <- vapply(c(.025,.5,.975),function(p) x[which(cumsum(w)>=p)[1]],numeric(1))
  data.frame(mean=m,sd=sqrt(sum(w*(x-m)^2)),lower=q[1],median=q[2],upper=q[3])
}

# Integrate the internal log-precision or logit marginal on its own grid.
# Midpoint subdivision preserves the piecewise-linear density approximation.
.geo_marg <- function(m,fun) {
  m <- as.matrix(m)
  i <- order(m[,1])
  x <- m[i,1]
  y <- pmax(m[i,2],0)
  h <- diff(x)/32
  u <- rep((seq_len(32)-.5)/32,each=length(h))
  .geo_stat(fun(head(x,-1)+32*h*u), h*(head(y,-1)+diff(y)*u))
}

.geo_bx <- function(b,x,term=NULL,curve=NULL,mu=NULL) {
  obj <- if(is.null(b$effects)) b[[1]] else b
  if(is.null(curve)) {
    e <- obj$effects
    if(is.null(term)) term <- grep("x2",names(e),fixed=TRUE)
    if(length(term)!=1) stop("Specify bx_term from names(fit_bayesx$effects) or supply bx_curve.")
    a <- as.data.frame(e[[term]])
    cn <- tolower(names(a))
    j <- match(TRUE,cn %in% c("pmean","mean","postmean"))
    if(is.na(j)) stop("Missing BayesX effect mean. Supply bx_curve in observation order.")
    k <- match("x2",cn)
    if(is.na(k)) k <- which(!cn %in% c("intnr","index","nr","id") & seq_along(cn)<j)[1]
    if(is.na(k)) stop("Supply bx_curve in observation order.")
    z <- as.numeric(as.character(a[[k]]))
    if(any(!is.finite(z)) || max(abs(range(z)-range(x))) > .02*diff(range(x)))
      stop("Check BayesX x2 grid or supply bx_curve.")
    curve <- approx(z,a[[j]],xout=x,rule=2,ties=mean)$y
  }
  if(is.null(mu)) {
    # Match fitted.bayesx row order without its x2df class conversion.
    f <- obj[["fitted.values"]]
    if(length(dim(f))!=2L || nrow(f)!=length(x))
      stop("Expected one BayesX fitted row per observation. Supply bx_mu in export order.")
    cn <- colnames(f)
    j <- which(tolower(cn)=="pmean_mu")
    if(!length(j)) j <- grep("^pmean_mu[._:]",cn,ignore.case=TRUE)
    if(!length(j)) j <- which(tolower(cn)=="mu")
    if(length(j)!=1L)
      stop("Cannot identify a unique BayesX response mean. Columns: ",
           paste(cn,collapse=", "),". Supply bx_mu in export order.")
    mu <- if(is.data.frame(f)) f[[j]] else unclass(f)[,j]
    idx <- obj[["bayesx.setup"]][["order"]]
    if(!is.null(idx)) {
      if(length(idx)!=length(x)||anyNA(idx)||anyDuplicated(idx))
        stop("Invalid BayesX row permutation. Supply bx_mu in export order.")
      mu <- mu[order(idx)]
    }
    if(!is.numeric(mu)||any(!is.finite(mu))||any(mu<0))
      stop("BayesX fitted Poisson means must be finite nonnegative numbers.")
  }
  list(curve=curve,mu=mu,hyp=list(smooth=obj$smooth.hyp,random=obj$random.hyp))
}

# Inspect the actual simulation CSV against the exported observation order.
check_geo_truth <- function(dir_path, truth, geo=read_geo(dir_path), quiet=FALSE) {
  D <- geo$df
  if(is.character(truth) && length(truth)==1L)
    truth <- read.csv(truth,stringsAsFactors=FALSE)
  if(!is.data.frame(truth)) stop("Supply a simulation data frame or CSV path.")
  if(!"Y" %in% names(truth) && "y" %in% names(truth))
    names(truth)[names(truth)=="y"] <- "Y"
  missing <- setdiff(c("x1","x2","Y","mu","nonlinear_x2"),names(truth))
  if(length(missing)) stop("Missing simulation columns: ",paste(missing,collapse=", "),
                           ". Use the original data CSV, not the parameter file.")
  if(nrow(truth)!=nrow(D)) stop("Rows in simulation: ",nrow(truth),". Export: ",nrow(D))
  fields <- intersect(c("x1","x2","Y","mu","nonlinear_x2","signal","offset","E"),names(truth))
  for(k in fields) {
    v <- truth[[k]]
    if(!is.numeric(v)||any(!is.finite(v))) stop("Invalid or missing numeric data in truth$",k)
  }
  if(any(truth$mu<=0)||any(truth$E<=0)) stop("Poisson means and exposures must be positive.")
  if(!any(c("signal","offset","E") %in% names(truth)))
    stop("Supply signal, offset or E to verify the simulation offset.")
  ix <- seq_len(nrow(D))
  grid <- geo$meta$spatial$grid
  if(all(c("row","col") %in% names(truth))) {
    key <- truth$row + (truth$col-1)*grid[1]
    if(anyNA(key)||any(!truth$row %in% seq_len(grid[1]))||
       any(!truth$col %in% seq_len(grid[2]))) stop("Invalid one-based simulation grid coordinates.")
  } else key <- truth$ID
  if(!is.null(key) && !anyDuplicated(key) && !anyDuplicated(D$area) &&
     setequal(key,D$area)) ix <- match(D$area,key)
  if(any(ix!=seq_along(ix))) message("Aligned simulation rows by unique grid cell or ID.")
  truth <- truth[ix,,drop=FALSE]
  refs <- list(x1=truth$x1,x2=truth$x2,Y=truth$Y,
               offset=truth$offset,log_E=log(if(is.null(truth$E)) numeric() else truth$E),
               log_mu_minus_signal=if(!is.null(truth$signal)) log(truth$mu)-truth$signal)
  refs <- Filter(length,refs)
  checks <- do.call(rbind,lapply(names(refs),function(k) {
    a <- refs[[k]]
    b <- switch(k,x1=D$x1,x2=D$x2,Y=D$y,D$logexp)
    bad <- which(abs(a-b)>if(k=="Y") 0 else 1e-7*pmax(1,abs(a),abs(b)))
    j <- bad[1]
    data.frame(field=k,mismatches=length(bad),max_abs_error=max(abs(a-b)),
               export_row=j,simulation_row=ix[j],simulation=a[j],export=b[j])
  }))
  if(!quiet || any(checks$mismatches)) print(checks,row.names=FALSE)
  invisible(list(ok=!any(checks$mismatches),checks=checks,truth=truth))
}

# Keep earlier results when running the comparison again.
.geo_comparison_dir <- function(dir_path) {
  base <- file.path(dir_path, "Model_Comparison")
  out <- base
  i <- 1L
  while (file.exists(out)) {
    i <- i + 1L
    out <- sprintf("%s_%02d", base, i)
  }
  out
}

assess_geo <- function(dir_path, ns, inla_fit, bayesx=NULL, iso=NULL, truth=NULL,
                       extra_ns=list(), bx_term=NULL, bx_curve=NULL, bx_mu=NULL,
                       out=.geo_comparison_dir(dir_path)) {
  geo <- read_geo(dir_path)
  D <- geo$df
  x <- D$x2
  n <- length(x)
  B <- geo$F[,3+seq_len(nrow(geo$K)),drop=FALSE]
  if(!is.null(truth)) {
    check <- check_geo_truth(dir_path,truth,geo,quiet=TRUE)
    if(!check$ok) stop("Simulation mismatch in ",paste(check$checks$field[check$checks$mismatches>0],collapse=", "),
      ". Check the simulation seed and _offset.csv filename. Use truth=NULL for observed-count RMSE only.")
    truth <- check$truth
  }
  models <- c(list(NS=list(path=dir_path,fit=ns)),extra_ns)
  stand <- list(INLA=inla_fit)
  if(!is.null(iso)) stand$INLA_iso <- iso
  stopifnot(!anyDuplicated(c(names(models),names(stand),"BayesX","Truth")))
  curves <- means <- hyper <- evidence <- list()
  native <- NULL
  extract <- function(f,id) {
    b <- f$summary.fixed["x2","mean"]
    s <- f$summary.random[[id]]
    if(is.null(s)) stop("Missing spline term ",id)
    basis <- B
    if(nrow(s)==geo$C$P) {
      N <- attr(f,"geo_transform",exact=TRUE)
      if(is.null(N)) {
        warning("Legacy iid fit. Assuming the same QR/Cholesky transformation as prepare_spline_coordinates().")
        N <- geo$C$N
      }
      basis <- B %*% N
    }
    if(nrow(s)!=ncol(basis)) stop("Spline dimensions differ from the export.")
    idx <- match(seq_len(ncol(basis)),s$ID)
    stopifnot(!anyNA(idx),is.finite(b),nrow(f$summary.fitted.values)>=n)
    list(curve=x*b+as.numeric(basis%*%s$mean[idx]),
         mu=f$summary.fitted.values$mean[seq_len(n)])
  }
  for(nm in names(models)) {
    a <- models[[nm]]
    g <- if(nm=="NS") geo else read_geo(a$path)
    stopifnot(isTRUE(all.equal(g$df,D)),isTRUE(all.equal(g$F,geo$F)))
    est <- extract(a$fit,"smooth_1")
    curves[[nm]] <- est$curve
    means[[nm]] <- est$mu
    tab <- read.csv(file.path(a$path,"weighted_theta.csv"))
    pars <- c("tau2_x2","tau_gamma2","a")
    hyper[[nm]] <- do.call(rbind,lapply(pars,function(k)
      data.frame(model=nm,parameter=k,.geo_stat(tab[[k]],tab$weight))))
    d <- g$meta$diagnostics
    evidence[[nm]] <- data.frame(model=nm,method=as.character(d$target),logZ=d$log_evidence,
      run_logZ=d$run_log_evidence,run_SE=d$run_logzerr,reweighted=d$reweighted)
  }
  for(nm in names(stand)) {
    f <- stand[[nm]]
    est <- extract(f,"smooth_id")
    curves[[nm]] <- est$curve
    means[[nm]] <- est$mu
    H <- f$internal.marginals.hyperpar
    j <- grep("smooth_id",names(H),fixed=TRUE)
    k <- grep("area_id",names(H),fixed=TRUE)
    an <- nm=="INLA"
    if(length(j)!=1 || length(k)!=1+as.integer(an))
      stop("Unexpected internal hyperparameters. Inspect names(fit_inla$internal.marginals.hyperpar).")
    if(an && grepl("theta[ _]*2",names(H)[k[1]],ignore.case=TRUE)) k <- rev(k)
    bounds <- geo$meta$spatial$bounds
    v <- function(t) exp(-t)
    h <- rbind(.geo_marg(H[[j]],v),.geo_marg(H[[k[1]]],v))
    if(an) h <- rbind(h,.geo_marg(H[[k[2]]],function(t) bounds[1]+diff(bounds)*plogis(t)))
    hyper[[nm]] <- data.frame(model=nm,parameter=c("tau2_x2","tau_gamma2",if(an) "a"),h)
    ml <- as.matrix(f$mlik)
    lab <- rownames(ml)
    if(is.null(lab)) lab <- paste("mlik",seq_len(nrow(ml)))
    evidence[[nm]] <- data.frame(model=nm,method=lab,logZ=ml[,1],
                                  run_logZ=NA_real_,run_SE=NA_real_,reweighted=NA)
  }
  if(!is.null(bayesx)) {
    z <- .geo_bx(bayesx,x,bx_term,bx_curve,bx_mu)
    curves$BayesX <- z$curve
    means$BayesX <- z$mu
    native <- z$hyp
    if(!length(Filter(Negate(is.null),native))) warning("Check summary(bayesx) for native variances.")
  }
  labels <- names(curves)
  if(!is.null(truth)) curves$Truth <- truth$nonlinear_x2
  for(v in c(curves,means)) stopifnot(is.numeric(v),length(v)==n,all(is.finite(v)))
  stopifnot(all(unlist(means)>=0))
  total <- sapply(curves,function(v) v-mean(v))
  bend <- qr.resid(qr(cbind(1,x)),total)
  colnames(bend) <- colnames(total)
  rmse <- function(a,b) if(is.null(b)) NA_real_ else sqrt(mean((a-b)^2))
  scores <- do.call(rbind,lapply(labels,function(nm) data.frame(model=nm,
    observed_counts=rmse(means[[nm]],D$y),true_intensity=rmse(means[[nm]],truth$mu),
    centered_x2=if(is.null(truth)) NA_real_ else rmse(total[,nm],total[,"Truth"]),
    detrended_x2=if(is.null(truth)) NA_real_ else rmse(bend[,nm],bend[,"Truth"]))))
  ev <- do.call(rbind,evidence)
  rownames(ev) <- NULL
  hp <- do.call(rbind,hyper)
  rownames(hp) <- NULL
  if(!dir.create(out,recursive=TRUE,showWarnings=FALSE)) stop("Provide a new writable output directory.")
  save_table <- function(a,key) write.csv(a,file.path(out,paste0(key,".csv")),row.names=FALSE)
  save_table(scores,"rmse")
  save_table(hp,"hyperparameters")
  save_table(ev,"log_evidence")
  save_table(data.frame(x2=x,total),"centered_x2")
  save_table(data.frame(x2=x,bend),"detrended_x2")
  save_table(data.frame(y=D$y,means),"fitted_means")
  for(k in names(native)) if(!is.null(native[[k]]))
    write.csv(native[[k]],file.path(out,paste0("BayesX_",k,"_native.csv")))
  export_geo_plots(out)
  list(rmse=scores,hyper=hp,bayesx_hyper=native,evidence=ev,total=total,
       nonlinear=bend,mu=means,out=out)
}


# Stage 2 for geoadditive-laplace-1. Uses built-in INLA models.
# dir_path can be the Stage 1 folder or its NonGaussian.zip archive.
# library(INLA)
# library(Matrix)
# source("fit_ns_inla.R")
# fit <- fit_ns_inla(dir_path, max_points=25)  # quick test
# fit <- fit_ns_inla(dir_path, smooth_rows=TRUE)  # all weights, smooth CIs at all rows
# fit$summary.fixed
# fit$summary.random$area_id
# fit$summary.random$smooth_1
# out <- recover_ns_effects(fit)
# out$spatial
# out$smooth$x2  # nonlinear term only, in observation order
# out$observations
#
# max_points=NULL uses every positive mass. A smaller value uses deterministic
# midpoint resampling and is for quick checks. smooth_rows=TRUE adds one INLA
# linear combination per observation and smooth. For large fits pass selected
# row numbers or omit smooth_rows to compute just the smooth means afterward.
#
# The latent model uses built-in INLA terms only. The natural-scale a/rho in
# weighted_theta.csv remains authoritative. user.expert uses the supplied
# probability masses. No extra hyperprior, log Jacobian or copula reweighting.
# The resulting INLA hyperparameter summaries and marginal likelihood are not
# substitutes for the original Dynesty quantities in the manifest and CSV.
# generic3: https://www.inla.r-inla-download.org/r-inla.org/doc/latent/generic3.pdf
# user.expert: https://www.inla.r-inla-download.org/r-inla.org/doc/vignettes/int-design.pdf
# The scaled smooth penalties and constraints are already in the export.
#
fit_ns_inla <- function(dir_path, max_points=NULL, prepare_only=FALSE,
                        strategy="simplified.laplace", verbose=FALSE,
                        num.threads="1:1", smooth_rows=NULL) {
  if (!"package:INLA" %in% search() || !"package:Matrix" %in% search())
    stop("Run library(INLA) and library(Matrix) first.")
  root <- normalizePath(dir_path, mustWork=TRUE)
  # A ZIP from Run.py has the same root layout as a Stage 1 directory.
  # Read only the export files into a temporary directory, then discard it.
  if (!dir.exists(root)) {
    if (!grepl("[.]zip$",root,ignore.case=TRUE))
      stop("Pass a Stage 1 directory or NonGaussian.zip.")
    entries <- utils::unzip(root,list=TRUE)$Name
    wanted <- entries[entries %in% c("manifest.json","inla_design.csv") |
        grepl("^structure/((observations|regions)[.]csv|(F|A|K_smooth_[0-9]+|K_spatial_[0-9]+)[.]mtx)$",
              entries)]
    if (anyDuplicated(wanted) ||
        !all(c("manifest.json","inla_design.csv","structure/F.mtx") %in% wanted))
      stop("The ZIP must contain the Stage 1 manifest, design and structure/ at its root.")
    tmp <- tempfile("inla_export_")
    if (!dir.create(tmp)) stop("Unable to create the temporary export folder.")
    on.exit(unlink(tmp,recursive=TRUE),add=TRUE)
    utils::unzip(root,files=wanted,exdir=tmp)
    root <- tmp
  }
  path <- function(x) file.path(root, "structure", x)
  readK <- function(x) as(Matrix::readMM(path(x)), "CsparseMatrix")
  meta <- jsonlite::fromJSON(file.path(root, "manifest.json"))
  if (!identical(meta$format, "geoadditive-laplace-1") ||
      !isTRUE(meta$contains_observations_and_design))
    stop("Requires a Stage1 export with include_model=True.")
  obs <- read.csv(path("observations.csv"))
  Fmat <- readK("F.mtx")
  d <- ncol(Fmat)
  A <- if (meta$n_constraints) as.matrix(readK("A.mtx")) else matrix(0,0,d)
  sp <- meta$spatial
  K0 <- readK("K_spatial_0.mtx")
  g <- sp$n_areas
  p <- length(meta$fixed_effects)
  ns <- NROW(meta$smooths)
  family <- switch(meta$family, bernoulli="binomial", poisson="poisson",
                   binomial="binomial", gaussian="gaussian", stop("Unknown family"))
  stopifnot(nrow(obs)==nrow(Fmat), d==meta$column_count,
            ncol(A)==d, nrow(A)==meta$n_constraints, nrow(K0)==g, ncol(K0)==g,
            sp$constraint_count+2*ns==nrow(A), all(is.finite(obs$offset)),
            length(meta$beta_sd)==p, all(meta$beta_sd>0), length(meta$beta_mean)==p)

  if (length(obs$offset)!=nrow(obs) || length(obs$y)!=nrow(obs))
    stop("Missing y or offset in observations.csv.")
  if (any(!is.finite(obs$y))) stop("Response contains nonfinite entries.")
  # Reorder the exported coordinates to likelihood, smooths, space, shape.
  tab <- read.csv(file.path(root,"inla_design.csv"), check.names=FALSE)
  spec <- meta$design_columns
  w <- tab[["weight"]]
  stopifnot(length(w)==nrow(tab), all(is.finite(w)), all(w>=0),
            abs(sum(w)-1)<1e-6, nrow(tab)==meta$design_points)
  active <- w>0
  tab <- tab[active,,drop=FALSE]
  w <- w[active]/sum(w)
  n_full <- length(w)
  if (!is.null(max_points)) {
    stopifnot(length(max_points)==1, is.finite(max_points), max_points>=1,
              max_points==as.integer(max_points))
    if (max_points<n_full) {
      u <- (seq_len(max_points)-0.5)/max_points
      counts <- tabulate(1L+findInterval(u,cumsum(w)), nbins=n_full)
      tab <- tab[counts>0,,drop=FALSE]
      w <- counts[counts>0]/max_points
    }
  }
  natural <- function(key) {
    j <- which(spec$source==key)
    if (length(j)!=1L || !spec$column[j] %in% names(tab))
      stop("Missing or duplicated coordinate: ",key)
    x <- tab[[spec$column[j]]]
    switch(spec$transform[j], log_precision=exp(-x), log=exp(x),
           identity=x, logit=plogis(x), logit_half=2*plogis(x),
           stop("Unsupported custom transformation for ",key))
  }
  vnames <- c(if (family=="gaussian") "sigma2",
              if (ns) meta$smooths$variance, "tau_gamma2")
  D <- do.call(cbind,lapply(vnames,function(k) -log(natural(k))))
  colnames(D) <- paste0("logprec_",vnames)
  free <- !is.null(sp$parameter) && is.null(sp$fixed_value)
  if (!setequal(spec$source,c(vnames,if(free) sp$parameter)))
    stop("Unexpected hyperparameters in design.")
  spatial_model <- "generic0"
  if (!is.null(sp$parameter)) {
    K1 <- readK("K_spatial_1.mtx")
    stopifnot(all(dim(K0)==dim(K1)),sp$kind %in% c("anisotropic","car"))
    if (free) {
      # Express K0 + x*K1 as a positive combination of two fixed matrices.
      # generic3 has two free log precisions and common precision fixed at 1.
      x <- natural(sp$parameter)
      if (any(!is.finite(x))) stop("Non-finite spatial parameter")
      j <- ncol(D)
      lp <- D[,j]
      if (sp$kind=="anisotropic") {
        if (any(x<=0 | x>=2)) stop("Expected 0 < a < 2")
        # Python K0=2*Qc, K1=Qr-Qc. Precision = (a*Qr+(2-a)*Qc)/tau_gamma2.
        C1 <- K1+K0/2
        C2 <- K0/2
        D[,j] <- lp+log(x)
        colnames(D)[j] <- "logprec_row"
        D <- cbind(D,logprec_col=lp+log(2-x))
      } else {
        # K0=D (including unit diagonal for iid islands), K1=-W.
        # (1+rho)/2*(D-W)+(1-rho)/2*(D+W) = D-rho*W.
        if (any(abs(x)>=1)) stop("Expected |rho| < 1")
        C1 <- K0+K1
        C2 <- K0-K1
        D[,j] <- lp+log1p(x)-log(2)
        colnames(D)[j] <- "logprec_DminusW"
        D <- cbind(D,logprec_DplusW=lp+log1p(-x)-log(2))
      }
      spatial_model <- "generic3"
      K0 <- list(Matrix::drop0(C1),Matrix::drop0(C2))
      start <- as.numeric(crossprod(w,D[,j:(j+1L),drop=FALSE]))
      native_hyper <- list(theta1=list(initial=start[1],fixed=FALSE),
                           theta2=list(initial=start[2],fixed=FALSE),
                           theta11=list(initial=0,fixed=TRUE))
    } else K0 <- K0 + sp$fixed_value * K1
  }
  design <- cbind(D,weight=w)
  stopifnot(all(is.finite(design)))
  # Each covariate in the formula indexes a column of F, not a row of obs.
  fixed <- make.names(meta$fixed_effects, unique=TRUE)
  ids <- if (ns) paste0("smooth_",seq_len(ns)) else character()
  if (any(fixed %in% c("y","area_id",ids,"f"))) stop("Reserved fixed effect name")
  dat <- list(y=obs$y)
  for (j in seq_len(p)) dat[[fixed[j]]] <- as.numeric(seq_len(d)==j)
  blocks <- list()
  cols <- p
  add_block <- function(id,mat,first,n,r,model) {
    ix <- first-1L+seq_len(n)
    if (first!=cols+1 || max(ix)>d) stop("Unexpected latent column layout")
    cols <<- max(ix)
    index <- rep(NA_integer_,d)
    index[ix] <- seq_len(n)
    dat[[id]] <<- index
    rows <- which(rowSums(abs(A[,ix,drop=FALSE]))>0)
    if (length(rows)!=r || any(A[rows,-ix,drop=FALSE]!=0))
      stop("Unexpected constraints for ",id)
    extra <- if (r) list(A=A[rows,ix,drop=FALSE],e=numeric(r)) else NULL
    blocks[[id]] <<- list(K=mat,model=model,rank=r,extra=extra,columns=ix)
  }
  for (j in seq_len(ns)) {
    sm <- meta$smooths[j,]
    K <- readK(sm$penalty)
    stopifnot(all(dim(K)==sm$n_basis))
    add_block(ids[j],K,sm$first_column_1based,sm$n_basis,2L,"generic0")
  }
  add_block("area_id",K0,meta$spatial_first_column_1based,g,sp$constraint_count,
            spatial_model)
  stopifnot(cols==d)
  terms <- vapply(names(blocks),function(id) {
    ref <- paste0("blocks$",id)
    b <- blocks[[id]]
    paste0("f(",id,",model=",ref,"$model,constr=FALSE,rankdef=",b$rank,
           paste0(",Cmatrix=",ref,"$K"),
           if (b$model=="generic3") ",hyper=native_hyper",
           if (b$rank) paste0(",extraconstr=",ref,"$extra"),")")
  },character(1))
  form <- as.formula(paste("y ~ -1 +",paste(c(fixed,terms),collapse=" + ")),
                     env=environment())
  args <- list(formula=form, family=family, data=dat, offset=obs$offset,
    control.fixed=list(mean=setNames(as.list(meta$beta_mean),fixed),
                       prec=setNames(as.list(1/meta$beta_sd^2),fixed)),
    control.predictor=list(A=Fmat,compute=TRUE,link=1),
    control.inla=list(strategy=strategy,int.strategy="user.expert",
                      int.design=unname(design)),
    control.compute=list(return.marginals=TRUE,return.marginals.predictor=TRUE,
                         hyperpar=FALSE,mlik=FALSE),
    inla.mode="classic",num.threads=num.threads,verbose=verbose)
  if (family=="binomial") {
    args$Ntrials <- if ("trials" %in% names(obs)) obs$trials else
      if (meta$family=="bernoulli") rep(1,nrow(obs)) else stop("Missing trials")
  }
  # Optional pointwise marginals for the smooths use joint coefficient
  # information. Do not combine separate coefficient quantiles.
  take <- if (isTRUE(smooth_rows)) seq_len(nrow(Fmat)) else
    if (is.null(smooth_rows) || identical(smooth_rows,FALSE)) integer() else smooth_rows
  if (!is.numeric(take) || any(!is.finite(take)) ||
      any(take < 1 | take > nrow(Fmat) | take != floor(take)) || anyDuplicated(take))
    stop("smooth_rows must be TRUE, NULL, or distinct valid observation numbers.")
  lc_index <- list()
  if (length(take) && ns) {
    lc <- list()
    for (id in ids) {
      B <- as.matrix(Fmat[take,blocks[[id]]$columns,drop=FALSE])
      if (any(rowSums(abs(B))==0)) stop("Zero basis row. Omit smooth_rows.")
      tmp <- do.call(INLA::inla.make.lincombs,setNames(list(B),id))
      lc_index[[id]] <- length(lc)+seq_along(tmp)
      lc <- c(lc,unname(tmp))
    }
    names(lc) <- sprintf("smoothLC%09d",seq_along(lc))
    args$lincomb <- lc
  }
  info <- list(spatial=sp, fixed=setNames(meta$fixed_effects,fixed),
               smooths=if(ns) setNames(meta$smooths$name,ids) else NULL,
               columns=lapply(blocks, function(b) b$columns),
               regions=read.csv(path("regions.csv"),colClasses=c("integer","character")),
               design=design,full_points=n_full,mean_only=meta$mean_only,
               spatial_model=spatial_model, model_id=meta$model_id,
               smooth_rows=take, lc_index=lc_index, family=family,
               offset=obs$offset, F=Fmat, A=A, obs=obs)
  if (family=="poisson" && !prepare_only)
    message("Nonzero offsets: ",sum(obs$offset!=0)," of ",nrow(obs))
  if (prepare_only) return(list(args=args,info=info))
  message(sp$kind," (",spatial_model,"): using ",nrow(design)," of ",n_full," positive-weight points")
  fit <- do.call(INLA::inla,args)
  if (is.null(fit$summary.random$area_id) || nrow(fit$summary.random$area_id)!=g)
    stop("INLA did not return the expected spatial block.")
  if (length(lc_index) && NROW(fit$summary.lincomb.derived)!=length(args$lincomb))
    stop("Missing smooth marginals. Try the coefficient-only fit with smooth_rows=NULL.")
  attr(fit,"ns_info") <- info
  fit
}

# Input is the INLA object returned by fit_ns_inla. This helper keeps spatial
# IDs distinct from observation row numbers, including repeated areas.
recover_ns_effects <- function(fit) {
  info <- attr(fit,"ns_info")
  if (is.null(info$F)) stop("Use a fit returned by fit_ns_inla.R.")
  n <- nrow(info$F)
  fixed <- fit$summary.fixed[names(info$fixed),,drop=FALSE]
  if (anyNA(fixed$mean) || nrow(fixed)!=length(info$fixed))
    stop("Unexpected fixed-effect names.")
  fixed <- data.frame(term=unname(info$fixed), fixed, row.names=NULL,check.names=FALSE)
  ordered_block <- function(id) {
    z <- fit$summary.random[[id]]
    k <- match(seq_along(info$columns[[id]]),z$ID)
    if (anyNA(k)) stop("Missing IDs in ", id)
    z[k,,drop=FALSE]
  }
  spatial <- ordered_block("area_id")
  spatial <- data.frame(region_id=info$regions$region_id,spatial,
                        row.names=NULL,check.names=FALSE)
  obs <- info$obs
  area <- obs$spatial_column_1based
  stopifnot(all(area %in% seq_len(nrow(spatial))))
  # A maps the d latent columns to n observed predictors. Classic INLA also
  # returns d internal predictors. Keep only the n observation rows.
  pr <- fit$summary.linear.predictor
  fv <- fit$summary.fitted.values
  obs_index <- function(x) {
    ix <- grep("APredictor",rownames(x),fixed=TRUE)
    if (length(ix)==n) return(ix)
    if (nrow(x)==n || nrow(x)==n+ncol(info$F)) return(seq_len(n))
    stop("Unexpected projector output. Check INLA predictor row names.")
  }
  pr <- pr[obs_index(pr),,drop=FALSE]
  fv <- fv[obs_index(fv),,drop=FALSE]
  observations <- data.frame(observation=seq_len(n),region_id=spatial$region_id[area],
      y=obs$y,offset=obs$offset,spatial_mean=spatial$mean[area],
      predictor_mean=pr$mean,fitted_mean=fv$mean)
  coefs <- numeric(ncol(info$F))
  coefs[seq_len(nrow(fixed))] <- fixed$mean
  coefs[info$columns$area_id] <- spatial$mean
  splines <- smooth <- list()
  for (id in names(info$smooths)) {
    key <- info$smooths[[id]]
    b <- ordered_block(id)
    ix <- info$columns[[id]]
    coefs[ix] <- b$mean
    splines[[key]] <- b
    v <- match(key,unname(info$fixed))
    if (is.na(v)) stop("Missing covariate for ",key)
    x <- as.numeric(info$F[,v])
    mu <- as.numeric(info$F[,ix,drop=FALSE] %*% b$mean)
    observations[[key]] <- x
    observations[[paste0("smooth_",key,"_mean")]] <- mu
    observations[[paste0("total_",key,"_mean")]] <- mu + x*fixed$mean[v]
    if (length(info$lc_index[[id]])) {
      rows <- info$smooth_rows
      z <- fit$summary.lincomb.derived[info$lc_index[[id]],,drop=FALSE]
      smooth[[key]] <- data.frame(observation=rows,x=x[rows],z,
                                  row.names=NULL,check.names=FALSE)
    } else smooth[[key]] <- data.frame(observation=seq_len(n),x=x,mean=mu)
  }
  # Marginals are separately approximated. Keep raw means and report any
  # discrepancies rather than silently projecting or recentering them.
  diagnostics <- list(points_used=nrow(info$design),positive_points=info$full_points,
    weight_sum=sum(info$design[,"weight"]),nonzero_offsets=sum(obs$offset!=0),
    constraints_on_marginal_means=as.numeric(info$A %*% coefs),
    max_predictor_mean_gap=max(abs(as.numeric(info$F %*% coefs)+obs$offset-pr$mean)))
  list(fixed=fixed,spatial=spatial,spline_coefficients=splines,smooth=smooth,
       observations=observations,predictor=pr,fitted=fv,diagnostics=diagnostics)
}

# Works directly with existing v2/v3 assessment directories.
export_geo_plots <- function(out, dpi=300, format=c("png","jpg")) {
  format <- match.arg(format)
  stopifnot(length(dpi)==1L,is.finite(dpi),dpi>0)
  read_curve <- function(name) read.csv(file.path(out,name),check.names=FALSE)
  a <- read_curve("centered_x2.csv")
  b <- read_curve("detrended_x2.csv")
  stopifnot(identical(names(a),names(b)),identical(a$x2,b$x2))
  x <- a$x2
  n <- length(x)
  total <- as.matrix(a[,-1,drop=FALSE])
  bend <- as.matrix(b[,-1,drop=FALSE])
  truth <- if("Truth" %in% names(a)) TRUE else NULL
  labels <- setdiff(colnames(total),"Truth")
  i <- order(x)
  cols <- c(hcl.colors(length(labels),"Dark 3"),if(!is.null(truth)) "black")
  styles <- rep_len(1:6,length(cols))
  draw <- function(a,title) {
    par(mar=c(4.5,4.7,3,1),bg="white")
    plot(x,rep(0,n),type="n",ylim=range(a),main=title,xlab="x2",
         ylab="Effect on log intensity",bty="l")
    abline(h=0,col="grey85")
    for(j in seq_len(ncol(a))) lines(x[i],a[i,j],col=cols[j],lty=styles[j],lwd=2)
    legend("topright",legend=colnames(a),col=cols,lty=styles,lwd=2,bty="n",cex=.85)
  }
  titles <- c("Total x2 effect centered over observations",
              "Nonlinear deviation from a straight line")
  figs <- list(total,bend)
  paths <- file.path(out,paste0(c("x2_total","x2_nonlinear"),".",format))
  raster_plot <- function(k) {
    if(format=="png") png(paths[k],width=9,height=6,units="in",res=dpi,bg="white")
    else jpeg(paths[k],width=9,height=6,units="in",res=dpi,quality=100,bg="white")
    on.exit(dev.off())
    draw(figs[[k]],titles[k])
  }
  for(k in 1:2) raster_plot(k)
  pdf_path <- file.path(out,"x2_comparison.pdf")
  pdf(pdf_path,width=9,height=6)
  on.exit(dev.off())
  for(k in 1:2) draw(figs[[k]],titles[k])
  invisible(c(paths,pdf_path))
}

# The independent comparator has its own integration and priors. Its C callback
# needs no embedded R interpreter. No compiler is used for read_geo() or NS.
.geo_compile <- local({
  lib <- NULL
  function() {
    if (!is.null(lib) && file.exists(lib)) return(lib)
    inc <- system.file("include", package="INLA")
    if (!file.exists(file.path(inc,"cgeneric.h"))) inc <- system.file("cgeneric",package="INLA")
    if (!nzchar(inc) || !file.exists(file.path(inc,"cgeneric.h")))
      stop("Cannot find cgeneric.h in the installed INLA package.")
    win <- .Platform$OS.type=="windows"
    cc <- getOption("geo.cc", "")
    if (!nzchar(cc)) {
      cc <- unname(Sys.which("gcc"))
      if (!nzchar(cc) && win) {
        ver <- paste0(R.version$major, strsplit(R.version$minor, ".", fixed=TRUE)[[1]][1])
        dirs <- c(Sys.getenv(paste0("RTOOLS",ver,"_HOME")),
                  Sys.getenv("RTOOLS_HOME"), paste0("C:/rtools",ver),
                  rev(sort(Sys.glob("C:/rtools*"))))
        files <- file.path(unique(dirs[nzchar(dirs)]),
                           "x86_64-w64-mingw32.static.posix","bin","gcc.exe")
        if (any(file.exists(files))) cc <- files[file.exists(files)][1]
      }
    }
    if (!nzchar(cc) || !file.exists(cc))
      stop("Only the independent anisotropic comparison needs GCC. Install matching Rtools on Windows or set options(geo.cc='C:/.../gcc.exe'). Weighted recovery works with fit_ns_inla(dir_path).")
    build <- tempfile("geo_")
    if (!dir.create(build)) stop("Cannot create the temporary C build directory.")
    src <- file.path(build,"geoaniso.c")
    dst <- file.path(build,paste0("geoaniso",.Platform$dynlib.ext))
    writeLines(.geo_src,src)
    flags <- c("-O2", "-std=gnu99", if(!win) "-fPIC",
               if (Sys.info()[["sysname"]]=="Darwin") "-dynamiclib" else "-shared",
               paste0("-I",shQuote(inc)), shQuote(src), "-o", shQuote(dst), "-lm")
    txt <- system2(cc, flags, stdout=TRUE,stderr=TRUE)
    if (!file.exists(dst) || !is.null(attr(txt,"status")))
      stop("Failed to build the INLA spatial comparison model.\n", paste(txt,collapse="\n"))
    lib <<- normalizePath(dst, winslash="/",mustWork=TRUE)
    lib
  }
})

.geo_cmodel <- function(geo,sg) {
  sp <- geo$meta$spatial
  nr <- sp$grid[1]
  nc <- sp$grid[2]
  k0 <- geo$K0
  k1 <- geo$K1
  stopifnot(length(sp$bounds)==2L, sp$bounds[1]>=0,sp$bounds[2]<=2,
            diff(sp$bounds)>0,length(sp$beta_shapes)==2L,all(sp$beta_shapes>0),
            is.finite(sg),sg>0,nr*nc==nrow(k0),isSymmetric(k0),isSymmetric(k1))
  ij <- Matrix::summary(Matrix::triu(Matrix::drop0(abs(k0)+abs(k1))))
  ix <- order(ij$i,ij$j)
  ij <- cbind(ij$i[ix],ij$j[ix])
  eig <- function(n) 2-2*cos(pi*(seq_len(n)-1)/n)
  payload <- c(nrow(ij),nr,nc,sg,sp$bounds,sp$beta_shapes,
               lbeta(sp$beta_shapes[1], sp$beta_shapes[2]),log(2*pi),
               ij[,1]-1,ij[,2]-1,k0[ij],k1[ij],eig(nr),eig(nc))
  stopifnot(length(payload)==10+4*nrow(ij)+nr+nc,all(is.finite(payload)))
  INLA::inla.cgeneric.define(model="inla_cgeneric_geoaniso",shlib=.geo_compile(),
                            n=as.integer(nr*nc),griddata=as.double(payload))
}


.geo_src <- r"---(
/* INLA cgeneric implementation of the constrained rectangular first-order grid.
   t = log precision, z = logit((a-lower)/(upper-lower)). */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "cgeneric.h"

static double log_sigmoid(double x) {
  return (x >= 0.0) ? -log1p(exp(-x)) : x-log1p(exp(x));
}
#ifdef _WIN32
__declspec(dllexport)
#endif
double *inla_cgeneric_geoaniso(inla_cgeneric_cmd_tp cmd, double *theta,
                             inla_cgeneric_data_tp *data) {
  if (cmd==INLA_CGENERIC_QUIT || cmd==INLA_CGENERIC_VOID) return NULL;
  const double *v=NULL;
  int len=0;
  for (int k=0; k<data->n_doubles; ++k)
    if (strcmp(data->doubles[k]->name,"griddata")==0) {
      v=data->doubles[k]->doubles;
      len=data->doubles[k]->len;
      break;
    }
  if (!v || len<10) return NULL;
  const int m=(int)v[0], nr=(int)v[1], nc=(int)v[2], n=nr*nc;
  if (len!=10+4*m+nr+nc || n<2 || m<n) return NULL;
  const double sd=v[3], lo=v[4], hi=v[5], sh1=v[6], sh2=v[7];
  const double logbeta=v[8], log2pi=v[9];
  const double *i0=v+10, *j0=i0+m, *k0=j0+m, *k1=k0+m, *er=k1+m, *ec=er+nr;
  const double t=theta ? theta[0] : -2.0*log(sd);
  const double z=theta ? theta[1] : 0.0;
  const double a=lo+(hi-lo)*exp(log_sigmoid(z));
  int size=1;
  if (cmd==INLA_CGENERIC_GRAPH) size=2+2*m;
  if (cmd==INLA_CGENERIC_Q) size=2+m;
  if (cmd==INLA_CGENERIC_INITIAL) size=3;
  double *out=calloc((size_t)size,sizeof *out);
  if (!out) return NULL;
  switch(cmd) {
    case INLA_CGENERIC_GRAPH:
      out[0]=n; out[1]=m;
      for (int k=0; k<m; ++k) {out[2+k]=i0[k]; out[2+m+k]=j0[k];}
      break;
    case INLA_CGENERIC_Q: {
      double prec=exp(t);
      out[0]=-1; out[1]=m;
      for (int k=0; k<m; ++k) out[2+k]=prec*(k0[k]+a*k1[k]);
      break;
    }
    case INLA_CGENERIC_INITIAL:
      out[0]=2; out[1]=-2.0*log(sd); out[2]=0;
      break;
    case INLA_CGENERIC_MU:
      out[0]=0;
      break;
    case INLA_CGENERIC_LOG_NORM_CONST: {
      double ld=0;
      for (int j=0; j<nc; ++j) for (int i=0; i<nr; ++i)
        if (i || j) ld+=log(a*er[i]+(2.0-a)*ec[j]);
      out[0]=0.5*(ld+(n-1)*(t-log2pi));
      break;
    }
    case INLA_CGENERIC_LOG_PRIOR:
      out[0]=-0.5*t-exp(-t)/(2*sd*sd)-log(sd)-0.5*log2pi+
             sh1*log_sigmoid(z)+sh2*log_sigmoid(-z)-logbeta;
      break;
    default: free(out); return NULL;
  }
  return out;
}
)---"

# Optional audit of the files in an extracted Run(3).py output directory.
# Pass the original simulation CSV as truth to also check row order and exposure.
check_geo_export <- function(dir_path, truth=NULL) {
  g <- read_geo(dir_path)
  p <- fit_ns_inla(dir_path,prepare_only=TRUE)
  h <- read.csv(file.path(dir_path,"weighted_theta.csv"),check.names=FALSE)
  if (nrow(h)!=g$meta$design_points || any(!is.finite(h$weight)) ||
      any(h$weight<0) || abs(sum(h$weight)-1)>1e-6) stop("Check weighted_theta.csv.")
  h <- h[h$weight>0,,drop=FALSE]
  d <- p$info$design
  if (nrow(h)!=nrow(d) || !identical(p$info$spatial_model,"generic3") ||
      any(!is.finite(as.matrix(h[,c("tau2_x2","tau_gamma2","a")]))) ||
      any(h$tau2_x2<=0 | h$tau_gamma2<=0 | h$a<=0 | h$a>=2))
    stop("Expected an anisotropic 5 x 3 style run with a free a and a single x2 smooth.")
  expected <- cbind(-log(h$tau2_x2), log(h$a)-log(h$tau_gamma2),
                    log(2-h$a)-log(h$tau_gamma2), h$weight/sum(h$weight))
  if (max(abs(d-expected))>1e-8) stop("The two Stage 1 CSV files disagree.")
  if (!is.null(truth)) {
    chk <- check_geo_truth(dir_path, truth, geo=g,quiet=TRUE)
    if (!chk$ok) stop("The simulation and export do not match.")
  }
  data.frame(observations=nrow(g$F),latent_columns=ncol(g$F),constraints=nrow(g$A),
             areas=nrow(g$K0),spline_coefficients=nrow(g$K),
             nonzero_offsets=sum(g$df$logexp!=0),ns_points=nrow(d),
             weight_sum=sum(d[,"weight"]),ESS=1/sum(d[,"weight"]^2),
             spatial_model=p$info$spatial_model,
             logZ=g$meta$diagnostics$log_evidence,
             likelihood_failures=g$meta$numerics$likelihood_failures)
}
