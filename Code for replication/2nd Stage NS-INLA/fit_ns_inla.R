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
