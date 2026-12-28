# Scotland lip-cancer comparison | existing NS-INLA and R-INLA fits
# source("compare_scotland.R")
# cmp <- compare_scotland(fit, mod.car, Scotland, dir_path, time_inla)
# cmp$beta; cmp$theta; cmp$performance; cmp$diagnostics; cmp$checks
# Requires INLA, Matrix and jsonlite. Sourcing this file never fits a model.
# Standard INLA uses E = E. The NS wrapper uses offset = log(E).
# The order in the exported region file may differ from the input data.

.sc_check <- function(ok, message) if (!isTRUE(ok)) stop(message, call.=FALSE)
.sc_eq <- function(a,b,tol=1e-7) {
  length(a)==length(b) && all(is.finite(a)) && all(is.finite(b)) &&
    all(abs(a-b) <= tol * pmax(1,abs(b)))
}
.sc_num <- function(x) if (length(x)==1) as.numeric(x) else NA_real_
.sc_elapsed <- function(x, obj) {
  if (is.null(x)) return(.sc_num(obj$cpu.used["Total"]))
  if (length(x)==1) return(as.numeric(x))
  .sc_num(x["elapsed"])
}
.sc_csv <- function(path) read.csv(path, check.names=FALSE, stringsAsFactors=FALSE)
.sc_meta <- function(path) {
  m <- jsonlite::fromJSON(file.path(path, "manifest.json"))
  .sc_check(identical(m$family,"poisson") && length(m$fixed_effects)==2 &&
              identical(as.character(m$hyperparameters),"tau_gamma2") &&
              !length(m$smooths) && m$spatial$n_areas==56,
            "Expected the Scotland Poisson model with two fixed effects, no spline and tau_gamma2 only.")
  .sc_check(length(m$beta_sd)==2 && all(m$beta_sd>0) && length(m$beta_mean)==2,
            "Check the two fixed-effect priors in manifest.json.")
  m
}
.sc_posterior <- function(model, parameter, mean, sd, q) {
  .sc_check(all(is.finite(c(mean,sd,q))) && length(q)==3 && sd>=0 && all(diff(q)>=0),
            paste("Invalid posterior summary for", model, parameter))
  data.frame(model,parameter,mean=unname(mean),sd=unname(sd),
             lower=unname(q[1]),median=unname(q[2]),upper=unname(q[3]))
}
.sc_beta <- function(obj, model, meta) {
  b <- as.matrix(obj$summary.fixed)
  labels <- gsub("[[:space:]()]","",rownames(b))
  j <- if (model=="NS-INLA") {
    a <- match(make.names(meta$fixed_effects, unique=TRUE),rownames(b))
    if (anyNA(a)) a <- match(gsub("[[:space:]()]","",meta$fixed_effects),labels)
    a
  } else c(which(labels %in% c("Intercept","b0")),which(labels %in% c("IX/10","X10")))
  .sc_check(nrow(b)==2 && length(j)==2 && !anyNA(j) && length(unique(j))==2,
            paste("Unrecognized fixed effects in",model, paste(rownames(b),collapse=", ")))
  do.call(rbind,lapply(1:2,function(i) {
    u <- b[j[i],]
    .sc_posterior(model,c("Intercept","X10")[i],u["mean"],u["sd"],
                  u[c("0.025quant","0.5quant","0.975quant")])
  }))
}

# Quantiles of a weighted empirical distribution. Retain all positive NS masses.
.sc_hyper <- function(obj, tab) {
  p <- c(.025,.5,.975)
  w <- tab[["weight"]]
  v <- tab[["tau_gamma2"]]
  .sc_check(length(w)>0 && length(w)==length(v) && all(is.finite(w)) &&
              all(w>=0) && sum(w)>0, "Invalid weight or tau_gamma2 column in weighted_theta.csv.")
  keep <- w>0
  w <- w[keep]/sum(w)
  v <- v[keep]
  .sc_check(all(is.finite(v) & v>0),"Positive-weight spatial variances must be finite and positive.")
  # H is the log-precision marginal, t = log(1 / tau_gamma2).
  H <- obj$internal.marginals.hyperpar
  if (length(H)==1L) {
    trans <- function(x) exp(-x)
  } else {
    H <- obj$marginals.hyperpar
    trans <- function(x) 1/x
  }
  .sc_check(length(H)==1L && grepl("prec",names(H)[1],ignore.case=TRUE),
            "Need the standalone Besag precision marginal. Keep return.marginals = TRUE.")
  h <- H[[1]]
  # Each row is a transformation of the same single spatial hyperparameter.
  one <- function(name,fun,decreasing) {
    z <- fun(v)
    i <- order(z)
    cw <- cumsum(w[i])
    cw[length(cw)] <- 1
    q <- vapply(p,function(a) z[i[which(cw>=a)[1]]],numeric(1))
    m <- sum(w*z)
    ns <- .sc_posterior("NS-INLA",name,m,sqrt(sum(w*(z-m)^2)),q)
    g <- function(t) fun(trans(t))
    im <- INLA::inla.emarginal(g,h)
    isd <- sqrt(INLA::inla.emarginal(function(t) (g(t)-im)^2,h))
    iq <- g(INLA::inla.qmarginal(if(decreasing) 1-p else p,h))
    rbind(ns,.sc_posterior("INLA",name,im,isd,iq))
  }
  all <- rbind(one("tau_gamma2",identity,TRUE), one("spatial_sd",sqrt,TRUE),
               one("precision",function(x) 1/x,FALSE))
  list(summary=all,ess=1/sum(w^2),w=w,v=v)
}

# Build an independent scaled Besag structure for a diagnostic check only.
# Each connected component receives its own geometric-mean scaling.
.sc_structure <- function(path, g, region_ids) {
  W <- as.matrix(INLA::inla.graph2matrix(g))
  diag(W) <- 0
  W <- W[region_ids,region_ids,drop=FALSE]
  n <- nrow(W)
  Q <- diag(rowSums(W)) - W
  K <- matrix(0,n,n)
  left <- seq_len(n)
  while (length(left)) {
    j <- left[1]
    repeat {
      a <- union(j,which(colSums(W[j,,drop=FALSE])>0))
      if (length(a)==length(j)) break
      j <- a
    }
    left <- setdiff(left,j)
    if (length(j)==1L) {
      K[j,j] <- 1
    } else {
      block <- Q[j,j]
      P <- matrix(1/length(j),length(j),length(j))
      scale <- exp(mean(log(diag(solve(block+P)-P))))
      K[j,j] <- block*scale
    }
  }
  Kns <- as.matrix(Matrix::readMM(file.path(path,"structure","K_spatial_0.mtx")))
  A <- as.matrix(Matrix::readMM(file.path(path,"structure","A.mtx")))
  A <- A[,ncol(A)-n+seq_len(n),drop=FALSE]
  ev <- eigen(K,symmetric=TRUE,only.values=TRUE)$values
  pos <- ev>1e-8
  same <- all(dim(Kns)==dim(K)) && .sc_eq(Kns,K,5e-5) &&
    qr(t(A))$rank==sum(!pos) && max(abs(A%*%K))<1e-6
  list(match=same,isolated=sum(rowSums(W)==0),rank=sum(pos),
       half_logdet=sum(log(ev[pos]))/2,max_abs_K_error=max(abs(Kns-K)))
}

.sc_data <- function(ns, standalone, Scotland, dir_path, m, graph) {
  n <- 56L
  root <- file.path(dir_path,"structure")
  obs <- .sc_csv(file.path(root,"observations.csv"))
  key <- .sc_csv(file.path(root,"regions.csv"))
  F <- as.matrix(Matrix::readMM(file.path(root,"F.mtx")))
  key <- key[order(key$spatial_column_1based),]
  ids <- as.integer(as.character(key$region_id))
  obs_id <- ids[obs$spatial_column_1based]
  label <- as.integer(as.character(Scotland$Region))
  valid <- function(x) length(x)==n && setequal(x,seq_len(n))
  .sc_check(valid(label) && valid(ids) && valid(obs_id) &&
              identical(dim(F),c(n,n+2L)) && all(Scotland$E>0),
            "Expected exactly one observation per Region (1 to 56), positive E and 58 design columns.")
  # Match exported observations by ID, never by count or rank.
  D <- data.frame(Region=label, Counts=Scotland$Counts, E=Scotland$E, X10=Scotland$X/10)
  ii <- match(D$Region,obs_id)
  .sc_check(.sc_eq(obs$y[ii],D$Counts),"Counts mismatch. Check dir_path and Region codes.")
  .sc_check(.sc_eq(obs$offset[ii],log(D$E)),"The NS offset differs from log(E). Check the exposure in Python.")
  .sc_check(.sc_eq(F[ii,1],rep(1,n)) && .sc_eq(F[ii,2],D$X10) &&
              .sc_eq(F[,2+seq_len(n)],diag(n)[obs$spatial_column_1based,]),
            "Design mismatch. Expected [intercept, X/10, spatial incidence] in the NS export.")
  a <- ns[[".args"]]
  b <- standalone[[".args"]]
  if (is.numeric(a$data$y)) .sc_check(.sc_eq(a$data$y,obs$y),"The NS fit uses different counts.")
  if (length(a$offset)==n) .sc_check(.sc_eq(a$offset,obs$offset),"The NS fit uses a different offset.")
  if (is.numeric(a$E) && length(a$E)==n)
    .sc_check(all(a$E==1),"NS must use log(E) as offset and no separate exposure.")
  if (!is.null(a$control.predictor$A) && identical(dim(a$control.predictor$A),dim(F)))
    .sc_check(.sc_eq(as.matrix(a$control.predictor$A),F),"NS fit and export use different design matrices.")
  if (!is.null(b$data$Region)) {
    standard_id <- as.integer(as.character(b$data$Region))
    .sc_check(valid(standard_id),"Invalid Region IDs in the standalone fit.")
    jj <- match(D$Region,standard_id)
  } else jj <- seq_len(n)
  if (is.numeric(b$data$Counts)) .sc_check(.sc_eq(b$data$Counts[jj],D$Counts),"INLA counts mismatch.")
  if (is.numeric(b$data$X)) .sc_check(.sc_eq(b$data$X[jj]/10,D$X10),"INLA X mismatch.")
  if (length(b$E)==n) .sc_check(.sc_eq(b$E[jj],D$E),"Expected standalone INLA to use E = E.")
  if (is.numeric(b$offset)) .sc_check(all(b$offset==0),"Expected no additional offset in standalone INLA.")

  # With a predictor matrix, INLA outputs projected rows before latent predictors.
  fitted_rows <- function(obj, projected=FALSE) {
    f <- as.matrix(obj$summary.fitted.values)
    .sc_check(nrow(f)>=n && "mean" %in% colnames(f),"Missing fitted values. Set control.predictor$compute = TRUE.")
    j <- grep("APredictor",rownames(f),ignore.case=TRUE)
    if (projected && length(j)) .sc_check(length(j)==n,"Unexpected number of projected predictors.")
    j <- if (projected && length(j)) j else seq_len(n)
    out <- f[j,"mean"]
    .sc_check(all(is.finite(out) & out>0),"Fitted Poisson means must be finite and positive.")
    unname(out)
  }
  D$mu_ns <- fitted_rows(ns,TRUE)[ii]
  D$rr_inla <- fitted_rows(standalone)[jj]
  D$mu_inla <- D$E*D$rr_inla
  D$rr_ns <- D$mu_ns/D$E
  area <- function(fit,key,ref) {
    s <- fit$summary.random[[key]]
    .sc_check(!is.null(s) && nrow(s)==n && valid(as.integer(as.character(s[,"ID"]))),
              paste("Invalid random effect block",key))
    unname(s[match(match(D$Region,ref),as.integer(as.character(s[,"ID"]))),"mean"])
  }
  D$gamma_ns <- area(ns,"area_id",ids)
  D$gamma_inla <- area(standalone,"Region",seq_len(n))
  D$residual_ns <- D$Counts-D$mu_ns
  D$residual_inla <- D$Counts-D$mu_inla
  list(districts=D[order(D$Region),],spatial=.sc_structure(dir_path,graph,ids))
}


.sc_timing <- function(dir_path,timing,m) {
  # Python's export stores logZ and ESS, but not all of the run timer.
  if (is.null(timing)) {
    f <- file.path(c(dir_path,dirname(normalizePath(dir_path))),"timing.csv")
    f <- f[file.exists(f)]
    if (length(f)) timing <- f[1L]
  }
  if (is.character(timing)) timing <- .sc_csv(timing)
  if (is.data.frame(timing)) .sc_check(nrow(timing)==1L,"timing.csv must contain one run.")
  if (!is.null(timing$fingerprint) && !is.null(m$model_id))
    .sc_check(identical(as.character(timing$fingerprint),m$model_id),"timing.csv has a different model fingerprint.")
  if (!is.null(timing$logz) && !is.null(m$diagnostics$run_log_evidence))
    .sc_check(.sc_eq(timing$logz,m$diagnostics$run_log_evidence,1e-7),"timing.csv is from another NS run.")
  if (is.null(timing)) message("NS sampling seconds and calls unavailable. See the optional timing.csv step.")
  timing
}

.sc_mlik <- function(obj, type) {
  z <- obj$mlik
  if (is.null(z)) return(NA_real_)
  labels <- if (is.null(dim(z))) names(z) else rownames(z)
  j <- grep(type,labels,ignore.case=TRUE)
  if (!length(j) && !length(labels) && length(z)==2)
    j <- if(type=="integration") 1 else 2
  if (length(j)==1) as.numeric(z)[j] else NA_real_
}

.sc_score <- function(model,obs,mu) {
  e <- obs-mu
  data.frame(model,n=length(obs),RMSE=sqrt(mean(e^2)), MAE=mean(abs(e)),
             bias=mean(mu-obs),observed_total=sum(obs),fitted_total=sum(mu))
}
.sc_default_match <- function(b,m) {
  p <- b[[".args"]]$control.fixed
  if (is.null(p)) return(NA)
  # INLA may store a scalar or a named list for the slope prior.
  slope <- function(x) {
    if (is.list(x)) {
      for (k in c("I(X/10)","X10","default")) if(!is.null(x[[k]])) return(.sc_num(x[[k]]))
    }
    .sc_num(x)
  }
  mu <- c(.sc_num(p$mean.intercept),slope(p$mean))
  pr <- c(.sc_num(p$prec.intercept),slope(p$prec))
  if (anyNA(c(mu,pr))) return(NA)
  .sc_eq(mu,m$beta_mean) && .sc_eq(pr,1/m$beta_sd^2)
}

# Optional. Fit only standalone INLA with the NS fixed priors and PC prior.
# No NS samples or weights are passed to this independent fit.
scotland_matched_inla <- function(Scotland, dir_path,
    graph=system.file("demodata/scotland.graph",package="INLA"), verbose=FALSE) {
  m <- .sc_meta(dir_path)
  h <- m$prior_variances$tau_gamma2
  .sc_check(identical(h$family,"pc_sd") && h$x>0 && h$y>0 && h$y<1,
            "This optional refit expects the Python pc_sd(u, alpha) prior.")
  ids <- .sc_csv(file.path(dir_path,"structure","regions.csv"))
  ids <- ids$region_id[order(ids$spatial_column_1based)]
  .sc_check(.sc_structure(dir_path,graph,as.integer(ids))$match,
            "The exported precision is different from the scaled Scotland graph. Verify scaling before matching.")
  fixed <- list(mean.intercept=m$beta_mean[1],prec.intercept=1/m$beta_sd[1]^2,
                mean=m$beta_mean[2],prec=1/m$beta_sd[2]^2)
  pc <- list(prec=list(prior="pc.prec",param=c(h$x,h$y)))
  form <- Counts ~ 1 + I(X/10) +
    f(Region,model="besag",graph=graph,scale.model=TRUE,constr=TRUE,
      adjust.for.con.comp=TRUE,hyper=pc)
  ans <- INLA::inla(form, family="poisson", data=Scotland, E=E,
                    control.fixed=fixed, control.predictor=list(compute=TRUE),
                    control.compute=list(dic=TRUE,waic=TRUE,cpo=TRUE),verbose=verbose)
  attr(ans,"scotland_pc") <- c(h$x,h$y)
  ans
}

compare_scotland <- function(fit, mod.car, Scotland, dir_path, time_inla=NULL,
     timing=NULL, time_recovery=NULL, out=file.path(dir_path,"comparison_scotland"),
     graph=system.file("demodata/scotland.graph",package="INLA"),
     inla_pc=c(1,.1), formats=c("pdf","png","jpg"), dpi=300) {
  m <- .sc_meta(dir_path)
  t <- .sc_timing(dir_path,timing,m)
  d <- m$diagnostics
  S <- .sc_data(fit,mod.car,Scotland,dir_path,m,graph)
  D <- S$districts
  tab <- .sc_csv(file.path(dir_path,"weighted_theta.csv"))
  H <- .sc_hyper(mod.car,tab)
  info <- attr(fit,"ns_info")
  if (!is.null(d$weight_ess))
    .sc_check(.sc_eq(H$ess,d$weight_ess,1e-5),"NS weights and manifest disagree.")
  if (!is.null(info$design)) {
    .sc_check(ncol(info$design)==2,"Expected a one-hyperparameter NS fit.")
    if (!is.null(info$mean_only$enabled))
      .sc_check(identical(info$mean_only$enabled,m$mean_only$enabled),
                "NS fit and export use different mean-only correction settings.")
    if (!is.null(info$full_points))
      .sc_check(info$full_points==length(H$w),"NS fit and export have different full integration sizes.")
    if (nrow(info$design)==length(H$w)) {
      .sc_check(.sc_eq(info$design[,1],-log(H$v)) && .sc_eq(info$design[,2],H$w),
                "The full NS posterior in fit does not match weighted_theta.csv.")
    } else message("Reduced NS design. Beta and predictions use fit. Theta uses all exported weights.")
  }
  beta <- rbind(.sc_beta(fit,"NS-INLA",m),.sc_beta(mod.car,"INLA",m))
  beta <- beta[order(match(beta$parameter,c("Intercept","X10"))),]
  rownames(beta) <- NULL
  theta <- H$summary[H$summary$parameter=="tau_gamma2",]
  performance <- rbind(.sc_score("NS-INLA",D$Counts,D$mu_ns),
                       .sc_score("INLA",D$Counts,D$mu_inla))
  sec <- .sc_elapsed(time_inla,mod.car)
  sec_recovery <- .sc_elapsed(time_recovery,fit)
  sec_ns <- .sc_num(t$wall_seconds)
  performance$runtime_seconds <- c(sec_ns+sec_recovery,sec)
  diagnostics <- data.frame(
    model="NS-INLA",nlive=.sc_num(m$sampler$nlive),seed=.sc_num(m$sampler$seed),
    mean_only=isTRUE(m$mean_only$enabled), reweighted=isTRUE(d$reweighted),
    positive_points=length(H$w), recovery_points=.sc_num(nrow(info$design)),
    ESS=H$ess,like_calls=.sc_num(t$like_calls),dynesty_ncall_sum=.sc_num(t$dynesty_ncall_sum),
    failures=if (is.null(t$failures)) .sc_num(m$numerics$likelihood_failures) else .sc_num(t$failures),
    sampling_s=sec_ns,recovery_s=sec_recovery,combined_s=sec_ns+sec_recovery,
    recovery_clock=if(is.null(time_recovery)) "INLA_Total" else "elapsed",
    standalone_s=sec, standalone_clock=if(is.null(time_inla)) "INLA_Total" else "elapsed")
  raw <- .sc_mlik(mod.car,"integration")
  evidence <- data.frame(model=c("NS-INLA","INLA","INLA"),
    estimate=c("Dynesty","integration","Gaussian"),
    log_value=c(.sc_num(d$log_evidence),raw,.sc_mlik(mod.car,"Gaussian")),
    logZ_SE=c(if(isTRUE(d$reweighted)) NA_real_ else .sc_num(d$run_logzerr),NA_real_,NA_real_))
  # No use of fit$mlik. The supplied masses determine the NS latent mixture.
  performance$log_evidence_raw <- evidence$log_value[1:2]
  performance$logZ_SE <- evidence$logZ_SE[1:2]
  performance$ESS <- c(H$ess,NA_real_)
  performance$like_calls <- c(diagnostics$like_calls,NA_real_)
  performance$DIC <- c(NA_real_,.sc_num(mod.car$dic$dic))
  performance$WAIC <- c(NA_real_,.sc_num(mod.car$waic$waic))
  # The graph, priors and normalization conventions matter for evidence.
  if (!is.null(attr(mod.car,"scotland_pc"))) inla_pc <- attr(mod.car,"scotland_pc")
  hp <- m$prior_variances$tau_gamma2
  fixed_ok <- .sc_default_match(mod.car,m)
  pc_ok <- identical(hp$family,"pc_sd") && .sc_eq(c(hp$x,hp$y),inla_pc)
  checks <- data.frame(scaled_graph_match=S$spatial$match,
    max_K_difference=S$spatial$max_abs_K_error,graph_rank=S$spatial$rank,
    isolates=S$spatial$isolated, fixed_priors_match=fixed_ok, stated_pc_match=pc_ok,
    NS_prior=as.character(hp$family),NS_prior_x=.sc_num(hp$x),NS_prior_y=.sc_num(hp$y),
    INLA_pc_u=inla_pc[1],INLA_pc_alpha=inla_pc[2],
    besag_half_log_pseudodet=S$spatial$half_logdet)
  if (!isTRUE(fixed_ok)) message("Fixed priors differ or could not be verified. Treat evidence as diagnostic.")
  if (!pc_ok) message("The NS prior differs from the stated INLA PC prior.")
  if (!S$spatial$match) message("Graph scaling or constraints differ. Spatial variance scales may not be comparable.")
  ans <- list(beta=beta,theta=theta,hyper=theta,theta_scales=H$summary,
              performance=performance,diagnostics=diagnostics,evidence=evidence,
              districts=D,checks=checks,out=out)
  dir.create(out,recursive=TRUE,showWarnings=FALSE)
  .sc_check(dir.exists(out),"Cannot create the comparison output folder.")
  for (k in setdiff(names(ans),c("out","hyper"))) {
    write.table(ans[[k]],file.path(out,paste0(k,".csv")),sep=",",dec=".",
                row.names=FALSE,col.names=TRUE,quote=FALSE,na="NA")
  }
  .sc_tex(ans)
  .sc_plots(ans,formats,dpi)
  notes <- c(
    "Scotland lip cancer | NS-INLA and independent INLA",
    paste("R-INLA",as.character(utils::packageVersion("INLA"))),
    "beta contains the intercept and the slope per ten units of X. Intervals are equal-tailed 95% posterior intervals.",
    "theta is the scale variance of the spatial field. theta_scales gives equivalent SD and precision summaries.",
    "Predicted counts include exposure once. Standalone fitted values are relative risks, NS fitted values include log(E).",
    "All errors are in-sample. Bias is mean(fitted counts minus observed counts). DIC and WAIC are standalone only.",
    "NS runtime adds sampling and latent recovery, excluding export. Missing timers remain NA. INLA_Total is an internal timer.",
    "NS ESS is 1/sum(w^2). The evidence table uses the Python log evidence and standalone INLA mlik.",
    "Use the raw log values for diagnostics only. A flat intercept prior prevents absolute evidence comparison.",
    "For Besag, check whether your installed INLA omits half the log generalized determinant. The checks table reports this term separately.",
    "The stated INLA PC parameters default to the supplied code, c(1,0.1). Override inla_pc if those parameters changed.",
    "Reference: https://inla.r-inla-download.org/r-inla.org/doc/latent/besag.pdf",
    "Reference: https://inla.r-inla-download.org/r-inla.org/doc/prior/pc.prec.pdf")
  writeLines(notes,file.path(out,"readme.txt"))
  message("Saved Scotland tables and plots in ",normalizePath(out,winslash="/"))
  ans
}


# Plain LaTeX fragments require no extra table packages.
.sc_tex <- function(ans) {
  f <- function(x,d=3) ifelse(is.finite(x),formatC(x,format="f",digits=d,decimal.mark="."),"--")
  table_file <- function(name,caption,cols,header,rows,note=NULL) {
    body <- c("\\begin{table}[htbp]","\\centering","\\small",
              paste0("\\caption{",caption,"}"),paste0("\\label{tab:scotland_",name,"}"),
              paste0("\\begin{tabular}{",cols,"}"),"\\hline",
              paste0(header," \\\\"),"\\hline",paste0(rows," \\\\"),
              "\\hline","\\end{tabular}",
              if(!is.null(note)) c("\\par\\smallskip",paste0("\\parbox{0.95\\linewidth}{\\footnotesize ",note,"}")),
              "\\end{table}")
    writeLines(body,file.path(ans$out,paste0(name,".tex")))
  }
  for(k in c("beta","theta")) {
    z <- ans[[k]]
    labels <- c(Intercept="$\\beta_0$",X10="$\\beta_1$",tau_gamma2="$\\tau_{\\gamma}^{2}$")
    rows <- paste(labels[z$parameter],z$model,f(z$mean),f(z$sd),f(z$median),
                  paste0("[",f(z$lower),", ",f(z$upper),"]"),sep=" & ")
    title <- if(k=="beta") "Posterior fixed effects for Scotland. The slope corresponds to a ten-unit increase in $X$." else
      "Posterior spatial variance for the Scotland lip-cancer model."
    table_file(k,title,"llrrrc","Parameter & Method & Mean & SD & Median & 95\\% CrI",rows)
  }
  z <- ans$performance
  rows <- paste(z$model,f(z$RMSE),f(z$MAE),f(z$bias),f(z$fitted_total,1),f(z$runtime_seconds,2),sep=" & ")
  table_file("performance","In-sample fit to lip-cancer counts in 56 Scottish districts.",
             "lrrrrr","Method & RMSE & MAE & Bias & Fitted total & Time (s)",rows,
             "Bias is the average fitted count minus the average observed count. NS-INLA time includes both stages when available. A dash indicates missing timing data.")
  ev <- ans$evidence
  table_file("evidence","Raw log-evidence diagnostics for the Scotland fits.",
             "llrr","Method & Estimate & Log value & NS SE",
             paste(ev$model,ev$estimate,f(ev$log_value),f(ev$logZ_SE),sep=" & "),
             "The raw values use method-specific normalization. Check proper, matching priors and the Besag normalization before comparing evidence.")
  t <- ans$diagnostics
  table_file("diagnostics","Nested sampling and latent recovery for Scotland.",
    "rrrrrr","Live points & Calls & ESS & Failures & NS (s) & Recovery (s)",
    paste(f(t$nlive,0),f(t$like_calls,0),f(t$ESS,1),f(t$failures,0),f(t$sampling_s,2),f(t$recovery_s,2),sep=" & "))
}

.sc_col <- c("NS-INLA"="#216AA1","INLA"="#C24B1A")
.sc_plot_intervals <- function(ans) {
  z <- rbind(ans$beta,ans$theta)
  titles <- list(expression(beta[0]),expression(beta[1]),expression(tau[gamma]^2))
  subtitles <- c("Intercept","Slope for X / 10","Spatial variance")
  layout(rbind(1:3,rep(4,3)),heights=c(5.3,1))
  par(cex=1,mar=c(3.0,4.0,5.05,.9),las=1,bty="n",family="sans",fg="#222C37",
      col.axis="#384758",mgp=c(2,.6,0))
  for(i in 1:3) {
    q <- z[z$parameter==c("Intercept","X10","tau_gamma2")[i],]
    r <- range(q$lower,q$upper)
    lim <- r+c(-1,1)*max(.01,diff(r)*.12)
    if(i==3) lim[1] <- max(0,lim[1])
    plot.new()
    plot.window(c(.36,2.64),lim,xaxs="i",yaxs="i")
    at <- pretty(lim,n=5)
    at <- at[at>=lim[1] & at<=lim[2]]
    abline(h=at,col="#E2E8ED",lwd=1)
    if(i<=2 && prod(lim)<=0) abline(h=0,col="#8292A0",lty=3,lwd=1.5)
    axis(2,at=at,tick=FALSE,cex.axis=1.1)
    title(main=titles[[i]],line=2.85,cex.main=1.78)
    mtext(subtitles[i],3,line=.52,cex=1.1,col="#40546A")
    for(j in 1:2) {
      col <- .sc_col[q$model[j]]
      axis(1,at=j,labels=q$model[j],tick=FALSE,font=2,cex.axis=1.14,col.axis=col)
      segments(j,q$lower[j],j,q$upper[j],lwd=2.6,col=col)
      ends <- c(q$lower[j],q$upper[j])
      segments(j-.083,ends,j+.083,ends,lwd=2.6,col=col)
      segments(j-.175,q$median[j],j+.175,q$median[j],lwd=3.0,col=col)
      points(j,q$mean[j],pch=21,bg=col,col="white",lwd=1.5,cex=1.85)
    }
  }
  # Separate panel with measured label widths, no overlay on the third axis.
  par(mar=rep(0,4),cex=1)
  plot.new()
  plot.window(c(0,1),c(0,1),xaxs="i",yaxs="i")
  labs <- c("Posterior mean","Posterior median","95% credible interval")
  x <- c(.075,.373,.68)
  ink <- "#25374A"
  size <- min(1.13,.263/max(strwidth(labs)))
  points(x[1],.54,pch=16,cex=1.55,col=ink)
  segments(x[2]-.016,.54,x[2]+.016,.54,lwd=3,col=ink)
  segments(x[3],.38,x[3],.70,lwd=2,col=ink)
  segments(x[3]-.009,c(.38,.70),x[3]+.009,c(.38,.70),lwd=2,col=ink)
  text(x+.026,.54,labs,adj=c(0,.5),cex=size,col=ink)
}
.sc_plot_counts <- function(ans) {
  d <- ans$districts
  lim <- c(0,max(d$Counts,d$mu_ns,d$mu_inla)*1.055)
  par(mfrow=c(1,2),cex=1,mar=c(4.4,4.4,3,1),bty="l",las=1,family="sans",
      col.axis="#3F4A55",col.lab="#25374A",mgp=c(2.6,.72,0))
  for(j in 1:2) {
    y <- if(j==1) d$mu_ns else d$mu_inla
    plot(d$Counts,y,xlim=c(-1,lim[2]),ylim=c(-1,lim[2]),type="n",xaxs="i",yaxs="i",cex.axis=1.03,
         xlab="Observed cases",ylab="Posterior mean count",cex.lab=1.14)
    abline(h=axTicks(2),v=axTicks(1),col="#E8EDF2")
    abline(a=0,b=1,lty=2,lwd=1.7,col="#778795")
    points(d$Counts,y,pch=21,bg=adjustcolor(.sc_col[j],alpha.f=.8),col="white",cex=1.4)
    title(main=names(.sc_col)[j],col.main=.sc_col[j],line=1,cex.main=1.36)
    text(lim[2]*.045,lim[2]*.95,sprintf("RMSE  %.3f     MAE  %.3f",
         ans$performance$RMSE[j],ans$performance$MAE[j]),adj=c(0,1),cex=1.02,col="#25374A")
  }
}
.sc_plot_districts <- function(ans) {
  d <- ans$districts
  layout(matrix(1:3,ncol=1),heights=c(1,1,.22))
  par(cex=1,mar=c(2.6,4.4,2.7,1),bty="n",las=1,family="sans",col.axis="#435369",mgp=c(2.6,.65,0))
  for (j in 1:2) {
    u <- if(j==1) d$rr_ns else d$gamma_ns
    v <- if(j==1) d$rr_inla else d$gamma_inla
    x <- d$Region
    plot(x,u,type="n",xlab="",ylab="",ylim=range(u,v),xaxt="n",xlim=c(.2,56.8),xaxs="i")
    at <- c(1,seq(5,55,5))
    axis(1,at=at,tick=FALSE)
    abline(h=axTicks(2),col="#E2E8ED")
    abline(h=2-j,lty=2,col="#788998",lwd=1.5)
    points(x-.14,u,pch=16,col=.sc_col[1],cex=1.05)
    points(x+.14,v,pch=17,col=.sc_col[2],cex=1.03)
    title(main=c("Posterior mean relative risk","Posterior mean spatial effect on the log scale")[j],
          adj=0,line=1,cex.main=1.2,col.main="#25374A")
  }
  par(mar=rep(0,4))
  plot.new()
  text(.115,.47,"District ID",col="#435369",cex=1.08)
  legend(.52,.47,names(.sc_col),xjust=.5,yjust=.5,col=.sc_col,pch=c(16,17),
         bty="n",horiz=TRUE,pt.cex=1.3,cex=1.15)
}
.sc_plots <- function(ans,formats,dpi) {
  files <- list(posterior_intervals=.sc_plot_intervals,
                fitted_counts=.sc_plot_counts,district_effects=.sc_plot_districts)
  save_one <- function(name,fmt) {
    path <- file.path(ans$out,paste0(name,".",fmt))
    h <- if (name=="district_effects") 7.3 else 5.5
    switch(fmt,
      pdf=if(capabilities("cairo")) {
        cairo_pdf(path,width=12,height=h,pointsize=12,family="sans")
      } else pdf(path,width=12,height=h,pointsize=12,useDingbats=FALSE),
      png=png(path,width=12,height=h,units="in",res=dpi,pointsize=12,bg="white"),
      jpg=jpeg(path,width=12,height=h,units="in",res=dpi,pointsize=12,bg="white",quality=98),
      stop("Choose formats from pdf, png and jpg."))
    on.exit(dev.off())
    files[[name]](ans)
  }
  for(k in names(files)) for(fmt in unique(tolower(formats))) save_one(k,fmt)
  invisible(NULL)
}

