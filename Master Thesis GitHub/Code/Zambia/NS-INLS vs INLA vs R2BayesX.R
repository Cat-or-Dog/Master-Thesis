library(R2BayesX)

# Working directory
setwd("G:/Master Thesis GitHub/Results/Zambia")

# 1. Load data and boundary map
data("ZambiaNutrition", package = "R2BayesX")
data("ZambiaBnd", package = "R2BayesX")

# setwd("G:/Master Thesis GitHub/Results/Zambia/R2BayesX")
dir.create("R2BayesX/zambia_compare", recursive = TRUE, showWarnings = TRUE)

dat_bayesx <- droplevels(
  ZambiaNutrition[complete.cases(ZambiaNutrition), ]
)

# Check factor levels
lapply(
  dat_bayesx[c(
    "memployment",
    "meducation",
    "urban",
    "gender"
  )],
  levels
)
##############Specify the encoding, align with the one used by NS-INLA implementation.

# Employment
dat_bayesx$memploymentno <- ifelse(
  dat_bayesx$memployment == "no", 1, -1
)

# Education
dat_bayesx$meducationno <- ifelse(
  dat_bayesx$meducation == "no", 1,
  ifelse(dat_bayesx$meducation == "secondary", -1, 0)
)

dat_bayesx$meducationprimary <- ifelse(
  dat_bayesx$meducation == "primary", 1,
  ifelse(dat_bayesx$meducation == "secondary", -1, 0)
)

# Urban
dat_bayesx$urbanno <- ifelse(
  dat_bayesx$urban == "no", 1, -1
)

# Gender
dat_bayesx$genderfemale <- ifelse(
  dat_bayesx$gender == "female", 1, -1
)

a_ig <- 1.0
b_ig <- 0.005
nrknots <- 20L

# Spatial neighbourhood
ZambiaGra <- bnd2gra(
  ZambiaBnd,
  npoints = 2
)

# Verify district IDs
stopifnot(
  all(as.character(dat_bayesx$district) %in%
        rownames(ZambiaGra))
)

# Fit model
set.seed(2026)

time_mcmc <- system.time({
  
  fit_mcmc <- bayesx(
    
    stunting ~
      memploymentno +
      meducationno +
      meducationprimary +
      urbanno +
      genderfemale +
      
      sx(
        mbmi,
        bs = "ps",
        by = NA,
        degree = 3,
        knots = nrknots,
        order = 2,
        a = a_ig,
        b = b_ig
      ) +
      
      sx(
        agechild,
        bs = "ps",
        by = NA,
        degree = 3,
        knots = nrknots,
        order = 2,
        a = a_ig,
        b = b_ig
      ) +
      
      sx(
        district,
        bs = "mrf",
        by = NA,
        map = ZambiaGra,
        a = a_ig,
        b = b_ig
      ),
    
    data = dat_bayesx,
    
    family = "gaussian",
    method = "MCMC",
    
    hyp.prior = c(a_ig, b_ig),
    
    iterations = 52000,
    burnin = 2000,
    step = 10,
    
    seed = 2026
  )
  
})

summary(fit_mcmc)
print(time_mcmc)


out_dir <- paste0(
  "G:/Master Thesis GitHub/Results/Zambia/",
  "R2BayesX/zambia_compare"
)


saveRDS(
  list(
    model = fit_mcmc,
    timing = time_mcmc,
    data = dat_bayesx,
    graph = ZambiaGra,
    boundary = ZambiaBnd,
    a_ig = a_ig,
    b_ig = b_ig,
    nrknots = nrknots,
    encoding = "sum-to-zero",
    session = sessionInfo()
  ),
  file.path(out_dir, "zambia_mcmc_complete.rds")
)

capture.output(
  summary(fit_mcmc),
  file = file.path(out_dir, "summary_mcmc.txt")
)



#################### INLA
library(INLA)
library(Matrix)
library(splines)

set.seed(2026)

# Output directory
out_dir_INLA <- "INLA/zambia_compare"

dir.create(
  out_dir_INLA,
  recursive = TRUE,
  showWarnings = FALSE
)

# Load previous experiment
res_mcmc <- readRDS(
  "./R2BayesX/zambia_compare/zambia_mcmc_complete.rds"
)

dat <- dat_bayesx
ZambiaGra <- res_mcmc$graph
ZambiaBnd <- res_mcmc$boundary

# Hyperparameters
a_ig <- 1.0
b_ig <- 0.005

nrknots <- 20L
degree <- 3L

# Check dataset
str(dat)
dim(dat)

# Original graph Laplacian
Q <- as.matrix(ZambiaGra)

# Convert to binary adjacency
W <- -Q
diag(W) <- 0

# District IDs
ids <- rownames(W)

stopifnot(
  !is.null(ids),
  !anyDuplicated(ids),
  identical(ids, colnames(W))
)

# Match observations to spatial indices
dat$district_id <- match(
  as.character(dat$district),
  ids
)

stopifnot(!anyNA(dat$district_id))

# Construct INLA graph
graph <- inla.read.graph(
  Matrix(W, sparse = TRUE)
)

# Diagnostics
print(graph$n)
print(graph$cc$n)
print(table(dat$district_id))

stopifnot(
  graph$cc$n == 1L,
  all(rowSums(W) > 0)
)


# Common precision hyperprior
hyper_ig <- list(
  prec = list(
    prior = "loggamma",
    param = c(a_ig, b_ig)
  )
)

fixed_prior <- list(
  mean = 0,
  prec = 1 / 5^2,
  mean.intercept = 0,
  prec.intercept = 1 / 5^2
)


#####Construct the B-Spline
make_bspline <- function(x, nrknots = 20L, degree = 3L) {
  
  stopifnot(
    all(is.finite(x)),
    nrknots >= 2L,
    diff(range(x)) > 0
  )
  
  # Equally spaced knots including both endpoints
  knots_inner <- seq(
    min(x),
    max(x),
    length.out = nrknots
  )
  
  # Knot spacing
  h <- knots_inner[2] - knots_inner[1]
  
  # Extend knot sequence on both sides
  knots_full <- c(
    min(x) - rev(seq_len(degree)) * h,
    knots_inner,
    max(x) + seq_len(degree) * h
  )
  
  # B-spline design matrix
  B <- splines::splineDesign(
    knots = knots_full,
    x = x,
    ord = degree + 1L,
    outer.ok = TRUE,
    sparse = TRUE
  )
  
  stopifnot(
    ncol(B) == nrknots + degree - 1L,
    max(abs(rowSums(B) - 1)) < 1e-8
  )
  
  list(
    B = B,
    knots = knots_full,
    degree = degree,
    m = ncol(B)
  )
}

##########Construct both nonlinear effects
bs_mbmi <- make_bspline(
  dat$mbmi
)

bs_agechild <- make_bspline(
  dat$agechild
)

B_mbmi <- bs_mbmi$B
B_agechild <- bs_agechild$B

dim(B_mbmi)
dim(B_agechild)

#######Specify the identifiability constraints
make_rw2_constraints <- function(m) {
  
  j <- seq_len(m)
  
  A <- rbind(
    rep(1, m),
    j - mean(j)
  )
  
  # Normalize constraint rows
  A <- A / sqrt(rowSums(A^2))
  
  list(
    A = A,
    e = c(0, 0)
  )
}

constraint_mbmi <- make_rw2_constraints(
  ncol(B_mbmi)
)

constraint_agechild <- make_rw2_constraints(
  ncol(B_agechild)
)

#######Construct the joint design matrix using INLA.stack()
X <- data.frame(
  Intercept = 1,
  dat[, c(
    "memploymentno",
    "meducationno",
    "meducationprimary",
    "urbanno",
    "genderfemale",
    "mbmi",
    "agechild"
  )]
)

print(colnames(X))

########Spatial Incidence matrix
n <- nrow(dat)
G <- nrow(W)

Z_gamma <- sparseMatrix(
  i = seq_len(n),
  j = dat$district_id,
  x = 1,
  dims = c(n, G)
)

stopifnot(all(rowSums(Z_gamma) == 1))

######Combine all components
stack <- inla.stack(
  
  data = list(
    y = dat$stunting
  ),
  
  A = list(
    1,
    B_mbmi,
    B_agechild,
    Z_gamma
  ),
  
  effects = list(
    
    X,
    
    list(
      idx_mbmi = seq_len(ncol(B_mbmi))
    ),
    
    list(
      idx_agechild = seq_len(ncol(B_agechild))
    ),
    
    list(
      idx_district = seq_len(G)
    )
  ),
  
  tag = "estimation",
  
  compress = FALSE,
  remove.unused = FALSE
)

######Fit the model using INLA
fixed_terms <- paste(
  colnames(X),
  collapse = " + "
)

formula_inla <- as.formula(
  paste0(
    "y ~ -1 + ", fixed_terms,
    
    " + f(idx_mbmi,
           model = 'rw2',
           scale.model = FALSE,
           constr = FALSE,
           rankdef = 2,
           extraconstr = constraint_mbmi,
           hyper = hyper_ig)",
    
    " + f(idx_agechild,
           model = 'rw2',
           scale.model = FALSE,
           constr = FALSE,
           rankdef = 2,
           extraconstr = constraint_agechild,
           hyper = hyper_ig)",
    
    " + f(idx_district,
           model = 'besag',
           graph = graph,
           scale.model = FALSE,
           constr = TRUE,
           hyper = hyper_ig)"
  )
)

print(formula_inla)

#########Model fitting
time_inla <- system.time({
  
  fit_inla <- inla(
    
    formula_inla,
    
    family = "gaussian",
    
    data = inla.stack.data(stack),
    
    control.family = list(
      hyper = hyper_ig
    ),
    
    control.fixed = fixed_prior,
    
    control.predictor = list(
      A = inla.stack.A(stack),
      compute = TRUE
    ),
    
    control.compute = list(
      dic = TRUE,
      waic = TRUE,
      cpo = TRUE,
      mlik = TRUE,
      config = TRUE
    ),
    
    control.inla = list(
      strategy = "gaussian",
      int.strategy = "ccd"
    ),
    
    num.threads = "1:1",
    
    verbose = FALSE
  )
  
})

summary(fit_inla)

print(time_inla)
#########Extract Posterior results
beta_inla <- fit_inla$summary.fixed

print(beta_inla)

##Hyperparameters
print(fit_inla$summary.hyperpar)

variance_marginals <- lapply(
  fit_inla$marginals.hyperpar,
  function(m) {
    inla.tmarginal(
      function(x) 1 / x,
      m
    )
  }
)

variance_summary <- do.call(
  rbind,
  lapply(variance_marginals, function(m) {
    
    mu <- inla.emarginal(
      function(x) x,
      m
    )
    
    m2 <- inla.emarginal(
      function(x) x^2,
      m
    )
    
    c(
      mean = mu,
      sd = sqrt(max(0, m2 - mu^2)),
      lower = inla.qmarginal(0.025, m),
      median = inla.qmarginal(0.5, m),
      upper = inla.qmarginal(0.975, m)
    )
  })
)

rownames(variance_summary) <- sub(
  "Precision",
  "Variance",
  rownames(variance_summary)
)

print(variance_summary)

#####Spatial effects
spatial_inla <- fit_inla$summary.random$idx_district

spatial_inla$district <- ids[
  as.integer(spatial_inla$ID)
]

head(spatial_inla)

# Verify sum-to-zero constraint
sum(spatial_inla$mean)

#######Spatial Coefficients and nonlinear effects
b_mbmi <- fit_inla$summary.random$idx_mbmi

b_agechild <- fit_inla$summary.random$idx_agechild

# Nonlinear deviations
f_mbmi <- drop(
  as.matrix(B_mbmi %*% b_mbmi$mean)
)

f_agechild <- drop(
  as.matrix(B_agechild %*% b_agechild$mean)
)
####For comparing with BayesX, we need to recover the total nonlinear effects
total_mbmi <-
  beta_inla["mbmi", "mean"] * dat$mbmi +
  f_mbmi

total_agechild <-
  beta_inla["agechild", "mean"] * dat$agechild +
  f_agechild

#####Center Both Curves
total_mbmi_centered <-
  total_mbmi - mean(total_mbmi)

total_agechild_centered <-
  total_agechild - mean(total_agechild)

####Fitted values
idx <- inla.stack.index(
  stack,
  tag = "estimation"
)$data

fitted_inla <- fit_inla$summary.fitted.values[idx, ]

observations_inla <- data.frame(
  district = dat$district,
  observed = dat$stunting,
  
  mbmi = dat$mbmi,
  agechild = dat$agechild,
  
  f_mbmi = f_mbmi,
  f_agechild = f_agechild,
  
  total_mbmi = total_mbmi_centered,
  total_agechild = total_agechild_centered,
  
  spatial = spatial_inla$mean[dat$district_id],
  
  eta_mean = fitted_inla$mean,
  eta_sd = fitted_inla$sd,
  eta_lower = fitted_inla$`0.025quant`,
  eta_upper = fitted_inla$`0.975quant`
)

head(observations_inla)

####Marginal likelihood and Performances
# Log marginal likelihood
print(fit_inla$mlik)

# DIC
print(fit_inla$dic$dic)

# WAIC
print(fit_inla$waic$waic)

# Runtime
print(time_inla)

# RMSE
rmse_inla <- sqrt(
  mean(
    (observations_inla$observed -
       observations_inla$eta_mean)^2
  )
)

# MAE
mae_inla <- mean(
  abs(
    observations_inla$observed -
      observations_inla$eta_mean
  )
)

print(rmse_inla)
print(mae_inla)

######Save all results
# Complete fitted model
saveRDS(
  fit_inla,
  file.path(out_dir_INLA, "fit_inla.rds")
)

# Complete experiment
saveRDS(
  list(
    model = fit_inla,
    timing = time_inla,
    data = dat,
    graph = graph,
    ZambiaGra = ZambiaGra,
    boundary = ZambiaBnd,
    adjacency = W,
    stack = stack,
    X = X,
    bs_mbmi = bs_mbmi,
    bs_agechild = bs_agechild,
    variance_marginals = variance_marginals,
    a_ig = a_ig,
    b_ig = b_ig,
    nrknots = nrknots,
    degree = 3,
    session = sessionInfo()
  ),
  file.path(out_dir_INLA, "zambia_inla_complete.rds")
)

# Model summary
capture.output(
  summary(fit_inla),
  file = file.path(out_dir_INLA, "summary_inla.txt")
)

# Posterior fixed effects
write.csv(
  beta_inla,
  file.path(out_dir_INLA, "beta_inla.csv")
)

# Posterior hyperparameters on variance scale
write.csv(
  variance_summary,
  file.path(out_dir_INLA, "hyperparameters_inla.csv")
)

# Posterior spatial effects
write.csv(
  spatial_inla,
  file.path(out_dir_INLA, "spatial_inla.csv"),
  row.names = FALSE
)

# Posterior spline coefficients
write.csv(
  b_mbmi,
  file.path(out_dir_INLA, "coefficients_mbmi.csv"),
  row.names = FALSE
)

write.csv(
  b_agechild,
  file.path(out_dir_INLA, "coefficients_agechild.csv"),
  row.names = FALSE
)

# Observation-level results
write.csv(
  observations_inla,
  file.path(out_dir_INLA, "observations_inla.csv"),
  row.names = FALSE
)

# Runtime and performance
performance_inla <- data.frame(
  method = "INLA",
  runtime_seconds = unname(time_inla["elapsed"]),
  RMSE = rmse_inla,
  MAE = mae_inla,
  DIC = fit_inla$dic$dic,
  WAIC = fit_inla$waic$waic
)

write.csv(
  performance_inla,
  file.path(out_dir_INLA, "performance_inla.csv"),
  row.names = FALSE
)

write.csv(
  fit_inla$mlik,
  file.path(out_dir_INLA, "log_evidence_inla.csv")
)

####################################################Compare all algorithms
### First, the hyperparameters
# Nested sampling
# ns_hyper <- read.csv(
#   "G:/Master Thesis GitHub/Results/Zambia/loguniform_prior_static_nlive_1000/hyperparameters.csv"
# )
ns_hyper <- read.csv(
  "G:/Master Thesis GitHub/Results/Zambia/inverse_gamma_prior_static_nlive_1000/hyperparameters.csv"
)


# R2BayesX
bx <- summary(fit_mcmc)[[1]]
bx
bayesx_hyper <- rbind(
  bx$variance[, 1:5, drop = FALSE],
  bx$smooth.hyp[c("sx(mbmi)", "sx(agechild)", "sx(district):mrf"), 1:5]
)
bayesx_hyper
# INLA (already transformed to variance scale)
inla_hyper <- variance_summary[
  sapply(c("Gaussian", "idx_mbmi", "idx_agechild", "idx_district"),
         function(x) grep(x, rownames(variance_summary), ignore.case = TRUE)),
  1:5
]

# Combine posterior summaries
colnames(bayesx_hyper) <- colnames(inla_hyper) <- names(ns_hyper)[2:6]

comparison_hyper <- rbind(
  data.frame(method = "NS", ns_hyper),
  data.frame(method = "R2BayesX", parameter = ns_hyper$parameter, bayesx_hyper),
  data.frame(method = "INLA", parameter = ns_hyper$parameter, inla_hyper)
)

# Group by hyperparameter
comparison_hyper <- comparison_hyper[
  order(match(comparison_hyper$parameter, ns_hyper$parameter)), 
]

rownames(comparison_hyper) <- NULL

print(comparison_hyper, digits = 3)

#########Fixed effects
# Nested sampling
# ns_beta <- read.csv(
#   "G:/Master Thesis GitHub/Results/Zambia/loguniform_prior_static_nlive_1000/analysis/beta_summary.csv"
# )[, 1:6]
ns_beta <- read.csv(
  "G:/Master Thesis GitHub/Results/Zambia/inverse_gamma_prior_static_nlive_1000/analysis/beta_summary.csv"
)[, 1:6]

# R2BayesX
bx_beta <- bx$fixed.effects[, 1:5, drop = FALSE]

rownames(bx_beta)[rownames(bx_beta) == "(Intercept)"] <- "Intercept"

# INLA
inla_beta <- fit_inla$summary.fixed[, c(
  "mean", "sd", "0.025quant", "0.5quant", "0.975quant"
)]

# Standardize column names
colnames(bx_beta) <- colnames(inla_beta) <- names(ns_beta)[2:6]

# Combine posterior summaries
comparison_beta <- rbind(
  data.frame(method = "NS", ns_beta),
  data.frame(method = "R2BayesX",
             parameter = rownames(bx_beta), bx_beta),
  data.frame(method = "INLA",
             parameter = rownames(inla_beta), inla_beta)
)

# Group by parameter
comparison_beta <- comparison_beta[
  order(match(comparison_beta$parameter, ns_beta$parameter)),
]

rownames(comparison_beta) <- NULL

print(comparison_beta, digits = 3)

# Note: BayesX incorporates mbmi and agechild within its smooth terms.
# The NS intercept is total-centered and may require centering alignment
# before comparison with the other intercepts.


###Compare by performance
# Load NS results
# ns_dir <- paste0(
#   "G:/Master Thesis GitHub/Results/Zambia",
#   "/loguniform_prior_static_nlive_1000/analysis"
# )
ns_dir <- paste0(
  "G:/Master Thesis GitHub/Results/Zambia",
  "/inverse_gamma_prior_static_nlive_1000/analysis"
)

ns_evidence <- read.csv(
  file.path(ns_dir, "evidence.csv")
)

ns_metrics <- read.csv(
  file.path(ns_dir, "fit_metrics.csv")
)

# Inspect INLA marginal likelihood
print(fit_inla$mlik)

# Compare log marginal likelihoods
comparison_evidence <- data.frame(
  method = c("NS", "INLA (Integration)", "INLA (Gaussian)"),
  
  log_evidence = c(
    ns_evidence$logz,
    fit_inla$mlik[grep("integration", rownames(fit_inla$mlik),
                       ignore.case = TRUE), 1],
    fit_inla$mlik[grep("gaussian", rownames(fit_inla$mlik),
                       ignore.case = TRUE), 1]
  ),
  
  log_evidence_error = c(
    ns_evidence$logzerr,
    NA,
    NA
  )
)

# Difference relative to NS
comparison_evidence$delta_logZ <-
  comparison_evidence$log_evidence - ns_evidence$logz

# comparison_evidence$abs_delta_logZ <-
#   abs(comparison_evidence$delta_logZ)

# # Difference measured in NS standard errors
# comparison_evidence$delta_NS_SE <-
#   comparison_evidence$abs_delta_logZ / ns_evidence$logzerr

comparison_evidence <- print(comparison_evidence, digits = 3)

#####MSE
# Extract BayesX fitted values
eta_bayesx <- as.numeric(fitted(fit_mcmc))

# INLA fitted values
eta_inla <- observations_inla$eta_mean

# Observed response
y <- dat$stunting

# Verify dimensions and missing values
stopifnot(
  length(eta_bayesx) == length(y),
  length(eta_inla) == length(y),
  all(is.finite(eta_bayesx)),
  all(is.finite(eta_inla))
)

# Inspect fitted values
head(data.frame(
  observed = y,
  R2BayesX = eta_bayesx,
  INLA = eta_inla
))

# Calculate performance metrics
fit_metrics <- function(y, eta) {
  data.frame(
    RMSE = sqrt(mean((eta - y)^2)),
    MAE = mean(abs(eta - y)),
    bias = mean(eta - y)
  )
}

# Combine results
comparison_performance <- rbind(
  data.frame(
    method = "NS",
    ns_metrics[, c("RMSE", "MAE", "bias")]
  ),
  data.frame(
    method = "R2BayesX",
    fit_metrics(y, eta_bayesx)
  ),
  data.frame(
    method = "INLA",
    fit_metrics(y, eta_inla)
  )
)

rownames(comparison_performance) <- NULL

comparison_performance <- print(comparison_performance, digits = 3)


#######Combine Performance and logZ
comparison_performance$log_evidence <- c(
  ns_evidence$logz,
  NA,
  comparison_evidence$log_evidence[2]
)

comparison_performance$log_evidence_error <- c(
  ns_evidence$logzerr,
  NA,
  NA
)

comparison_performance$runtime_seconds <- c(
  NA,
  unname(time_mcmc["elapsed"]),
  unname(time_inla["elapsed"])
)

comparison_performance$ESS <- c(
  ns_evidence$posterior_ess,
  NA,
  NA
)

comparison_performance$ncall <- c(
  ns_evidence$ncall,
  NA,
  NA
)

comparison_performance <- print(comparison_performance, digits = 3)

# Load NS timing information
ns_timing <- read.csv(
  file.path(ns_dir, "timing.csv")
)

# Verify consistency with evidence.csv
stopifnot(
  ns_timing$dynesty_ncall_sum == ns_evidence$ncall
)

# Update runtime
comparison_performance$runtime_seconds[
  comparison_performance$method == "NS"
] <- ns_timing$wall_seconds

# Use actual likelihood evaluations
comparison_performance$ncall[
  comparison_performance$method == "NS"
] <- ns_timing$like_calls

comparison_performance <- print(comparison_performance, digits = 3)

##########Plotting
library(ggplot2)
library(dplyr)

plot_posterior_box <- function(df, title, labels = NULL) {
  
  df <- df |>
    mutate(
      method = factor(
        method,
        levels = c("NS", "R2BayesX", "INLA")
      ),
      parameter = factor(
        parameter,
        levels = unique(parameter)
      ),
      q_lower = pmax(mean - sd, lower),
      q_upper = pmin(mean + sd, upper)
    )
  
  ggplot(df, aes(x = method, fill = method)) +
    
    geom_boxplot(
      aes(
        ymin = lower,
        lower = q_lower,
        middle = median,
        upper = q_upper,
        ymax = upper
      ),
      stat = "identity",
      width = 0.55,
      linewidth = 0.65,
      alpha = 0.75
    ) +
    
    geom_point(
      aes(y = mean),
      shape = 23,
      size = 2.8,
      fill = "white",
      colour = "black"
    ) +
    
    facet_wrap(
      ~ parameter,
      scales = "free_y",
      ncol = 3,
      labeller = if (is.null(labels)) {
        label_value
      } else {
        as_labeller(labels, default = label_parsed)
      }
    ) +
    
    scale_fill_manual(
      values = c(
        "NS" = "#0072B2",
        "R2BayesX" = "#D55E00",
        "INLA" = "#009E73"
      )
    ) +
    
    labs(
      title = title,
      subtitle = "Posterior estimates across inference methods",
      x = NULL,
      y = "Posterior estimate",
      caption = paste(
        "Box: mean ± SD (clipped to 95% CrI).",
        "Line: median. Diamond: mean. Whiskers: 95% CrI."
      )
    ) +
    
    theme_bw(base_size = 14) +
    
    theme(
      legend.position = "none",
      plot.title = element_text(
        size = 18, face = "bold"
      ),
      plot.subtitle = element_text(size = 14),
      strip.text = element_text(
        size = 14, face = "bold"
      ),
      strip.background = element_rect(
        fill = "#F0F0F0"
      ),
      axis.text = element_text(
        size = 12, colour = "black"
      ),
      axis.title = element_text(size = 15),
      panel.grid.minor = element_blank(),
      panel.grid.major.x = element_blank(),
      panel.spacing = unit(1.2, "lines"),
      plot.caption = element_text(size = 11)
    )
}

beta_labels <- c(
  "Intercept" = "beta[0]",
  "memploymentno" = "beta[Employment]",
  "meducationno" = "beta[Education~(No)]",
  "meducationprimary" = "beta[Education~(Primary)]",
  "urbanno" = "beta[Urban]",
  "genderfemale" = "beta[Gender]",
  "mbmi" = "beta[mbmi]",
  "agechild" = "beta[agechild]"
)

p_beta <- plot_posterior_box(
  comparison_beta,
  title = "Posterior comparison of fixed effects",
  labels = beta_labels
)

p_beta


hyper_labels <- c(
  "sigma2" = "sigma^2",
  "tau2_mbmi" = "tau[mbmi]^2",
  "tau2_agechild" = "tau[agechild]^2",
  "tau_gamma2" = "tau[gamma]^2"
)

p_hyper <- plot_posterior_box(
  comparison_hyper,
  title = "Posterior comparison of variance scale hyperparameters",
  labels = hyper_labels
) +
  facet_wrap(
    ~ parameter,
    scales = "free_y",
    ncol = 2,
    labeller = as_labeller(
      hyper_labels,
      default = label_parsed
    )
  )

p_hyper

p_beta_categorical <- plot_posterior_box(
  comparison_beta |>
    filter(!parameter %in% c(
      "Intercept", "mbmi", "agechild"
    )),
  title = "Posterior comparison of categorical effects",
  labels = beta_labels
)

p_beta_categorical


p_beta
p_hyper

comparison_evidence
comparison_performance


library(knitr)

latex_dir <- "G:/Master Thesis GitHub/Results/Zambia/Compare"

dir.create(
  latex_dir,
  recursive = TRUE,
  showWarnings = FALSE
)

p_beta <- p_beta +
  labs(title = NULL, subtitle = NULL, caption = NULL)

p_hyper <- p_hyper +
  labs(title = NULL, subtitle = NULL, caption = NULL)

# Fixed effects
ggsave(
  filename = file.path(latex_dir, "Zambia_beta.pdf"),
  plot = p_beta,
  device = cairo_pdf,
  width = 12,
  height = 10,
  units = "in",
  bg = "white"
)

# Variance hyperparameters
ggsave(
  filename = file.path(latex_dir, "Zambia_hyper.pdf"),
  plot = p_hyper,
  device = cairo_pdf,
  width = 10,
  height = 8,
  units = "in",
  bg = "white"
)

evidence_tex <- comparison_evidence

# Clean column names
colnames(evidence_tex) <- c(
  "Method",
  "$\\log Z$",
  "$\\mathrm{SE}(\\log Z)$",
  "$\\Delta\\log Z$"
)

# Display missing values as dashes
options(knitr.kable.NA = "--")

tab_evidence <- kable(
  evidence_tex,
  format = "latex",
  booktabs = TRUE,
  escape = FALSE,
  row.names = FALSE,
  digits = c(0, 2, 2, 2),
  align = c("l", "r", "r", "r"),
  format.args = list(
    scientific = FALSE,
    big.mark = ""
  )
)

tex_evidence <- c(
  "\\begin{table}[htbp]",
  "\\centering",
  "\\small",
  "\\caption{Comparison of log marginal likelihood estimates for the Zambia nutrition data.}",
  "\\label{tab:zambia_evidence}",
  "\\resizebox{\\linewidth}{!}{%",
  as.character(tab_evidence),
  "}",
  "\\begin{minipage}{\\linewidth}",
  "\\vspace{2mm}",
  "\\footnotesize",
  "\\textit{Note.} Differences are calculated relative to nested sampling (NS). The final column expresses the absolute difference in units of the estimated NS standard error. Dashes indicate unavailable estimates.",
  "\\end{minipage}",
  "\\end{table}"
)

writeLines(
  tex_evidence,
  file.path(latex_dir, "Zambia_evidence.tex")
)
######Performance table
performance_tex <- comparison_performance

colnames(performance_tex) <- c(
  "Method",
  "RMSE",
  "MAE",
  "Bias",
  "$\\log Z$",
  "$\\mathrm{SE}(\\log Z)$",
  "Time (s)",
  "ESS",
  "$N_{\\mathrm{eval}}$"
)

tab_performance <- kable(
  performance_tex,
  format = "latex",
  booktabs = TRUE,
  escape = FALSE,
  row.names = FALSE,
  digits = c(0, 5, 5, 6, 4, 4, 2, 0, 0),
  align = c("l", rep("r", 8)),
  format.args = list(
    scientific = FALSE,
    big.mark = ""
  )
)

tex_performance <- c(
  "\\begin{table}[htbp]",
  "\\centering",
  "\\small",
  "\\caption{Predictive and computational performance of the three inference methods for the Zambia nutrition data.}",
  "\\label{tab:zambia_performance}",
  "\\resizebox{\\linewidth}{!}{%",
  as.character(tab_performance),
  "}",
  "\\begin{minipage}{\\linewidth}",
  "\\vspace{2mm}",
  "\\footnotesize",
  "\\textit{Note.} RMSE, MAE and bias are calculated using in-sample fitted values. ESS denotes the effective sample size, and $N_{\\mathrm{eval}}$ denotes the number of likelihood evaluations. INLA reports the integration-based log marginal likelihood estimate. Dashes indicate unavailable quantities.",
  "\\end{minipage}",
  "\\end{table}"
)

writeLines(
  tex_performance,
  file.path(latex_dir, "Zambia_performance.tex")
)