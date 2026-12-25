library(splines)
library(fields)

set.seed(1)

# ============================================================
# 1. Simulation parameters
# ============================================================
family     <- "poisson"   # Choose "poisson" or "binomial"
use_offset <- TRUE        # TRUE to include known spatial exposure E_i (Poisson only)
E_min      <- 1.0         # Lower bound for simulated exposure E_i (when use_offset = TRUE)
E_max      <- 10.0        # Upper bound for simulated exposure E_i (when use_offset = TRUE)
binom_size <- 1L          # Number of trials m_i (only used for "binomial"; 1L = Bernoulli)

n_row <- 25
n_col <- 30
n     <- n_row * n_col

n_nonlinear <- 1

# Calibrated parameters for log / logit link scale
# With Poisson + offset, beta0 = 0 centers the baseline relative risk exp(eta) around 1
beta0 <- if (family == "poisson" && !use_offset) 1.0 else 0.0
beta1 <- 0.35
beta2 <- 0.30

tau2   <- 0.5             # Spatial IGMRF variance
tau_f2 <- 0.4             # RW2 spline variance (geometric mean marginal SD = sqrt(tau_f2) ≈ 0.63)

aniso         <- 1.6
eps           <- 1e-10
n_knots       <- 25
spline_degree <- 3
scale_rw2     <- TRUE

# ============================================================
# 2. Anisotropic spatial effect
# ============================================================
Q <- precmat.IGMRFreglat(
  n          = n_row,
  m          = n_col,
  order      = 1,
  anisotropy = aniso
)

Qeps  <- (Q + diag.spam(eps, n)) / tau2
gamma <- drop(rmvnorm.prec(1, Q = Qeps))
gamma <- gamma - mean(gamma)

# ============================================================
# 3. Covariates and linear effect
# ============================================================
x1 <- rnorm(n, mean = 0, sd = 1.5)
x2 <- runif(n, min = -1, max = 1)

linear_effect <- beta1 * x1

# ============================================================
# 4. First nonlinear effect: B-splines with RW2 prior
# ============================================================
knots <- seq(min(x2), max(x2), length.out = n_knots)

B <- bs(
  x2,
  knots          = knots[-c(1, length(knots))],  # interior knots only
  degree         = spline_degree,
  intercept      = TRUE,
  Boundary.knots = range(knots)
)

n_basis <- ncol(B)
stopifnot(n_basis == n_knots + spline_degree - 1)

# Sparse RW2 precision matrix via spam::precmat.RW2()
K <- precmat.RW2(n_basis)

# Sørbye & Rue (2014) scaling: normalize geometric mean marginal variance to 1
if (scale_rw2) {
  eig_K          <- eigen(as.matrix(K), symmetric = TRUE)
  pos_K          <- which(eig_K$values > 1e-10)
  U_K            <- eig_K$vectors[, pos_K, drop = FALSE]
  marg_var_K     <- as.numeric((U_K^2) %*% (1 / eig_K$values[pos_K]))
  scale_factor_K <- exp(mean(log(marg_var_K)))
  K              <- K * scale_factor_K
}

# Regularize and sample using rmvnorm.prec()
Keps <- (K + diag.spam(eps, n_basis)) / tau_f2
b    <- drop(rmvnorm.prec(1, Q = Keps))

# Remove constant and linear null-space components from b
b <- unname(residuals(lm(b ~ seq_len(n_basis))))

# Center the evaluated nonlinear component so it does not shift beta0
f2_raw       <- as.vector(B %*% b)
nonlinear_x2 <- beta2 * x2 + (f2_raw - mean(f2_raw))

# ============================================================
# 5. Exposure / offset and non-Gaussian response
# ============================================================
has_offset <- (family == "poisson") && isTRUE(use_offset)

if (has_offset) {
  E      <- runif(n, min = E_min, max = E_max)
  offset <- log(E)
} else {
  E      <- rep(1.0, n)
  offset <- rep(0.0, n)
}

# Structured additive predictor eta_i (does NOT include offset)
signal <- beta0 +
  linear_effect +
  nonlinear_x2 +
  gamma

if (family == "poisson") {
  mu       <- exp(offset + signal)       # = E * exp(signal)
  Y        <- rpois(n, lambda = mu)
  variance <- mu
} else if (family == "binomial") {
  prob     <- plogis(signal)
  mu       <- binom_size * prob
  Y        <- rbinom(n, size = binom_size, prob = prob)
  variance <- binom_size * prob * (1 - prob)
} else {
  stop("family must be 'poisson' or 'binomial'")
}

noise <- Y - mu

# ============================================================
# 6. Construct dataset (R column-major ordering)
# ============================================================
coords <- expand.grid(
  row = seq_len(n_row),
  col = seq_len(n_col)
)

data_nonGaussian <- data.frame(
  ID           = seq_len(n),
  row          = coords$row,
  col          = coords$col,
  Y            = Y,
  E            = E,
  offset       = offset,
  x1           = x1,
  x2           = x2,
  intercept    = beta0,
  linear       = linear_effect,
  nonlinear_x2 = nonlinear_x2,
  spatial      = gamma,
  noise        = noise,
  signal       = signal,
  mu           = mu,
  variance     = variance
)

# ============================================================
# 7. Save dataset and true parameters
# ============================================================
folder <- "G:/Master Thesis GitHub/DGP/NonGaussian"
dir.create(folder, recursive = TRUE, showWarnings = FALSE)

family_label <- paste0(toupper(substr(family, 1, 1)), substr(family, 2, nchar(family)))
offset_tag   <- if (has_offset) "_offset" else ""

file_data <- sprintf(
  "Geoadditive_%s_%dx%d_%dnonlinear%s.csv",
  family_label, n_row, n_col, n_nonlinear, offset_tag
)

file_params <- sprintf(
  "True_Parameters_%s_%dx%d_%dnonlinear%s.csv",
  family_label, n_row, n_col, n_nonlinear, offset_tag
)

true_parameters_nonGaussian <- data.frame(
  family        = family,
  use_offset    = has_offset,
  E_min         = if (has_offset) E_min else NA_real_,
  E_max         = if (has_offset) E_max else NA_real_,
  binom_size    = if (family == "binomial") binom_size else NA_integer_,
  beta0         = beta0,
  beta1         = beta1,
  beta2         = beta2,
  tau2          = tau2,
  tau_f2        = tau_f2,
  anisotropy    = aniso,
  epsilon       = eps,
  n_row         = n_row,
  n_col         = n_col,
  n_knots       = n_knots,
  spline_degree = spline_degree,
  scale_rw2     = scale_rw2,
  n_nonlinear   = n_nonlinear
)

write.csv(
  data_nonGaussian,
  file.path(folder, file_data),
  row.names = FALSE
)

write.csv(
  true_parameters_nonGaussian,
  file.path(folder, file_params),
  row.names = FALSE
)

# ============================================================
# 8. Diagnostic plots
# ============================================================
par(mfrow = c(2, 2))

image.plot(
  matrix(gamma, nrow = n_row, ncol = n_col),
  main = "Spatial effect"
)

idx2 <- order(x2)
plot(
  x2[idx2], nonlinear_x2[idx2],
  type = "l", lwd = 2, col = "blue",
  xlab = expression(x[2]),
  ylab = expression(f[1](x[2])),
  main = "RW2 nonlinear effect"
)

image.plot(
  matrix(signal, nrow = n_row, ncol = n_col),
  main = expression("Structured predictor (" * eta * ")")
)

image.plot(
  matrix(Y, nrow = n_row, ncol = n_col),
  main = sprintf("Simulated %s response (Y)", family_label)
)

par(mfrow = c(1, 1))

head(data_nonGaussian)
true_parameters_nonGaussian

# ============================================================
# 8. Diagnostic plots
# ============================================================
par(mfrow = c(2, 2))

image.plot(
  matrix(gamma, nrow = n_row, ncol = n_col),
  main = "Spatial effect"
)

idx2 <- order(x2)
plot(
  x2[idx2], nonlinear_x2[idx2],
  type = "l", lwd = 2, col = "blue",
  xlab = expression(x[2]),
  ylab = expression(f[1](x[2])),
  main = "RW2 nonlinear effect"
)

image.plot(
  matrix(signal, nrow = n_row, ncol = n_col),
  main = expression("True linear predictor (" * eta * ")")
)

image.plot(
  matrix(Y, nrow = n_row, ncol = n_col),
  main = sprintf("Simulated %s response (Y)", family_label)
)

par(mfrow = c(1, 1))

head(data_nonGaussian)
true_parameters_nonGaussian