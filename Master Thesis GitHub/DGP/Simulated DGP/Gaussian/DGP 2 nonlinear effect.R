library(spam)
library(splines)

set.seed(1)

# ============================================================
# 1. Simulation parameters
# ============================================================
# n_row <- 15
# n_col <- 10
n_row <- 25
n_col <- 30
n <- n_row * n_col
n_nonlinear <- 2 # (1 = only nonlinear_x2, 2 = nonlinear_x2 + nonlinear_x3, ...)

beta0 <- 2.5
beta1 <- 3.7
beta2 <- 0.5
beta3 <- 1.5

sigma2 <- 1
tau2   <- 3
tau_f2 <- 3          

aniso         <- 1.6
eps           <- 1e-10
n_knots       <- 25
spline_degree <- 3

# ============================================================
# 2. Anisotropic spatial effect
# ============================================================

Q <- precmat.IGMRFreglat(
  n = n_row,
  m = n_col,
  order = 1,
  anisotropy = aniso
)

Qeps <- (Q + diag.spam(eps, n)) / tau2

gamma <- drop(rmvnorm.prec(1, Q = Qeps))
gamma <- gamma - mean(gamma)

# ============================================================
# 3. Covariates and linear effect
# ============================================================
x1 <- rnorm(n, mean = 0, sd = 1.5)
x2 <- runif(n, min = -1, max = 1)
x3 <- runif(n, min = -1, max = 1)

linear_effect <- beta1 * x1

# ============================================================
# 4. First nonlinear effect: B-splines with RW2 prior
# ============================================================
# Equally spaced knots
knots <- seq(min(x2), max(x2), length.out = n_knots)

# Degree-3 B-spline basis with intercept
B <- bs(
  x2,
  knots          = knots[-c(1, length(knots))],  # interior knots only
  degree         = spline_degree,
  intercept      = TRUE,
  Boundary.knots = range(knots)
)

# Number of basis functions (25 when degree = 1; 27 when degree = 3)
n_basis <- ncol(B)
stopifnot(n_basis == n_knots + spline_degree - 1)

# Sparse RW2 precision matrix via spam::precmat.RW2()
K <- precmat.RW2(n_basis)


# Regularize and sample using rmvnorm.prec() (same pattern as gamma)
Keps <- (K + diag.spam(eps, n_basis)) / tau_f2
b    <- drop(rmvnorm.prec(1, Q = Keps))

# Remove constant and linear null-space components from b
b <- unname(residuals(lm(b ~ seq_len(n_basis))))

# Center the evaluated nonlinear component so it does not shift beta0
f2_raw       <- as.vector(B %*% b)
nonlinear_x2 <- beta2 * x2 + (f2_raw - mean(f2_raw))

# ============================================================
# 5. Second nonlinear effect: deterministic function
# ============================================================

nonlinear_x3 <- sin(pi * x3) + beta3 * x3

# ============================================================
# 6. Generate Gaussian response
# ============================================================

signal <- beta0 +
  linear_effect +
  nonlinear_x2 +
  nonlinear_x3 +
  gamma

noise <- rnorm(n, mean = 0, sd = sqrt(sigma2))

Y <- signal + noise

# ============================================================
# 7. Construct dataset (R column-major ordering)
# ============================================================

coords <- expand.grid(
  row = seq_len(n_row),
  col = seq_len(n_col)
)

data_gaussian <- data.frame(
  ID           = seq_len(n),
  row          = coords$row,
  col          = coords$col,
  Y            = Y,
  x1           = x1,
  x2           = x2,
  x3           = x3,
  intercept    = beta0,
  linear       = linear_effect,
  nonlinear_x2 = nonlinear_x2,
  nonlinear_x3 = nonlinear_x3,
  spatial      = gamma,
  noise        = noise,
  signal       = signal
)

# ============================================================
# 8. Save dataset and true parameters
# ============================================================
folder <- "G:/Master Thesis GitHub/DGP/Simulated DGP/Gaussian"

dir.create(folder, recursive = TRUE, showWarnings = FALSE)

# ---- configuration-dependent file names ----

file_data   <- sprintf("Geoadditive_Gaussian_%dx%d_%dnonlinear.csv",
                       n_row, n_col, n_nonlinear)

file_params <- sprintf("True_Parameters_%dx%d_%dnonlinear.csv",
                       n_row, n_col, n_nonlinear)

# ---- true parameters (you can also store n_nonlinear if useful) ----
true_parameters <- data.frame(
  beta0      = beta0,
  beta1      = beta1,
  sigma2     = sigma2,
  tau2       = tau2,
  tau_f2     = tau_f2,
  anisotropy = aniso,
  epsilon    = eps,
  n_row      = n_row,
  n_col      = n_col,
  n_knots    = n_knots,
  n_nonlinear = n_nonlinear          # optional but recommended
)

# ---- write files ----
write.csv(
  data_gaussian,
  file.path(folder, file_data),
  row.names = FALSE
)

write.csv(
  true_parameters,
  file.path(folder, file_params),
  row.names = FALSE
)

par(
  mfrow = c(4, 1),
  mar = c(2, 3, 1.5, 1),
  oma = rep(0, 4),
  mgp = c(1.2, 0.4, 0),
  tcl = -0.2
)

# Spatial effect
image.plot(
  matrix(gamma, nrow = n_row, ncol = n_col),
  main = "Spatial effect"
)

# First nonlinear effect
idx2 <- order(x2)

plot(
  x2[idx2], nonlinear_x2[idx2],
  type = "l", lwd = 2, col = "blue",
  xlab = expression(x[2]),
  ylab = expression(f[1](x[2])),
  main = "RW2 nonlinear effect"
)

# Second nonlinear effect
idx3 <- order(x3)

plot(
  x3[idx3], nonlinear_x3[idx3],
  type = "l", lwd = 2, col = "blue",
  xlab = expression(x[3]),
  ylab = expression(f[2](x[3])),
  main = "Deterministic nonlinear effect"
)

# True underlying signal
image.plot(
  matrix(signal, nrow = n_row, ncol = n_col),
  main = "True geoadditive predictor"
)

par(mfrow = c(1, 1))

head(data_gaussian)
