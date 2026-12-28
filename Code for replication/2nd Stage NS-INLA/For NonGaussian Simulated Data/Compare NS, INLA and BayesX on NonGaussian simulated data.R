#########################################
library(INLA)
library(Matrix)
library(jsonlite)

source(
  "./Master Thesis to Upload/2nd Stage NS-INLA/fit_ns_inla.R"
)


dir_path <- paste0(
  "./Master Thesis to Upload/Try/Results/",
  "NonGaussian"
)


fit <- fit_ns_inla(
  dir_path,
  max_points = 300,
  prepare_only = FALSE,
  strategy = "simplified.laplace",
  verbose = TRUE,
  num.threads = "1:1"
)
# For a complicated model with many terms, it's suggested to not use all sampled points, instead only part of.
# fit <- fit_ns_inla(
#   dir_path,
#   max_points = 2000,
#   prepare_only = FALSE,
#   strategy = "simplified.laplace",
#   verbose = TRUE,
#   num.threads = "1:1"
# )
# For a complicated model with many terms, it's suggested to not use all sampled points, instead only part of.
# fit <- fit_ns_inla(
#   dir_path,
#   max_points = NULL,
#   prepare_only = FALSE,
#   strategy = "simplified.laplace",
#   verbose = TRUE,
#   num.threads = "1:1"
# )

# Arguments	in fit_ns_inla
# max_points:	Maximum number of integration configurations after posterior resampling
# prepare_only:	Prepare and inspect the model without fitting
# strategy:	Conditional latent marginal approximation
# verbose:	Display INLA computational details
# num.threads:	INLA thread 

#####Extract fitted results
fit$summary.fixed
fit$summary.random$smooth_1
fit$summary.random$smooth_2
gamma_post <- fit$summary.random$area_id

head(gamma_post)

############################INLA and R2BayesX
source(
  "./Master Thesis to Upload/2nd Stage NS-INLA/INLA R2BayesX/geo_complete.R"
)

geo <- read_geo(dir_path)

head(geo$df)

geo$meta$fixed_effects
geo$meta$prior_variances
geo$meta$spatial


time_inla <- system.time({
  
  fit_inla <- fit_geo_inla(
    geo,
    isotropic = FALSE,
    verbose = TRUE
  )
  
})

print(time_inla)

summary(fit_inla)

# Linear effects
fit_inla$summary.fixed

# Hyperparameters
fit_inla$summary.hyperpar

# Spline coefficients
fit_inla$summary.random$smooth_id

# Spatial effects
fit_inla$summary.random$area_id

# Fitted values
fit_inla$summary.fitted.values

# Marginal likelihood
fit_inla$mlik

# Recover nonlinear effects
m <- nrow(geo$K)

B <- geo$F[, 3 + seq_len(m), drop = FALSE]

alpha_inla <- fit_inla$summary.random$smooth_id$mean

f2_inla <- as.numeric(geo$C$W %*% alpha_inla)
dim(B)
length(alpha_inla)

# The total covariate effect is
beta2_inla <- fit_inla$summary.fixed["x2", "mean"]

total_x2_inla <- beta2_inla * geo$df$x2 + f2_inla

saveRDS(
  fit_inla,
  file.path(dir_path, "fit_inla.rds")
)
###BayesX
library(R2BayesX)

rookMap <- geo$graph

time_bayesx <- system.time({
  
  fit_bayesx <- bayesx(
    y ~ x1 +
      sx(
        x2,
        bs = "ps",
        degree = 3,
        order = 2,
        knots = 25
      ) +
      sx(
        area,
        bs = "mrf",
        map = rookMap
      ),
    
    data = geo$df,
    offset = logexp,
    
    family = "poisson",
    method = "MCMC",
    
    iterations = 52000,
    burnin = 12000,
    step = 10,
    seed = 2026
  )
  
})

print(time_bayesx)

summary(fit_bayesx)

coef(fit_bayesx)


##########Fit iso INLA
time_inla_iso <- system.time({
  
  fit_inla_iso <- fit_geo_inla(
    geo,
    isotropic = TRUE,
    verbose = TRUE
  )
  
})

summary(fit_inla_iso)

#################Compare the results across NS-INLA, INLA and R2BaayesX
source("./Master Thesis to Upload/2nd Stage NS-INLA/INLA R2BayesX/geo_complete.R")

geo <- read_geo(dir_path)

# Load simulated dataset containing the true effects.

data_name <- "Geoadditive_Poisson_25x30_1nonlinear_offset"
base_dir      <- "./Geoadditive NonGaussian"

simulated_truth <- read.csv(
  file.path(base_dir, paste0(data_name, ".csv"))
)


time_inla <- system.time({
  
  fit_inla <- fit_geo_inla(
    geo,
    isotropic = FALSE,
    verbose = TRUE
  )
  
})

time_inla_iso <- system.time({
  
  fit_inla_iso <- fit_geo_inla(
    geo,
    isotropic = TRUE,
    verbose = TRUE
  )
  
})


comparison <- assess_geo(
  dir_path,
  fit,
  fit_inla,
  fit_bayesx,
  truth = simulated_truth,
  out = file.path(dir_path, "Poisson_25x30_Comparison")
)

comparison$rmse
comparison$hyper
comparison$evidence

# Open the nonlinear effect plots.
export_geo_plots(
  comparison$out,
  format = "png",
  dpi = 300
)

# nonlinear_x2 <- beta2 * x2 + (f2_raw - mean(f2_raw))

x <- simulated_truth$x2
idx <- order(x)

matplot(
  x[idx],
  curves[idx, , drop = FALSE],
  type = "l",
  lwd = 2,
  lty = seq_len(ncol(curves)),
  col = c("red", "blue", "orange", "darkgreen", "black"),
  xlab = expression(x[2]),
  ylab = expression(g[2](x[2])),
  main = "Posterior covariate effect comparison"
)

legend(
  "topright",
  legend = colnames(curves),
  col = c("red", "blue", "orange", "darkgreen", "black")[
    seq_len(ncol(curves))
  ],
  lty = seq_len(ncol(curves)),
  lwd = 2,
  bty = "n"
)


comparison$rmse

comparison$hyper

subset(
  comparison$hyper,
  parameter == "tau2_x2"
)


subset(
  comparison$hyper,
  parameter == "a"
)

comparison$evidence

tab <- comparison$evidence[, 1:3]

library(dplyr)
library(kableExtra)
# --- settings (at the beginning) ---
comparison_name <- "Poisson_25x30_Comparison"
results_dir     <- file.path(
  "./Results/NonGaussian",
  comparison_name
)

# create the folder if it does not exist yet
dir.create(results_dir, recursive = TRUE, showWarnings = FALSE)

# --- later ---
kable(tab, 
      format = "latex", 
      booktabs = TRUE,
      caption = "Log-evidence comparison",
      label = "tab:evidence") %>%
  kable_styling(latex_options = c("hold_position", "scale_down")) %>%
  cat(file = file.path(results_dir, "evidence_table.tex"))


fit_inla$mlik
fit_inla_iso$mlik

# Log marginal likelihood
logZ_ns <- geo$meta$diagnostics$log_evidence

# Estimated standard error
logZ_ns_se <- geo$meta$diagnostics$run_logzerr

print(logZ_ns)
print(logZ_ns_se)

#To inspect all available diagnostics:
geo$meta$diagnostics


logZ_inla_int <- as.numeric(
  fit_inla$mlik[1, 1]
)

logZ_inla_gaussian <- as.numeric(
  fit_inla$mlik[2, 1]
)

evidence_table <- data.frame(
  Method = c(
    "Nested sampling",
    "INLA integration",
    "INLA Gaussian approximation"
  ),
  
  Log_evidence = c(
    logZ_ns,
    logZ_inla_int,
    logZ_inla_gaussian
  )
)

evidence_table$Difference_from_NS <-
  evidence_table$Log_evidence - logZ_ns

print(evidence_table)


fit_inla_iso$mlik

#################Boxplot
plot_hyper <- function(hyper,
                       true_values = NULL,
                       file = NULL) {
  
  if (!is.null(file)) {
    png(
      filename = file,
      width = 3600,
      height = 1800,
      res = 300
    )
    
    on.exit(dev.off(), add = TRUE)
  }
  
  colors <- c(
    NS       = "#2878B5",
    INLA     = "#D95319",
    INLA_iso = "#459B76"
  )
  
  model_names <- c(
    NS       = "NS-INLA",
    INLA     = "INLA",
    INLA_iso = "INLA (iso)"
  )
  
  parameter_labels <- list(
    tau2_x2    = expression(tau[f[2]]^2),
    tau_gamma2 = expression(tau[gamma]^2),
    a          = expression(a)
  )
  
  parameters <- c("tau2_x2", "tau_gamma2", "a")
  
  old_par <- par(no.readonly = TRUE)
  
  par(
    mfrow = c(1, 3),
    mar = c(5, 5, 4, 1.5),
    oma = c(4, 0, 0, 0),
    las = 1,
    bty = "l",
    cex = 1
  )
  
  for (param in parameters) {
    
    dat <- hyper[
      hyper$parameter == param,
      ,
      drop = FALSE
    ]
    
    x <- seq_len(nrow(dat))
    cols <- colors[dat$model]
    
    truth <- if (!is.null(true_values) &&
                 param %in% names(true_values)) {
      true_values[[param]]
    } else {
      NA_real_
    }
    
    yr <- range(
      dat$lower,
      dat$upper,
      truth,
      na.rm = TRUE
    )
    
    padding <- 0.12 * diff(yr)
    
    ylim <- yr + c(-padding, padding)
    
    if (param %in% c("tau2_x2", "tau_gamma2")) {
      ylim[1] <- max(0, ylim[1])
    }
    
    plot(
      x,
      dat$mean,
      type = "n",
      xlim = c(0.5, length(x) + 0.5),
      ylim = ylim,
      xaxt = "n",
      xlab = "",
      ylab = "",
      main = parameter_labels[[param]],
      cex.main = 2.2,
      cex.axis = 1.45,
      font.main = 2
    )
    
    axis(
      side = 1,
      at = x,
      labels = model_names[dat$model],
      tick = FALSE,
      line = 0.5,
      cex.axis = 1.3,
      font = 2
    )
    
    # Horizontal grid
    abline(
      h = axTicks(2),
      col = "grey90",
      lty = 1
    )
    
    # True simulated value
    if (is.finite(truth)) {
      abline(
        h = truth,
        col = "grey30",
        lty = 2,
        lwd = 2
      )
    }
    
    # 95% credible intervals
    arrows(
      x0 = x,
      y0 = dat$lower,
      x1 = x,
      y1 = dat$upper,
      angle = 90,
      code = 3,
      length = 0.09,
      col = cols,
      lwd = 3
    )
    
    # Posterior median
    segments(
      x0 = x - 0.14,
      y0 = dat$median,
      x1 = x + 0.14,
      y1 = dat$median,
      col = cols,
      lwd = 4
    )
    
    # Posterior mean
    points(
      x,
      dat$mean,
      pch = 21,
      bg = cols,
      col = "white",
      lwd = 1.5,
      cex = 2.2
    )
  }
  
  # Common legend
  par(
    fig = c(0, 1, 0, 1),
    oma = c(0, 0, 0, 0),
    mar = c(0, 0, 0, 0),
    new = TRUE
  )
  
  plot.new()
  
  legend(
    "bottom",
    legend = c(
      "Posterior mean",
      "Posterior median",
      "95% credible interval",
      "True value"
    ),
    pch = c(16, 95, NA, NA),
    lty = c(NA, NA, 1, 2),
    lwd = c(NA, NA, 3, 2),
    col = "grey25",
    horiz = TRUE,
    bty = "n",
    cex = 1.35,
    x.intersp = 0.8
  )
  
  par(old_par)
  
  invisible(NULL)
}


true_values <- c(
  tau2_x2 = 0.5,
  tau_gamma2 = 0.4,
  a = 1.6
)

plot_hyper(
  comparison$hyper,
  true_values = true_values
)
