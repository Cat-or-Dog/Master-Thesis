library(INLA)
library(Matrix)

# PC prior for the precision of the Besag field
# P(σ > 1) = 0.01   (you can change the values if you want stronger/weaker shrinkage)
pc.prec <- list(prec = list(prior = "pc.prec", param = c(1, 0.1)))

# Formula: intercept + covariate + scaled Besag (CAR)
formula <- Counts ~ 1 + I(X/10) +
  f(Region,
    model       = "besag",
    graph       = g,
    scale.model = TRUE,          # very important when using PC priors
    hyper       = pc.prec)

# Fit the model
time_inla <- system.time({
  
  mod.car <- inla(formula,
                  family  = "poisson",
                  data    = Scotland,
                  E       = E,
                  control.predictor = list(compute = TRUE),
                  control.compute   = list(dic = TRUE, cpo = TRUE, waic = TRUE))
})
# Results
summary(mod.car)

#########NS INLA
library(Matrix)
library(jsonlite)

source(
  "G:/Master Thesis Presentation/2nd Stage NS-INLA/Scotland/scotland_icar_scaled/fit_ns_inla.R"
)

# dir_path <- paste0(
#   "G:/Master_Thesis_Python/Final/",
#   "geoadditive_ns_python/results_corrected"
# )

dir_path <- paste0(
  "G:/Master Thesis Presentation/Results/Scotland/",
  "scotland_icar_scaled/inla"
)

fit <- fit_ns_inla(
  dir_path,
  max_points = NULL,
  prepare_only = FALSE,
  strategy = "simplified.laplace",
  verbose = TRUE,
  num.threads = "1:1"
)

# Arguments	in fit_ns_inla
# max_points:	Maximum number of integration configurations after posterior resampling
# prepare_only:	Prepare and inspect the model without fitting
# strategy:	Conditional latent marginal approximation
# verbose:	Display INLA computational details
# num.threads:	INLA thread 

#####Extract fitted results
fit$summary.fixed

source(
  "G:/Master Thesis Presentation/Results/Scotland/scotland_icar_scaled/compare_scotland.R"
)

comparison <- compare_scotland(
  fit = fit,
  mod.car = mod.car,
  Scotland = Scotland,
  dir_path = dir_path,
  time_inla = time_inla
)
comparison
comparison$beta
comparison$theta
comparison$evidence
library(knitr)

out_dir <- "G:/Master Thesis Presentation/Results/Scotland/scotland_icar_scaled/tables"
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

save_tex_table <- function(df, file, digits = 4, escape = TRUE) {
  df <- as.data.frame(df)
  # Preserve meaningful row names (e.g. parameter names) as the first column
  has_rn <- !is.null(rownames(df)) &&
    !identical(rownames(df), as.character(seq_len(nrow(df))))
  if (has_rn) {
    df <- cbind(Parameter = rownames(df), df)
    rownames(df) <- NULL
  }
  tex <- knitr::kable(
    df,
    format   = "latex",
    booktabs = TRUE,
    digits   = digits,
    linesep  = "",
    escape   = escape
  )
  writeLines(as.character(tex), file.path(out_dir, file))
}

save_tex_table(comparison$beta,     "beta.tex",     digits = 3)
save_tex_table(comparison$theta,    "theta.tex",    digits = 3)
save_tex_table(comparison$evidence, "evidence.tex", digits = 3)
