library(R2BayesX)

data("ZambiaBnd", package = "R2BayesX")
data("ZambiaNutrition", package = "R2BayesX")

# Output directory
out_dir <- "G:/Master Thesis GitHub/Areal Data/Zambia"

dir.create(
  out_dir,
  recursive = TRUE,
  showWarnings = FALSE
)

# Convert the boundary information into a graph
ZambiaGra <- bnd2gra(
  ZambiaBnd,
  npoints = 2
)

W <- as.matrix(ZambiaGra)

# District IDs in adjacency matrix order
ids <- rownames(W)

dim(W)
table(rowSums(W))

# Export the adjacency matrix
write.csv(
  W,
  file.path(out_dir, "adjacency.csv"),
  row.names = TRUE
)

dat <- ZambiaNutrition

dat$district <- as.character(dat$district)

# Verify district IDs
stopifnot(all(dat$district %in% ids))

# Construct dummy variables
X <- model.matrix(
  ~ memployment + meducation + urban + gender,
  data = dat
)

# Python automatically includes an intercept
X <- X[, colnames(X) != "(Intercept)", drop = FALSE]

colnames(X) <- make.names(
  colnames(X),
  unique = TRUE
)

# Prepare data for Python
df <- data.frame(
  stunting = dat$stunting,
  district = dat$district,
  mbmi = dat$mbmi,
  agechild = dat$agechild,
  X
)

write.csv(
  df,
  file.path(out_dir, "ZambiaNutrition.csv"),
  row.names = FALSE
)

colnames(df)
dim(df)
