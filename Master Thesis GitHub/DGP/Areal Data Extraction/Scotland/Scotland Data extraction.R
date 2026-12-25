library(INLA)
library(Matrix)

# 1. Load Scotland lip-cancer data (56 districts: Counts, E, X, Region) and graph
data(Scotland)
g <- system.file("demodata/scotland.graph", package = "INLA")

# 2. Build binary adjacency matrix with zero diagonal
W <- inla.graph2matrix(g)
diag(W) <- 0
W <- drop0(W)

# Sanity checks for Spatial.from_adjacency()
stopifnot(
  isSymmetric(W),
  all(diag(W) == 0),
  all(W@x >= 0),
  nrow(W) == nrow(Scotland)
)

# Check isolated districts (3 singletons in scotland.graph)
isolated <- which(Matrix::rowSums(W) == 0)
cat("Isolated district IDs (degree 0):", isolated, "\n")

# 3. Export to disk
out_dir <- "G:/Master Thesis Presentation/Areal Data/Scotland"
dir.create(out_dir, recursive = TRUE, showWarnings = TRUE)


# Add X10 = X / 10 to match INLA's classic `I(X/10)` covariate scaling
Scotland$Region <- as.integer(Scotland$Region)
Scotland$X10 <- Scotland$X / 10

write.csv(Scotland, file.path(out_dir, "scotland_data.csv"), row.names = FALSE)
write.csv(
  data.frame(Region = seq_len(nrow(W))),
  file.path(out_dir, "scotland_ids.csv"),
  row.names = FALSE
)

# Sparse Matrix Market format for Spatial.from_adjacency()
writeMM(W, file.path(out_dir, "scotland_W.mtx"))
