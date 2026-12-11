# =============================================================================
# Runde — multiclass RF on annotations → assess → classify full LAZ
# Server version: large-RAM safe chunked prediction + reused kNN index
#
# Paul et al. 2025 inspired local neighbourhood features; classifier = randomForest
# =============================================================================

# -----------------------------------------------------------------------------
# Install missing packages every run (server sessions do not keep installed pkgs)
# -----------------------------------------------------------------------------
ensure_packages <- function(pkgs, repos = "https://cloud.r-project.org") {
  # Prefer a user library when the site library is not writable (common on servers)
  user_lib <- Sys.getenv("R_LIBS_USER", unset = "")
  if (!nzchar(user_lib)) {
    user_lib <- file.path(Sys.getenv("HOME"), "R", "library")
  }
  dir.create(user_lib, recursive = TRUE, showWarnings = FALSE)
  .libPaths(c(user_lib, .libPaths()))

  missing <- pkgs[!vapply(pkgs, requireNamespace, quietly = TRUE, FUN.VALUE = logical(1))]
  if (length(missing)) {
    message("Installing missing packages: ", paste(missing, collapse = ", "))
    install.packages(missing, lib = user_lib, repos = repos, dependencies = TRUE)
  } else {
    message("All required packages already available.")
  }

  invisible(lapply(pkgs, function(p) {
    suppressPackageStartupMessages(library(p, character.only = TRUE, quietly = TRUE))
  }))
}

ensure_packages(c(
  "lidR",
  "ranger",        # preferred RF — far less RAM than randomForest
  "randomForest",  # fallback + importance plot helper if needed
  "caret",
  "dplyr",
  "ggplot2",
  "tidyr",
  "tibble",
  "nabor",   # preferred: reusable KD-tree
  "RANN"     # fallback kNN if nabor fails to install
))
has_ranger <- requireNamespace("ranger", quietly = TRUE)

# Prefer nabor (reusable index); fall back to RANN if needed
has_nabor <- requireNamespace("nabor", quietly = TRUE)
has_rann  <- requireNamespace("RANN", quietly = TRUE)
if (!has_nabor && !has_rann) {
  stop("Neither nabor nor RANN could be installed/loaded.")
}
if (has_nabor) {
  # Must attach nabor so WKNND reference-class $query method is registered
  suppressPackageStartupMessages(library(nabor))
  message("Using nabor (KD-tree built once, reused across chunks)")
} else {
  message("nabor not available — falling back to RANN (slower, more RAM per chunk)")
  suppressPackageStartupMessages(library(RANN))
}

# -----------------------------------------------------------------------------
# Paths (remote server)
# Override with env vars if your mount point differs:
#   Sys.setenv(MNK_ROOT = "/path/to/CPL_NIVA_SeaBee/LiDAR/MarintNaturKart")
# -----------------------------------------------------------------------------
resolve_mnk_root <- function() {
  env <- Sys.getenv("MNK_ROOT", unset = "")
  candidates <- c(
    env,
    getwd(),  # often already inside .../MarintNaturKart on the server
    file.path(Sys.getenv("HOME"), "CPL_NIVA_SeaBee", "LiDAR", "MarintNaturKart"),
    file.path(getwd(), "CPL_NIVA_SeaBee", "LiDAR", "MarintNaturKart"),
    "CPL_NIVA_SeaBee/LiDAR/MarintNaturKart",
    "/home/notebook/CPL_NIVA_SeaBee/LiDAR/MarintNaturKart",
    "/home/jovyan/CPL_NIVA_SeaBee/LiDAR/MarintNaturKart",
    "/mnt/CPL_NIVA_SeaBee/LiDAR/MarintNaturKart",
    "G:/SeaBee_NIVA/MarintNaturKart"
  )
  candidates <- unique(candidates[nzchar(candidates)])
  for (p in candidates) {
    ann <- file.path(p, "Runde", "Annotation_data")
    if (dir.exists(ann)) return(normalizePath(p, winslash = "/", mustWork = FALSE))
  }
  stop(
    "Could not find MarintNaturKart root containing Runde/Annotation_data.\n",
    "Set Sys.setenv(MNK_ROOT = '...') to the folder that contains Runde/."
  )
}

resolve_runde_laz <- function(mnk_root) {
  # Preferred: LAZ sitting next to Annotation_data on the server
  explicit <- c(
    Sys.getenv("RUNDE_LAZ", unset = ""),
    file.path(mnk_root, "Runde", "20260827_RundeE_H1_EPSG25832_v2.laz"),
    file.path(mnk_root, "20260827_RundeE", "export_H1_EPSG25832_v2", "20260827_RundeE_H1_EPSG25832_v2.laz"),
    file.path(dirname(mnk_root), "MNK LiDAR 2026", "20260827_RundeE", "export_H1_EPSG25832_v2", "20260827_RundeE_H1_EPSG25832_v2.laz"),
    "G:/SeaBee_NIVA/MarintNaturKart/MNK LiDAR 2026/20260827_RundeE/export_H1_EPSG25832_v2/20260827_RundeE_H1_EPSG25832_v2.laz"
  )
  hit <- explicit[nzchar(explicit) & file.exists(explicit)]
  if (length(hit)) return(normalizePath(hit[1], winslash = "/", mustWork = FALSE))

  # Fallback: any matching .laz under Runde/
  found <- list.files(
    file.path(mnk_root, "Runde"),
    pattern = "20260827_RundeE_H1_EPSG25832_v2\\.laz$",
    full.names = TRUE,
    recursive = TRUE,
    ignore.case = TRUE
  )
  if (length(found)) return(normalizePath(found[1], winslash = "/", mustWork = FALSE))

  stop(
    "Full source LAZ not found under:\n  ", file.path(mnk_root, "Runde"), "\n",
    "Expected: Runde/20260827_RundeE_H1_EPSG25832_v2.laz\n",
    "Or set:\n  Sys.setenv(RUNDE_LAZ = '",
    file.path(mnk_root, "Runde", "20260827_RundeE_H1_EPSG25832_v2.laz"), "')"
  )
}

MNK_ROOT <- resolve_mnk_root()
ann_dir  <- file.path(MNK_ROOT, "Runde", "Annotation_data")
out_dir  <- file.path(MNK_ROOT, "Runde", "RF_classification")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

laz_full <- resolve_runde_laz(MNK_ROOT)

message("MNK_ROOT : ", MNK_ROOT)
message("ann_dir  : ", ann_dir)
message("laz_full : ", laz_full)
message("out_dir  : ", out_dir)

# -----------------------------------------------------------------------------
# Memory / compute settings for ~1 TB server
# Peak RAM driver is: kNN index + per-chunk neighbour matrices
# -----------------------------------------------------------------------------
# Leave headroom; do not try to pin "all" RAM into one object.
PRED_CHUNK <- as.integer(Sys.getenv("RUNDE_PRED_CHUNK", unset = "50000"))
# 100k/class × 5 killed the Jupyter cgroup with randomForest; keep this modest.
# Raise via: Sys.setenv(RUNDE_MAX_TRAIN = "50000") once ranger path is confirmed.
MAX_TRAIN_PER_CLASS <- as.integer(Sys.getenv("RUNDE_MAX_TRAIN", unset = "30000"))
NTREE   <- as.integer(Sys.getenv("RUNDE_NTREE", unset = "200"))
HOLDOUT <- 0.20
SEED    <- 42L
K_NN    <- 40L
RADIUS_M <- 3.0

# Cap threads — detectCores can return 250+ on this host and oversubscribe badly
n_threads <- as.integer(Sys.getenv("RUNDE_N_THREADS", unset = "32"))
n_threads <- max(1L, min(n_threads, parallel::detectCores(logical = TRUE), 64L))
Sys.setenv(
  OMP_NUM_THREADS = n_threads,
  OPENBLAS_NUM_THREADS = n_threads,
  MKL_NUM_THREADS = n_threads
)
options(Ncpus = n_threads)
message(sprintf("Threads requested: %d | PRED_CHUNK: %s", n_threads, format(PRED_CHUNK, big.mark = ",")))

mem_report <- function(tag = "") {
  if (.Platform$OS.type == "unix" && file.exists("/proc/self/status")) {
    rss <- NA_character_
    st <- readLines("/proc/self/status", warn = FALSE)
    line <- st[grepl("^VmRSS:", st)]
    if (length(line)) rss <- sub(".*:\\s+", "", line[1])
    message(sprintf("[mem] %s VmRSS=%s", tag, rss))
  } else {
    message(sprintf("[mem] %s (RSS unavailable on this OS)", tag))
  }
  invisible(gc())
}

# -----------------------------------------------------------------------------
# Class codes (must match annotation merge)
# -----------------------------------------------------------------------------
class_levels <- c(2L, 39L, 40L, 41L, 42L, 45L)
class_names <- c(
  "2"  = "land",
  "39" = "soft_bottom",
  "40" = "hard_bottom",
  "41" = "water_surface",
  "42" = "vegetation",
  "45" = "noise"
)

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
# Build a reusable KD-tree once (nabor::WKNND). Rebuilding this every chunk
# on a multi‑million-point cloud is what typically OOMs RStudio.
build_knn_index <- function(ref_xyz) {
  if (has_nabor) {
    message("Building reusable nabor WKNND index on ", format(nrow(ref_xyz), big.mark = ","), " points ...")
    ref_xyz <- as.matrix(ref_xyz)
    storage.mode(ref_xyz) <- "double"
    return(nabor::WKNND(ref_xyz))
  }
  NULL
}

knn_query <- function(ref_xyz, query_xyz, k, tree = NULL, extra_for_self = TRUE) {
  # WKNND/WKNNF are Rcpp reference classes. Correct call is positional:
  #   tree$query(query_matrix, k, eps, radius)
  # (nabor does NOT export a query() function)
  query_xyz <- as.matrix(query_xyz)
  storage.mode(query_xyz) <- "double"
  kk <- if (isTRUE(extra_for_self)) {
    min(as.integer(k) + 1L, nrow(ref_xyz))
  } else {
    min(as.integer(k), nrow(ref_xyz))
  }

  if (has_nabor && !is.null(tree)) {
    res <- tree$query(query_xyz, as.integer(kk), 0, 0)
    list(nn.idx = res$nn.idx, nn.dists = res$nn.dists)
  } else if (has_nabor) {
    res <- nabor::knn(data = as.matrix(ref_xyz), query = query_xyz, k = kk)
    list(nn.idx = res$nn.idx, nn.dists = res$nn.dists)
  } else {
    res <- RANN::nn2(data = as.matrix(ref_xyz), query = query_xyz, k = kk)
    list(nn.idx = res$nn.idx, nn.dists = res$nn.dists)
  }
}

# Chunked kNN for large query sets (annotation match / big prediction blocks)
knn_query_chunked <- function(ref_xyz, query_xyz, k, tree = NULL,
                              extra_for_self = TRUE, chunk = PRED_CHUNK) {
  n <- nrow(query_xyz)
  kk <- if (isTRUE(extra_for_self)) min(as.integer(k) + 1L, nrow(ref_xyz)) else min(as.integer(k), nrow(ref_xyz))
  nn.idx <- matrix(NA_integer_, nrow = n, ncol = kk)
  nn.dists <- matrix(NA_real_, nrow = n, ncol = kk)
  for (start in seq(1L, n, by = chunk)) {
    end <- min(start + chunk - 1L, n)
    message(sprintf("  kNN query %s – %s", format(start, big.mark = ","), format(end, big.mark = ",")))
    res <- knn_query(
      ref_xyz, query_xyz[start:end, , drop = FALSE],
      k = k, tree = tree, extra_for_self = extra_for_self
    )
    nn.idx[start:end, ] <- res$nn.idx
    nn.dists[start:end, ] <- res$nn.dists
    rm(res); invisible(gc())
  }
  list(nn.idx = nn.idx, nn.dists = nn.dists)
}

compute_features_from_knn <- function(query_xyz, query_intensity, ref_xyz, kn,
                                      radius = RADIUS_M, inten_scale = NULL) {
  # drop nearest neighbour (often self)
  idx <- kn$nn.idx[, -1, drop = FALSE]
  dst <- kn$nn.dists[, -1, drop = FALSE]
  valid <- dst <= radius
  too_few <- rowSums(valid) < 3
  if (any(too_few)) valid[too_few, ] <- TRUE

  z_nb <- matrix(ref_xyz[idx, 3], nrow = nrow(idx))
  x_nb <- matrix(ref_xyz[idx, 1], nrow = nrow(idx))
  y_nb <- matrix(ref_xyz[idx, 2], nrow = nrow(idx))
  z_nb[!valid] <- NA_real_
  x_nb[!valid] <- NA_real_
  y_nb[!valid] <- NA_real_
  d_nb <- dst
  d_nb[!valid] <- NA_real_

  zx <- query_xyz[, 3]; xx <- query_xyz[, 1]; yy <- query_xyz[, 2]
  n_valid <- pmax(rowSums(valid), 1)

  zmin <- apply(z_nb, 1, min, na.rm = TRUE)
  zmax <- apply(z_nb, 1, max, na.rm = TRUE)
  xy <- sqrt(sweep(x_nb, 1, xx, "-")^2 + sweep(y_nb, 1, yy, "-")^2)

  n_low <- max(4L, as.integer(0.4 * ncol(z_nb)))
  z_sorted <- t(apply(z_nb, 1, function(v) sort(v, na.last = TRUE)))
  z_low_mean <- rowMeans(z_sorted[, seq_len(n_low), drop = FALSE], na.rm = TRUE)

  vx <- apply(x_nb, 1, var, na.rm = TRUE)
  vy <- apply(y_nb, 1, var, na.rm = TRUE)
  vz <- apply(z_nb, 1, var, na.rm = TRUE)
  vxy <- vx + vy

  if (is.null(inten_scale)) {
    inten_scale <- as.numeric(quantile(query_intensity, 0.95, na.rm = TRUE))
    if (!is.finite(inten_scale) || inten_scale <= 0) inten_scale <- 1
  }

  out <- data.frame(
    dz_local_min   = as.numeric(zx - zmin),
    z_percentile   = as.numeric(rowSums(z_nb <= zx, na.rm = TRUE) / n_valid),
    plane_residual = as.numeric(abs(zx - z_low_mean)),
    local_slope    = as.numeric(abs(zmax - zmin) / pmax(apply(xy, 1, max, na.rm = TRUE), 1e-3)),
    planarity      = as.numeric(vxy / (vxy + vz + 1e-6)),
    linearity      = as.numeric(abs(vx - vy) / (vxy + 1e-6)),
    sphericity     = as.numeric(vz / (vxy + vz + 1e-6)),
    vert_span      = as.numeric(zmax - zmin),
    slab_score     = as.numeric(rowSums(abs(sweep(z_nb, 1, zx, "-")) <= 0.35 & (xy >= 0.4), na.rm = TRUE) / n_valid),
    frac_below     = as.numeric(rowSums(z_nb < (zx - 0.05), na.rm = TRUE) / n_valid),
    mean_nn_dist   = as.numeric(rowMeans(d_nb, na.rm = TRUE)),
    intensity_norm = as.numeric(query_intensity / inten_scale)
  )
  out[] <- lapply(out, function(v) ifelse(is.finite(v), v, 0))
  out
}

# =============================================================================
# 1. Load + classify + merge annotations
# =============================================================================
message("Reading annotation LAS files ...")
runde_soft    <- readLAS(file.path(ann_dir, "Soft_bottom_annotation.las"),   select = "xyzic")
runde_veg     <- readLAS(file.path(ann_dir, "Vegetation_annotation.las"),    select = "xyzic")
runde_hard    <- readLAS(file.path(ann_dir, "Hard_bottom_annotation.las"),   select = "xyzic")
runde_land    <- readLAS(file.path(ann_dir, "Land_annotation.las"),          select = "xyzic")
runde_noise   <- readLAS(file.path(ann_dir, "Noise_annotation.las"),         select = "xyzic")
runde_surface <- readLAS(file.path(ann_dir, "Water_surface_annotation.las"), select = "xyzic")
runde_soft$Classification    <- 39L
runde_hard$Classification    <- 40L
runde_surface$Classification <- 41L
runde_veg$Classification     <- 42L
runde_land$Classification    <- 2L
runde_noise$Classification   <- 45L
runde_annotation <- rbind(
  runde_soft, runde_veg, runde_hard, runde_land, runde_noise, runde_surface)
rm(runde_soft, runde_veg, runde_hard, runde_land, runde_noise, runde_surface); mem_report("after annotations")

message("Annotations: ", format(npoints(runde_annotation), big.mark = ","))
print(table(runde_annotation$Classification))

# =============================================================================
# 2. Load full source cloud
# =============================================================================
message("Reading full source LAZ (xyz + intensity + class) ...")
las_full <- readLAS(laz_full, select = "xyzic")
stopifnot(!is.null(las_full), npoints(las_full) > 0)
message("Full cloud points: ", format(npoints(las_full), big.mark = ","))
mem_report("after full LAZ")

# Single XYZ matrix used as kNN reference (avoid rebuilding from LAS each time)
ref_xyz <- cbind(las_full$X, las_full$Y, las_full$Z)
storage.mode(ref_xyz) <- "double"
knn_index <- build_knn_index(ref_xyz)
mem_report("after knn index")

# =============================================================================
# 3. Training table from annotations
# =============================================================================
ann_xyz <- cbind(runde_annotation$X, runde_annotation$Y, runde_annotation$Z)
ann_i   <- as.numeric(runde_annotation$Intensity)
ann_y   <- factor(
  as.character(runde_annotation$Classification),
  levels = as.character(class_levels),
  labels = unname(class_names[as.character(class_levels)])
)

message("Matching annotations to full cloud (≤2 cm) ...")
nn_match <- knn_query_chunked(
  ref_xyz, ann_xyz, k = 1L, tree = knn_index,
  extra_for_self = FALSE, chunk = PRED_CHUNK
)
matched  <- nn_match$nn.dists[, 1] <= 0.02
message(sprintf(
  "  matched: %s / %s (%.1f%%)",
  format(sum(matched), big.mark = ","),
  format(length(matched), big.mark = ","),
  100 * mean(matched)
))

train_xyz <- ann_xyz
train_i   <- ann_i
train_y   <- ann_y
if (any(matched)) {
  j <- nn_match$nn.idx[matched, 1]
  train_xyz[matched, ] <- ref_xyz[j, , drop = FALSE]
  train_i[matched]     <- as.numeric(las_full$Intensity[j])
}

ok <- !is.na(train_y)
train_xyz <- train_xyz[ok, , drop = FALSE]
train_i   <- train_i[ok]
train_y   <- droplevels(train_y[ok])

set.seed(SEED)
keep <- unlist(lapply(levels(train_y), function(cl) {
  idx <- which(train_y == cl)
  if (length(idx) > MAX_TRAIN_PER_CLASS) sample(idx, MAX_TRAIN_PER_CLASS) else idx
}), use.names = FALSE)
train_xyz <- train_xyz[keep, , drop = FALSE]
train_i   <- train_i[keep]
train_y   <- droplevels(train_y[keep])
message("Training pool after balance: ", format(length(train_y), big.mark = ","))
print(table(train_y))

message("Computing training features ...")
kn_tr <- knn_query_chunked(
  ref_xyz, train_xyz, k = K_NN, tree = knn_index,
  extra_for_self = TRUE, chunk = PRED_CHUNK
)
inten_scale <- as.numeric(quantile(train_i, 0.95, na.rm = TRUE))
if (!is.finite(inten_scale) || inten_scale <= 0) inten_scale <- 1
X_ann <- compute_features_from_knn(train_xyz, train_i, ref_xyz, kn_tr, inten_scale = inten_scale)
rm(kn_tr); mem_report("after training features")

# Checkpoint so a later OOM during RF does not force full recompute of features
train_cache <- file.path(out_dir, "train_features_cache.rds")
saveRDS(
  list(X_ann = X_ann, train_y = train_y, inten_scale = inten_scale,
       matched = matched, nn_match_idx = nn_match$nn.idx[, 1]),
  train_cache
)
message("Saved training cache: ", train_cache)

# =============================================================================
# 4. Train + assess  (ranger preferred — randomForest OOM-killed at 500k×300)
# =============================================================================
set.seed(SEED)
idx_te <- caret::createDataPartition(train_y, p = HOLDOUT, list = FALSE)
X_te <- X_ann[idx_te, , drop = FALSE]; y_te <- train_y[idx_te]
X_tr <- X_ann[-idx_te, , drop = FALSE]; y_tr <- train_y[-idx_te]

# Keep only what hard-lock needs later; free the big annotation LAS
ann_class_matched <- as.integer(runde_annotation$Classification[matched])
rm(runde_annotation); invisible(gc()); mem_report("before RF fit")

if (has_ranger) {
  message("Fitting ranger (num.trees=", NTREE, ", threads=", n_threads, ") ...")
  df_tr <- data.frame(X_tr, .y = y_tr, check.names = FALSE)
  rf <- ranger::ranger(
    dependent.variable.name = ".y",
    data = df_tr,
    num.trees = NTREE,
    importance = "permutation",
    min.node.size = 2,
    num.threads = n_threads,
    probability = FALSE,
    verbose = TRUE,
    seed = SEED
  )
  print(rf)
  pred_te <- predict(rf, data = data.frame(X_te, check.names = FALSE))$predictions
  pred_te <- factor(pred_te, levels = levels(y_te))

  imp_vec <- rf$variable.importance
  imp_df <- data.frame(
    variable = names(imp_vec),
    MeanDecreaseAccuracy = as.numeric(imp_vec),
    stringsAsFactors = FALSE
  ) |>
    arrange(desc(MeanDecreaseAccuracy))
  write.csv(imp_df, file.path(out_dir, "variable_importance.csv"), row.names = FALSE)
  rm(df_tr)
} else {
  message("ranger unavailable — fitting randomForest (ntree=", NTREE, ") ...")
  rf <- randomForest::randomForest(
    x = X_tr, y = y_tr,
    ntree = NTREE,
    importance = TRUE,
    nodesize = 5,
    do.trace = 25
  )
  print(rf)
  pred_te <- predict(rf, X_te)
  imp <- randomForest::importance(rf)
  write.csv(imp, file.path(out_dir, "variable_importance.csv"))
  imp_df <- as.data.frame(imp) |>
    tibble::rownames_to_column("variable") |>
    arrange(desc(MeanDecreaseAccuracy))
}

saveRDS(rf, file.path(out_dir, "runde_rf_multiclass.rds"))
saveRDS(
  list(
    class_names = class_names, class_levels = class_levels,
    k = K_NN, radius = RADIUS_M, inten_scale = inten_scale,
    feat_names = names(X_ann),
    engine = if (has_ranger) "ranger" else "randomForest"
  ),
  file.path(out_dir, "runde_rf_meta.rds")
)

cm <- caret::confusionMatrix(pred_te, y_te)
print(cm)
capture.output(cm, file = file.path(out_dir, "holdout_confusion_matrix.txt"))
write.csv(as.matrix(cm$table), file.path(out_dir, "holdout_confusion_counts.csv"))

ggsave(
  file.path(out_dir, "variable_importance_MDA.png"),
  ggplot(imp_df, aes(MeanDecreaseAccuracy, reorder(variable, MeanDecreaseAccuracy))) +
    geom_col(fill = "#3B6D8F") +
    labs(
      title = "Runde RF — variable importance",
      subtitle = if (has_ranger) "ranger permutation importance" else "randomForest MDA",
      x = "Importance", y = NULL
    ) +
    theme_bw(),
  width = 7, height = 5, dpi = 300
)

cm_tab <- as.matrix(cm$table)
cm_pct <- sweep(cm_tab, 2, pmax(colSums(cm_tab), 1), "/") * 100
write.csv(round(cm_pct, 2), file.path(out_dir, "holdout_confusion_percent.csv"))

cm_df <- as.data.frame(as.table(cm_pct))
names(cm_df) <- c("Prediction", "Reference", "Pct")
ggsave(
  file.path(out_dir, "holdout_confusion_matrix.png"),
  ggplot(cm_df, aes(Reference, Prediction, fill = Pct)) +
    geom_tile(colour = "white") +
    geom_text(aes(label = sprintf("%.1f", Pct)), size = 3.0) +
    scale_fill_gradient(low = "#f7fbff", high = "#08306b", name = "% of\nreference") +
    labs(
      title = "Runde RF — hold-out confusion matrix (%)",
      subtitle = sprintf(
        "Cells = %% of true (reference) class | Accuracy = %.3f | Kappa = %.3f",
        cm$overall["Accuracy"], cm$overall["Kappa"]
      ),
      x = "Reference (annotation)", y = "Prediction"
    ) +
    theme_bw() +
    theme(axis.text.x = element_text(angle = 30, hjust = 1)),
  width = 9, height = 7, dpi = 300
)

rm(X_ann, X_tr, X_te, train_xyz, train_i, y_tr, y_te, pred_te, imp_df, cm_df)
invisible(gc()); mem_report("after model + plots")

# =============================================================================
# 5. Predict full cloud (memory-safe chunked)
# =============================================================================
message("Predicting full cloud in chunks of ", format(PRED_CHUNK, big.mark = ","), " ...")
n <- npoints(las_full)
pred_class <- integer(n)

level_to_code <- setNames(class_levels, class_names[as.character(class_levels)])

# With nabor, pass ref_xyz once; tree construction cost is paid in first query.
# Keep chunks modest so neighbour matrices (chunk × k) stay bounded.
for (start in seq(1L, n, by = PRED_CHUNK)) {
  end <- min(start + PRED_CHUNK - 1L, n)
  message(sprintf("  points %s – %s", format(start, big.mark = ","), format(end, big.mark = ",")))

  q_xyz <- cbind(las_full$X[start:end], las_full$Y[start:end], las_full$Z[start:end])
  q_i   <- as.numeric(las_full$Intensity[start:end])

  kn <- knn_query(ref_xyz, q_xyz, k = K_NN, tree = knn_index)
  feats <- compute_features_from_knn(q_xyz, q_i, ref_xyz, kn, inten_scale = inten_scale)
  if (inherits(rf, "ranger")) {
    pr <- predict(rf, data = feats)$predictions
  } else {
    pr <- predict(rf, feats)
  }
  pred_class[start:end] <- as.integer(unname(level_to_code[as.character(pr)]))

  # Free chunk temporaries immediately (keep knn_index + ref_xyz + las_full)
  rm(q_xyz, q_i, kn, feats, pr)
  if (((start - 1L) / PRED_CHUNK) %% 10 == 0) mem_report(sprintf("chunk %s", format(start, big.mark = ",")))
  invisible(gc())
}

las_full$Classification <- as.integer(pred_class)
rm(pred_class)

# Hard-lock matched annotation points
if (any(matched)) {
  j <- nn_match$nn.idx[matched, 1]
  las_full$Classification[j] <- ann_class_matched
}

out_laz <- file.path(out_dir, "20260827_RundeE_H1_EPSG25832_v2_RFclassified.laz")
message("Writing classified LAZ: ", out_laz)
writeLAS(las_full, out_laz)

message("Predicted class counts:")
print(table(las_full$Classification))
mem_report("done")
message("Done. Outputs in: ", out_dir)
