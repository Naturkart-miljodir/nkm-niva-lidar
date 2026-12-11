# =============================================================================
# Raet — multiclass RF on annotations → assess → classify full LAZ
# NEW script (does not overwrite the Runde classifier)
#
# Classes (5):
#   land=2, bottom=40, water_surface=41, vegetation=42, noise=45
#
# Server layout:
#   .../MarintNaturKart/Raet/Annotation_data/*.las
#   .../MarintNaturKart/Raet/20260630_NIVA_RaMap_H1_25832.laz      ← WIDE (train features)
#   .../MarintNaturKart/Raet/20260630_NIVA_RaMap_H1_25832_AOI.laz  ← AOI (predict)
#
# Train on land–sea annotation strips across the wide cloud; predict on AOI only.
# Paul et al. 2025 inspired local neighbourhood features; classifier = ranger
# =============================================================================

# -----------------------------------------------------------------------------
# Install missing packages every run (server sessions do not keep installed pkgs)
# -----------------------------------------------------------------------------
ensure_packages <- function(pkgs, repos = "https://cloud.r-project.org") {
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
  "lidR", "ranger", "randomForest", "caret", "dplyr", "ggplot2",
  "tidyr", "tibble", "nabor", "RANN", "rlas"
))
has_ranger <- requireNamespace("ranger", quietly = TRUE)

# Ensure a .lax spatial index sits beside the wide LAZ (makes -keep_xy / clip fast).
# Without it, each tile scan can take many minutes on a 263M-point file and looks "hung".
ensure_lax_index <- function(laz_path) {
  lax_path <- sub("\\.(la[sz])$", ".lax", laz_path, ignore.case = TRUE)
  if (file.exists(lax_path)) {
    message("Spatial index OK: ", lax_path)
    return(invisible(lax_path))
  }
  message(
    "No .lax index found — building one (one-time, may take several minutes):\n  ",
    laz_path
  )
  flush.console()
  ok <- FALSE
  if (requireNamespace("rlas", quietly = TRUE) && "writelax" %in% getNamespaceExports("rlas")) {
    tryCatch({
      rlas::writelax(laz_path)
      ok <- file.exists(lax_path)
    }, error = function(e) message("rlas::writelax failed: ", e$message))
  }
  if (!ok) {
    # LAStools lasindex if available on PATH
    lasindex <- Sys.which("lasindex")
    if (nzchar(lasindex)) {
      status <- system2(lasindex, c("-i", laz_path), stdout = TRUE, stderr = TRUE)
      ok <- file.exists(lax_path)
      if (!ok) message(paste(status, collapse = "\n"))
    }
  }
  if (!ok || !file.exists(lax_path)) {
    warning(
      "Could not build .lax index. Tiled reads will be VERY slow ",
      "(full-file scan per tile). Consider running lasindex on the wide LAZ."
    )
    return(invisible(NULL))
  }
  message("Created: ", lax_path)
  invisible(lax_path)
}

# Fast local crop from wide LAZ (uses .lax when present)
read_xy_crop <- function(laz_path, xmin, ymin, xmax, ymax) {
  filt <- sprintf("-keep_xy %.3f %.3f %.3f %.3f", xmin, ymin, xmax, ymax)
  message(sprintf("    reading crop [%.1f,%.1f]–[%.1f,%.1f] ...", xmin, ymin, xmax, ymax))
  flush.console()
  t0 <- proc.time()[["elapsed"]]
  las <- readLAS(laz_path, select = "xyzic", filter = filt)
  dt <- proc.time()[["elapsed"]] - t0
  n <- if (is.null(las)) 0L else npoints(las)
  message(sprintf("    read %s pts in %.1f s", format(n, big.mark = ","), dt))
  flush.console()
  las
}

has_nabor <- requireNamespace("nabor", quietly = TRUE)
has_rann  <- requireNamespace("RANN", quietly = TRUE)
if (!has_nabor && !has_rann) {
  stop("Neither nabor nor RANN could be installed/loaded.")
}
if (has_nabor) {
  suppressPackageStartupMessages(library(nabor))
  message("Using nabor (KD-tree built once, reused across chunks)")
} else {
  message("nabor not available — falling back to RANN")
  suppressPackageStartupMessages(library(RANN))
}

# -----------------------------------------------------------------------------
# Paths (remote server) — Raet-specific
# Override: Sys.setenv(MNK_ROOT = ".../MarintNaturKart")
#           Sys.setenv(RAET_TRAIN_LAZ = ".../20260630_NIVA_RaMap_H1_25832.laz")
#           Sys.setenv(RAET_PRED_LAZ  = ".../20260630_NIVA_RaMap_H1_25832_AOI.laz")
# -----------------------------------------------------------------------------
resolve_mnk_root <- function() {
  env <- Sys.getenv("MNK_ROOT", unset = "")
  candidates <- c(
    env,
    getwd(),
    file.path(getwd(), ".."),
    file.path(Sys.getenv("HOME"), "CPL_NIVA_SeaBee", "LiDAR", "MarintNaturKart"),
    file.path(getwd(), "CPL_NIVA_SeaBee", "LiDAR", "MarintNaturKart"),
    "CPL_NIVA_SeaBee/LiDAR/MarintNaturKart",
    "/home/notebook/CPL_NIVA_SeaBee/LiDAR/MarintNaturKart",
    "/home/jovyan/CPL_NIVA_SeaBee/LiDAR/MarintNaturKart",
    "G:/SeaBee_NIVA/MarintNaturKart/MNK LiDAR 2026",
    "G:/SeaBee_NIVA/MarintNaturKart"
  )
  candidates <- unique(candidates[nzchar(candidates)])
  for (p in candidates) {
    if (dir.exists(file.path(p, "Raet", "Annotation_data"))) {
      return(normalizePath(p, winslash = "/", mustWork = FALSE))
    }
  }
  stop(
    "Could not find MarintNaturKart root containing Raet/Annotation_data.\n",
    "Set Sys.setenv(MNK_ROOT = '...') to the folder that contains Raet/."
  )
}

resolve_raet_file <- function(mnk_root, env_var, filename, label) {
  explicit <- c(
    Sys.getenv(env_var, unset = ""),
    file.path(mnk_root, "Raet", filename),
    file.path(mnk_root, filename),
    file.path("G:/SeaBee_NIVA/MarintNaturKart/MNK LiDAR 2026/Raet", filename)
  )
  hit <- explicit[nzchar(explicit) & file.exists(explicit)]
  if (length(hit)) return(normalizePath(hit[1], winslash = "/", mustWork = FALSE))

  found <- list.files(
    file.path(mnk_root, "Raet"),
    pattern = paste0("^", gsub("\\.", "\\\\.", filename), "$"),
    full.names = TRUE,
    recursive = TRUE,
    ignore.case = TRUE
  )
  if (length(found)) return(normalizePath(found[1], winslash = "/", mustWork = FALSE))

  stop(
    label, " not found.\n",
    "Expected: Raet/", filename, "\n",
    "Or set: Sys.setenv(", env_var, " = '/full/path/to/file.laz')"
  )
}

MNK_ROOT <- resolve_mnk_root()
ann_dir  <- file.path(MNK_ROOT, "Raet", "Annotation_data")
out_dir  <- file.path(MNK_ROOT, "Raet", "RF_classification")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

# WIDE cloud: neighbour reference + annotation matching for training
laz_train <- resolve_raet_file(
  MNK_ROOT, "RAET_TRAIN_LAZ",
  "20260630_NIVA_RaMap_H1_25832.laz",
  "Wide Raet training LAZ"
)
# AOI cloud: prediction target only
laz_pred <- resolve_raet_file(
  MNK_ROOT, "RAET_PRED_LAZ",
  "20260630_NIVA_RaMap_H1_25832_AOI.laz",
  "Raet AOI prediction LAZ"
)

message("MNK_ROOT  : ", MNK_ROOT)
message("ann_dir   : ", ann_dir)
message("laz_train : ", laz_train, "  (wide — feature neighbours)")
message("laz_pred  : ", laz_pred, "  (AOI — predict)")
message("out_dir   : ", out_dir)

# -----------------------------------------------------------------------------
# Memory / compute settings
# -----------------------------------------------------------------------------
PRED_CHUNK <- as.integer(Sys.getenv("RAET_PRED_CHUNK", unset = "50000"))
MAX_TRAIN_PER_CLASS <- as.integer(Sys.getenv("RAET_MAX_TRAIN", unset = "30000"))
NTREE   <- as.integer(Sys.getenv("RAET_NTREE", unset = "200"))
HOLDOUT <- 0.20
SEED    <- 42L
K_NN    <- 40L
RADIUS_M <- 3.0
# Spatial tiles for training features — never load/index the full 263M-point wide cloud
# Smaller tiles + ref cap avoid Jupyter "Kernel died" OOM on dense coastal crops.
TRAIN_TILE_M   <- as.numeric(Sys.getenv("RAET_TRAIN_TILE_M", unset = "80"))
TRAIN_BUFFER_M <- max(RADIUS_M + 2, 5)  # extra metres around each tile for neighbours
MAX_LOCAL_REF  <- as.integer(Sys.getenv("RAET_MAX_LOCAL_REF", unset = "400000"))
SKIP_FEATURES  <- toupper(Sys.getenv("RAET_SKIP_FEATURES", unset = "0")) %in% c("1", "TRUE", "YES")

n_threads <- as.integer(Sys.getenv("RAET_N_THREADS", unset = "32"))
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
    st <- readLines("/proc/self/status", warn = FALSE)
    line <- st[grepl("^VmRSS:", st)]
    rss <- if (length(line)) sub(".*:\\s+", "", line[1]) else NA_character_
    message(sprintf("[mem] %s VmRSS=%s", tag, rss))
  } else {
    message(sprintf("[mem] %s (RSS unavailable on this OS)", tag))
  }
  invisible(gc())
}

# -----------------------------------------------------------------------------
# Class codes — Raet 5-class scheme (matches your merge script)
#   land=2, bottom=40, surface=41, veg=42, noise=45
# -----------------------------------------------------------------------------
class_levels <- c(2L, 40L, 41L, 42L, 45L)
class_names <- c(
  "2"  = "land",
  "40" = "bottom",
  "41" = "water_surface",
  "42" = "vegetation",
  "45" = "noise"
)

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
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
# 1. Load + classify + merge Raet annotations
# =============================================================================
message("Reading Raet annotation LAS files ...")
raet_veg     <- readLAS(file.path(ann_dir, "vegetation_annotation.las"),      select = "xyzic")
raet_bottom  <- readLAS(file.path(ann_dir, "bottom_annotation_merged.las"),   select = "xyzic")
raet_land    <- readLAS(file.path(ann_dir, "land_annotation_merged.las"),     select = "xyzic")
raet_noise   <- readLAS(file.path(ann_dir, "noise_annotation_merged.las"),    select = "xyzic")
raet_surface <- readLAS(file.path(ann_dir, "surface_annotation_merged.las"),  select = "xyzic")

raet_veg$Classification     <- 42L
raet_bottom$Classification  <- 40L
raet_land$Classification    <- 2L
raet_noise$Classification   <- 45L
raet_surface$Classification <- 41L

raet_annotation <- rbind(raet_veg, raet_bottom, raet_land, raet_noise, raet_surface)
rm(raet_veg, raet_bottom, raet_land, raet_noise, raet_surface)
mem_report("after annotations")

message("Annotations: ", format(npoints(raet_annotation), big.mark = ","))
print(table(raet_annotation$Classification))

# =============================================================================
# 2–3. Balance annotations, then compute features via SPATIAL TILES of the wide
#      cloud (never load/index all ~263M points — that OOMs the Jupyter cgroup)
# =============================================================================
train_cache <- file.path(out_dir, "raet_train_features_cache.rds")
feat_progress <- file.path(out_dir, "raet_feature_progress.rds")

feat_names <- c(
  "dz_local_min", "z_percentile", "plane_residual", "local_slope",
  "planarity", "linearity", "sphericity", "vert_span",
  "slab_score", "frac_below", "mean_nn_dist", "intensity_norm"
)

# Only reuse features when explicitly requested (avoid stale AOI-only caches)
reuse_cache <- FALSE
if (SKIP_FEATURES) {
  if (!file.exists(train_cache)) {
    stop("RAET_SKIP_FEATURES=1 but missing cache: ", train_cache)
  }
  reuse_cache <- TRUE
  message("RAET_SKIP_FEATURES=1 — loading ", train_cache)
}

if (reuse_cache) {
  cache <- readRDS(train_cache)
  X_ann <- cache$X_ann
  train_y <- cache$train_y
  train_xyz <- cache$train_xyz
  train_i <- cache$train_i
  inten_scale <- cache$inten_scale
  if (is.null(train_i)) train_i <- rep(1, length(train_y))
  message("Loaded features for ", format(length(train_y), big.mark = ","), " points from cache")
  rm(raet_annotation, cache); invisible(gc())
} else {
  ann_xyz <- cbind(raet_annotation$X, raet_annotation$Y, raet_annotation$Z)
  ann_i   <- as.numeric(raet_annotation$Intensity)
  ann_y   <- factor(
    as.character(raet_annotation$Classification),
    levels = as.character(class_levels),
    labels = unname(class_names[as.character(class_levels)])
  )
  rm(raet_annotation); invisible(gc())

  ok <- !is.na(ann_y)
  ann_xyz <- ann_xyz[ok, , drop = FALSE]
  ann_i   <- ann_i[ok]
  ann_y   <- droplevels(ann_y[ok])

  set.seed(SEED)
  keep <- unlist(lapply(levels(ann_y), function(cl) {
    idx <- which(ann_y == cl)
    if (length(idx) > MAX_TRAIN_PER_CLASS) sample(idx, MAX_TRAIN_PER_CLASS) else idx
  }), use.names = FALSE)
  train_xyz <- ann_xyz[keep, , drop = FALSE]
  train_i   <- ann_i[keep]
  train_y   <- droplevels(ann_y[keep])
  rm(ann_xyz, ann_i, ann_y); invisible(gc())

  message("Training pool after balance: ", format(length(train_y), big.mark = ","))
  print(table(train_y))
  inten_scale <- as.numeric(quantile(train_i, 0.95, na.rm = TRUE))
  if (!is.finite(inten_scale) || inten_scale <= 0) inten_scale <- 1

  # Resume partial progress if same n and seed layout
  X_ann <- as.data.frame(matrix(NA_real_, nrow = nrow(train_xyz), ncol = length(feat_names)))
  names(X_ann) <- feat_names
  done_tiles <- character(0)
  if (file.exists(feat_progress)) {
    prog <- readRDS(feat_progress)
    same_n <- !is.null(prog$n) && identical(as.integer(prog$n), nrow(train_xyz))
    same_tile <- !is.null(prog$tile_m) && isTRUE(all.equal(as.numeric(prog$tile_m), TRAIN_TILE_M))
    if (same_n && same_tile && !is.null(prog$X_ann) && !is.null(prog$done_tiles)) {
      message("Resuming feature progress: ", length(prog$done_tiles), " tiles already done")
      X_ann <- prog$X_ann
      done_tiles <- prog$done_tiles
      if (!is.null(prog$train_y)) train_y <- prog$train_y
      if (!is.null(prog$train_xyz)) train_xyz <- prog$train_xyz
      if (!is.null(prog$train_i)) train_i <- prog$train_i
      if (!is.null(prog$inten_scale)) inten_scale <- prog$inten_scale
    } else {
      message("Ignoring old feature progress (tile size or n mismatch) — starting fresh")
    }
    rm(prog)
  }

  tx <- as.integer(floor(train_xyz[, 1] / TRAIN_TILE_M))
  ty <- as.integer(floor(train_xyz[, 2] / TRAIN_TILE_M))
  tile_id <- paste(tx, ty, sep = "_")
  tiles <- sort(unique(tile_id))
  message(sprintf(
    "Computing training features in %d spatial tiles (%.0f m + %.0f m buffer; max ref=%s) ...",
    length(tiles), TRAIN_TILE_M, TRAIN_BUFFER_M, format(MAX_LOCAL_REF, big.mark = ",")
  ))
  ensure_lax_index(laz_train)
  flush.console()

  for (ti in seq_along(tiles)) {
    tid <- tiles[ti]
    if (tid %in% done_tiles) {
      message(sprintf("  tile %d / %d (%s): skip (already done)", ti, length(tiles), tid))
      next
    }
    ii <- which(tile_id == tid)
    message(sprintf(
      "  tile %d / %d (%s): %s training pts  [%s]",
      ti, length(tiles), tid, format(length(ii), big.mark = ","),
      format(Sys.time(), "%H:%M:%S")
    ))
    flush.console()

    xb <- range(train_xyz[ii, 1])
    yb <- range(train_xyz[ii, 2])

    las_loc <- tryCatch(
      read_xy_crop(
        laz_train,
        xb[1] - TRAIN_BUFFER_M, yb[1] - TRAIN_BUFFER_M,
        xb[2] + TRAIN_BUFFER_M, yb[2] + TRAIN_BUFFER_M
      ),
      error = function(e) {
        message("    read error: ", e$message)
        NULL
      }
    )
    if (is.null(las_loc) || npoints(las_loc) < 10L) {
      warning("Empty/near-empty tile crop for ", tid, " — features left 0")
      X_ann[ii, ] <- 0
    } else {
      n_loc <- npoints(las_loc)
      if (n_loc > MAX_LOCAL_REF) {
        message(sprintf(
          "    dense crop (%s pts) — subsampling to %s for kNN",
          format(n_loc, big.mark = ","), format(MAX_LOCAL_REF, big.mark = ",")
        ))
        set.seed(SEED + ti)
        keep_ref <- sort(sample.int(n_loc, MAX_LOCAL_REF))
        ref_loc <- cbind(las_loc$X[keep_ref], las_loc$Y[keep_ref], las_loc$Z[keep_ref])
      } else {
        ref_loc <- cbind(las_loc$X, las_loc$Y, las_loc$Z)
      }
      storage.mode(ref_loc) <- "double"
      rm(las_loc); invisible(gc())

      message("    kNN + features ..."); flush.console()
      kn_loc <- knn_query(
        ref_loc, train_xyz[ii, , drop = FALSE],
        k = K_NN, tree = NULL, extra_for_self = TRUE
      )
      feats_ii <- compute_features_from_knn(
        train_xyz[ii, , drop = FALSE], train_i[ii], ref_loc, kn_loc,
        inten_scale = inten_scale
      )
      X_ann[ii, ] <- feats_ii
      rm(ref_loc, kn_loc, feats_ii)
    }

    done_tiles <- c(done_tiles, tid)
    saveRDS(
      list(
        n = nrow(train_xyz), X_ann = X_ann, done_tiles = done_tiles,
        train_y = train_y, train_xyz = train_xyz, train_i = train_i,
        inten_scale = inten_scale, tile_m = TRAIN_TILE_M
      ),
      feat_progress
    )
    mem_report(sprintf("after tile %d", ti))
    invisible(gc())
  }

  X_ann[] <- lapply(X_ann, function(v) ifelse(is.finite(v), v, 0))
  mem_report("after training features (tiled)")

  saveRDS(
    list(
      X_ann = X_ann, train_y = train_y, train_xyz = train_xyz, train_i = train_i,
      inten_scale = inten_scale, laz_train = laz_train, laz_pred = laz_pred,
      train_tile_m = TRAIN_TILE_M
    ),
    train_cache
  )
  message("Saved training cache: ", train_cache)
  if (file.exists(feat_progress)) file.remove(feat_progress)
}

# =============================================================================
# 4. Train + assess
# =============================================================================
set.seed(SEED)
idx_te <- caret::createDataPartition(train_y, p = HOLDOUT, list = FALSE)
X_te <- X_ann[idx_te, , drop = FALSE]; y_te <- train_y[idx_te]
X_tr <- X_ann[-idx_te, , drop = FALSE]; y_tr <- train_y[-idx_te]

mem_report("before RF fit")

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

saveRDS(rf, file.path(out_dir, "raet_rf_multiclass.rds"))
saveRDS(
  list(
    site = "Raet",
    class_names = class_names, class_levels = class_levels,
    k = K_NN, radius = RADIUS_M, inten_scale = inten_scale,
    feat_names = colnames(X_tr),
    engine = if (has_ranger) "ranger" else "randomForest",
    laz_train = laz_train,
    laz_pred = laz_pred
  ),
  file.path(out_dir, "raet_rf_meta.rds")
)

cm <- caret::confusionMatrix(pred_te, y_te)
print(cm)
capture.output(cm, file = file.path(out_dir, "holdout_confusion_matrix.txt"))
write.csv(as.matrix(cm$table), file.path(out_dir, "holdout_confusion_counts.csv"))

cm_tab <- as.matrix(cm$table)
cm_pct <- sweep(cm_tab, 2, pmax(colSums(cm_tab), 1), "/") * 100
write.csv(round(cm_pct, 2), file.path(out_dir, "holdout_confusion_percent.csv"))

ggsave(
  file.path(out_dir, "variable_importance_MDA.png"),
  ggplot(imp_df, aes(MeanDecreaseAccuracy, reorder(variable, MeanDecreaseAccuracy))) +
    geom_col(fill = "#3B6D8F") +
    labs(
      title = "Raet RF — variable importance",
      subtitle = if (has_ranger) "ranger permutation importance" else "randomForest MDA",
      x = "Importance", y = NULL
    ) +
    theme_bw(),
  width = 7, height = 5, dpi = 300
)

cm_df <- as.data.frame(as.table(cm_pct))
names(cm_df) <- c("Prediction", "Reference", "Pct")
ggsave(
  file.path(out_dir, "holdout_confusion_matrix.png"),
  ggplot(cm_df, aes(Reference, Prediction, fill = Pct)) +
    geom_tile(colour = "white") +
    geom_text(aes(label = sprintf("%.1f", Pct)), size = 3.0) +
    scale_fill_gradient(low = "#f7fbff", high = "#08306b", name = "% of\nreference") +
    labs(
      title = "Raet RF — hold-out confusion matrix (%)",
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
# 5. Predict on AOI only (local features from AOI neighbourhoods)
# =============================================================================
message("Reading AOI LAZ for prediction (keeping RGB if present) ...")
las_pred <- tryCatch(
  readLAS(laz_pred, select = "xyzicRGB"),
  error = function(e) readLAS(laz_pred, select = "xyzic")
)
stopifnot(!is.null(las_pred), npoints(las_pred) > 0)
message("AOI points: ", format(npoints(las_pred), big.mark = ","))
mem_report("after AOI LAZ")

ref_xyz <- cbind(las_pred$X, las_pred$Y, las_pred$Z)
storage.mode(ref_xyz) <- "double"
knn_index <- build_knn_index(ref_xyz)
mem_report("after knn index (AOI)")

message("Predicting AOI in chunks of ", format(PRED_CHUNK, big.mark = ","), " ...")
n <- npoints(las_pred)
pred_class <- integer(n)
level_to_code <- setNames(class_levels, class_names[as.character(class_levels)])

for (start in seq(1L, n, by = PRED_CHUNK)) {
  end <- min(start + PRED_CHUNK - 1L, n)
  message(sprintf("  points %s – %s", format(start, big.mark = ","), format(end, big.mark = ",")))

  q_xyz <- cbind(las_pred$X[start:end], las_pred$Y[start:end], las_pred$Z[start:end])
  q_i   <- as.numeric(las_pred$Intensity[start:end])

  kn <- knn_query(ref_xyz, q_xyz, k = K_NN, tree = knn_index)
  feats <- compute_features_from_knn(q_xyz, q_i, ref_xyz, kn, inten_scale = inten_scale)
  if (inherits(rf, "ranger")) {
    pr <- predict(rf, data = feats)$predictions
  } else {
    pr <- predict(rf, feats)
  }
  pred_class[start:end] <- as.integer(unname(level_to_code[as.character(pr)]))

  rm(q_xyz, q_i, kn, feats, pr)
  if (((start - 1L) / PRED_CHUNK) %% 10 == 0) mem_report(sprintf("chunk %s", format(start, big.mark = ",")))
  invisible(gc())
}

las_pred$Classification <- as.integer(pred_class)
rm(pred_class, ref_xyz, knn_index)
invisible(gc())

out_laz <- file.path(out_dir, "20260630_NIVA_RaMap_H1_25832_AOI_RFclassified.laz")
message("Writing classified AOI LAZ: ", out_laz)
writeLAS(las_pred, out_laz)

message("Predicted class counts:")
print(table(las_pred$Classification))
mem_report("done")
message("Done. Outputs in: ", out_dir)
message("Trained on strips vs wide cloud; predicted on AOI only.")
