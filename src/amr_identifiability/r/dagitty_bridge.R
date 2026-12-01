# Bridge between amr_identifiability (Python) and the dagitty R package.
#
#   Rscript dagitty_bridge.R request.json response.json
#
# The request is a JSON object with any of:
#   dag           DAGitty text of the graph, latent nodes marked [latent]
#   implications  types for impliedConditionalIndependencies, e.g. ["missing.edge"]
#   dseparated    [{x: [...], y: [...], z: [...]}]: dagitty::dseparated for each
#   data          path to a CSV file; every column is read as a categorical variable
#   tests         [{id, x, y, z: [...], where: {column: value}}]: dagitty::ciTest with
#                 type "cis.chisq" on the rows where every `where` column has its value
#   conf_level    confidence level of the RMSEA interval (default 0.95)
#
# The response has the dagitty version and one entry per part of the request. Nothing is
# printed and nothing leaves the machine.

suppressPackageStartupMessages({
  library(dagitty)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) stop("usage: Rscript dagitty_bridge.R request.json response.json")
req <- fromJSON(args[[1]], simplifyVector = FALSE)
out <- list(dagitty_version = as.character(packageVersion("dagitty")))

as_chr <- function(v) if (is.null(v)) character(0) else as.character(unlist(v))

g <- if (!is.null(req$dag)) dagitty(req$dag) else NULL

if (!is.null(req$implications)) {
  if (is.null(g)) stop("implications need a dag")
  out$implications <- list()
  for (type in as_chr(req$implications)) {
    cis <- impliedConditionalIndependencies(g, type = type)
    out$implications[[type]] <- unname(lapply(cis, function(ci) list(x = I(as_chr(ci$X)), y = I(as_chr(ci$Y)), z = I(as_chr(ci$Z)))))
  }
}

if (!is.null(req$dseparated)) {
  if (is.null(g)) stop("dseparated needs a dag")
  out$dseparated <- vapply(req$dseparated, function(q) {
    dseparated(g, as_chr(q$x), as_chr(q$y), as_chr(q$z))
  }, logical(1))
}

if (!is.null(req$tests)) {
  if (is.null(req$data)) stop("tests need data")
  data <- read.csv(req$data, colClasses = "character", na.strings = "", check.names = FALSE)
  conf <- if (is.null(req$conf_level)) 0.95 else req$conf_level
  out$tests <- unname(lapply(req$tests, function(t) {
    x <- as_chr(t$x); y <- as_chr(t$y); z <- as_chr(t$z)
    keep <- rep(TRUE, nrow(data))
    for (col in names(t$where)) keep <- keep & !is.na(data[[col]]) & data[[col]] == as.character(t$where[[col]])
    cols <- c(x, y, z)
    sub <- data[keep, cols, drop = FALSE]
    sub <- sub[stats::complete.cases(sub), , drop = FALSE]
    for (col in cols) sub[[col]] <- droplevels(factor(sub[[col]]))
    res <- list(id = t$id, n = nrow(sub))
    if (nrow(sub) < 2) return(c(res, error = "fewer than two rows meet the conditions"))
    flat <- c(x, y)[vapply(c(x, y), function(col) nlevels(sub[[col]]) < 2, logical(1))]
    if (length(flat)) return(c(res, constant = paste(flat, collapse = ", ")))
    r <- tryCatch(
      ciTest(x, y, if (length(z)) z else NULL, sub, type = "cis.chisq", conf.level = conf),
      error = function(e) conditionMessage(e)
    )
    if (is.character(r)) return(c(res, error = r))
    c(res, list(
      rmsea = r[1, 1], x2 = r[1, 2], df = r[1, 3], p = r[1, 4],
      rmsea_lo = r[1, 5], rmsea_hi = r[1, 6]
    ))
  }))
}

writeLines(toJSON(out, auto_unbox = TRUE, digits = NA, null = "null", na = "null"), args[[2]])
