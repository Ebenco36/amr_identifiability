# Bridge to the dosearch R package (Tikka, Hyttinen & Karvanen 2021), a second, independent
# identification engine for missing-data problems.
#
#   Rscript dosearch_bridge.R request.json response.json
#
# The request is {lib: optional library path, items: [{graph, missing_data, data, query, seconds}]}
# in dosearch's own syntax (indicators are 1 when the value is observed). The response has the
# dosearch version and, for each item, {identifiable, formula} or {error}.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) stop("usage: Rscript dosearch_bridge.R request.json response.json")
suppressPackageStartupMessages(library(jsonlite))
req <- fromJSON(args[[1]], simplifyVector = FALSE)
lib <- if (!is.null(req$lib)) path.expand(req$lib) else NULL
suppressPackageStartupMessages(library(dosearch, lib.loc = lib))
out <- list(dosearch_version = as.character(packageVersion("dosearch", lib.loc = lib)), items = list())
for (it in req$items) {
  res <- tryCatch({
    r <- dosearch(it$data, it$query, it$graph, missing_data = it$missing_data,
                  control = list(time_limit = as.numeric(it$seconds) / 3600, benchmark = TRUE))
    list(identifiable = isTRUE(r$identifiable), formula = if (isTRUE(r$identifiable)) as.character(r$formula) else "",
         elapsed_ms = if (!is.null(r$time)) as.numeric(r$time) else NA_real_)
  }, error = function(e) list(error = conditionMessage(e)))
  out$items[[length(out$items) + 1]] <- res
}
write(toJSON(out, auto_unbox = TRUE), args[[2]])
