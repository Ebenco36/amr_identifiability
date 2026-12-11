args <- commandArgs(TRUE)
library(jsonlite); library(flexMissing)
r <- fromJSON(args[1],simplifyVector=FALSE); d <- read.csv(r$data_path,na.strings="NA")
chr <- function(x) as.character(unlist(x)); edges <- lapply(r$edges,chr)
g <- make.graph(obs_variables=chr(r$observed),missing_variables=chr(r$partial),missing_indicators=chr(r$indicators),di_edges=edges)
id <- f.ID_algorithm(g,fulllaw=FALSE); out <- list(target_law_id=isTRUE(id$target$id_status))
if(is.null(r$indicator)) { out$ipw_status <- "NOT_APPLICABLE"; out$m_estimate_status <- "NOT_APPLICABLE" } else {
  tryCatch({
    forms <- list(); for(v in chr(r$indicators)) { pa <- vapply(Filter(function(e)e[2]==v,edges),function(e)e[1],character(1)); forms[[v]] <- paste(v,"~",if(length(pa)) paste(pa,collapse=" + ") else "1") }
    p <- f.propensity(graph=g,data=d,ID=id,law="target",link.R="logit",formula.R=forms,crossfit=FALSE,superlearner=FALSE,vocal=FALSE)
    s <- unlist(id$target$id_status_collection); non <- names(s)[which(s==FALSE)]
    w <- find_clique(graph=g,data=d,vocal=FALSE,propensitys=p,est_R=r$indicator,non_ID_nodes=non)$magic_weight
    stopifnot(length(w)==nrow(d),all(is.finite(w)),all(w>=0),any(w>0),all(!is.na(d[[r$target]][w>0])))
    z <- numeric(nrow(d)); z[w>0] <- w[w>0]*(d[[r$target]][w>0]==r$value); out$ipw <- mean(z)
    tryCatch({ f <- f.Mestimation(data=d,graph=g,propensitys=p,ID=id,law="target",est_FUN=function(data,theta)c(as.numeric(data[[r$target]]==r$value)-theta[1]),variables=list(r$target),start=c(.1),vocal=FALSE); out$m_estimate <- as.numeric(f$results@estimates[1]) },error=function(e){out$m_estimate_status<<-"ERROR";out$m_estimate_error<<-conditionMessage(e)})
  },error=function(e){out$ipw_status<<-"ERROR";out$ipw_error<<-conditionMessage(e);out$m_estimate_status<<-"UNRESOLVED"})
}
write_json(out,args[2],auto_unbox=TRUE,na="null",digits=16)
