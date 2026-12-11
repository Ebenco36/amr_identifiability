args <- commandArgs(TRUE)
library(jsonlite)
r <- fromJSON(args[1]); d <- read.csv(r$data_path,na.strings="NA"); set.seed(r$seed)
out <- tryCatch({
  if(r$method %in% c("mice","missForest")) for(v in names(d)) if(all(na.omit(d[[v]]) %in% c(0,1))) d[[v]] <- factor(d[[v]],levels=c(0,1))
  if(r$method=="mice") {
    m <- mice::make.method(d)
    for(v in names(d)) if(anyNA(d[[v]])) m[v] <- if(is.factor(d[[v]])) "logreg" else "pmm"
    f <- mice::mice(d,m=10,maxit=10,method=m,printFlag=FALSE,seed=r$seed)
    q <- u <- numeric(f$m)
    for(j in seq_len(f$m)) { y <- as.numeric(as.character(mice::complete(f,j)[[r$target]]))==r$value; q[j] <- mean(y); u[j] <- var(as.numeric(y))/length(y) }
    p <- mice::pool.scalar(q,u,n=nrow(d)); z <- qt(1-r$alpha/2,p$df)
    list(status="ESTIMATED",estimate=p$qbar,lower=p$qbar-z*sqrt(p$t),upper=p$qbar+z*sqrt(p$t))
  } else if(r$method=="missForest") {
    f <- missForest::missForest(d,maxiter=10,ntree=100,verbose=FALSE)
    list(status="ESTIMATED",estimate=mean(as.numeric(as.character(f$ximp[[r$target]]))==r$value))
  } else {
    x <- as.matrix(d); storage.mode(x)<-"double"; p <- norm::prelim.norm(x); f <- norm::em.norm(p,showits=FALSE); mu <- norm::getparam.norm(p,f)$mu[match(r$target,colnames(x))]
    list(status="ESTIMATED",estimate=if(r$value==1) mu else 1-mu)
  }
},error=function(e) list(status="ERROR",message=conditionMessage(e)))
write_json(out,args[2],auto_unbox=TRUE,na="null",digits=16)
