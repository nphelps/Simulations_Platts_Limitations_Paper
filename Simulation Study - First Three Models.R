#load necessary packages
library(dplyr)
library(tidyr)
library(mgcv)
library(ggplot2)
library(betacal)

#size of calibration dataset
cal_data_size <- 100000 #used 100000 and 1000000
#parameter to control degree of imbalance
w <- 2 #used 2, 3/2, and 1.1
#sampling rate for 0s
sampling_rate <- 0.0023 #used 0.0023, 0.02125, and 0.125
#indicates which of the three base models is being considered
base_model <- "perfect" #used "perfect", "push0.5", and "pushextreme"
#set run to individual (used for plotting) or 10 to get mean and std dev of metrics
run <- "10" #used "individual" and "10"

if(run == "individual")
{
  #creating data for calibration models to learn from
  
  set.seed(2)
  x1 <- runif(cal_data_size, -0.4, 0.6)
  x2 <- runif(cal_data_size, -0.2, 0.8)
  x3 <- runif(cal_data_size, -0.4, 1)
  x4 <- runif(cal_data_size, -0.1, 0.9)
  x5 <- runif(cal_data_size, 0, 5)
  x6 <- runif(cal_data_size, 0, 3)
  x7 <- runif(cal_data_size, 1, 4)
  x8 <- runif(cal_data_size, 1, 7)
  x9 <- runif(cal_data_size, 1, 3)
  x10 <- runif(cal_data_size, 0, 2)
  
  val <- x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8 + x9 + x10 +
    x1*x3 + x2*x5 + x4*x9 + x6*x7 + x8*x10 + x3*x4*x1*x2 + x9*x10*x1*x2
  val_adj <- log(99)/40*val - w*log(99)
  probs <- exp(val_adj)/(1 + exp(val_adj))
  outcome <- as.factor(rbinom(length(probs), 1, probs))
  
  gammas <- probs*1/(sampling_rate - probs*sampling_rate + probs*1)
  
  if(base_model == "perfect")
  {
    gammas_mod <- gammas
    gammas_adj <- probs
  }
  
  if(base_model == "push0.5")
  {
    gammas_mod <- pmin(pmax(-1/10*log(1/gammas - 1) + 0.5, 0), 1)
    gammas_adj <- gammas_mod*sampling_rate/(1 - gammas_mod*1 + gammas_mod*sampling_rate)
    
  }
  
  if(base_model == "pushextreme")
  {
    gammas_mod <- 1/(1 + exp(-10*(gammas - 0.5)))
    gammas_adj <- gammas_mod*sampling_rate/(1 - gammas_mod*1 + gammas_mod*sampling_rate)
  }
  
  data <- data.frame(x1 = x1, x2 = x2, x3 = x3, x4 = x4, x5 = x5, x6 = x6, x7 = x7,
                     x8 = x8, x9 = x9, x10 = x10, probs = probs, outcome = outcome,
                     gammas = gammas_mod)
  
  data <- data %>% arrange(desc(outcome))
  
  
  #creating testing dataset for evaluating the models
  
  set.seed(4)
  x1 <- runif(1000000, -0.4, 0.6)
  x2 <- runif(1000000, -0.2, 0.8)
  x3 <- runif(1000000, -0.4, 1)
  x4 <- runif(1000000, -0.1, 0.9)
  x5 <- runif(1000000, 0, 5)
  x6 <- runif(1000000, 0, 3)
  x7 <- runif(1000000, 1, 4)
  x8 <- runif(1000000, 1, 7)
  x9 <- runif(1000000, 1, 3)
  x10 <- runif(1000000, 0, 2)
  
  val <- x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8 + x9 + x10 +
    x1*x3 + x2*x5 + x4*x9 + x6*x7 + x8*x10 + x3*x4*x1*x2 + x9*x10*x1*x2
  val_adj <- log(99)/40*val - w*log(99)
  probs <- exp(val_adj)/(1 + exp(val_adj))
  gammas <- probs*1/(sampling_rate - probs*sampling_rate + probs*1)
  
  if(base_model == "perfect")
  {
    gammas_mod <- gammas
    gammas_adj <- probs
  }
  
  if(base_model == "push0.5")
  {
    gammas_mod <- pmin(pmax(-1/10*log(1/gammas - 1) + 0.5, 0), 1)
    gammas_adj <- gammas_mod*sampling_rate/(1 - gammas_mod*1 + gammas_mod*sampling_rate)
    
  }
  
  if(base_model == "pushextreme")
  {
    gammas_mod <- 1/(1 + exp(-10*(gammas - 0.5)))
    gammas_adj <- gammas_mod*sampling_rate/(1 - gammas_mod*1 + gammas_mod*sampling_rate)
  }
  
  
  testing <- data.frame(x1 = x1, x2 = x2, x3 = x3, x4 = x4, x5 = x5, x6 = x6, x7 = x7,
                        x8 = x8, x9 = x9, x10 = x10, probs = probs, gammas = gammas_mod,
                        gammas_adj = gammas_adj)
  
  testing <- testing %>% arrange(probs)
  
  testing_outcomes <- rbinom(n = nrow(testing), size = 1, prob = testing$probs)
  
  #fitting the calibration models
  lr <- glm(outcome ~ gammas, data = data, family = binomial())
  lr_log <- glm(outcome ~ log(gammas/(1-gammas)), data = data, family = binomial())
  gam <- gam(outcome ~ s(gammas), data = data, family = binomial())
  gam_log <- gam(outcome ~ s(log(gammas/(1-gammas))), data = data, family = binomial())
  isofit <- as.stepfun(isoreg(data$gammas, as.numeric(data$outcome)-1))
  beta_mod <- beta_calibration(p = data$gammas, y = data$outcome, parameters = "abm")
  
  #getting predictions
  preds_lr <- predict.glm(lr, testing, type = "response")
  preds_lr_log <- predict.glm(lr_log, testing, type = "response")
  preds_gam <- predict.gam(gam, testing, type = "response")
  preds_gam_log <- predict.gam(gam_log, testing, type = "response")
  preds_iso <- isofit(testing$gammas)
  preds_beta <- beta_predict(testing$gammas, beta_mod)
  
  #printing evaluation metrics
  
  print("Metrics:")
  
  print(sqrt(mean((testing$probs - preds_lr)^2))*10^4)
  print(sqrt(mean((testing$probs - preds_lr_log)^2))*10^4)
  print(sqrt(mean((testing$probs - preds_gam)^2))*10^4)
  print(sqrt(mean((testing$probs - preds_gam_log)^2))*10^4)
  print(sqrt(mean((testing$probs - preds_iso)^2))*10^4)
  print(sqrt(mean((testing$probs - preds_beta)^2))*10^4)
  print(sqrt(mean((testing$probs - testing$gammas_adj)^2))*10^4)
  
  print(mean(abs(testing$probs - preds_lr))*10^4)
  print(mean(abs(testing$probs - preds_lr_log))*10^4)
  print(mean(abs(testing$probs - preds_gam))*10^4)
  print(mean(abs(testing$probs - preds_gam_log))*10^4)
  print(mean(abs(testing$probs - preds_iso))*10^4)
  print(mean(abs(testing$probs - preds_beta))*10^4)
  print(mean(abs(testing$probs - testing$gammas_adj))*10^4)
  
  #plot to compare true probabilities to predictions
  
  plot(x = testing$probs, y = testing$probs, col = "black", type = "l",
       xlab = "True Probability", ylab = "Predicted Probability", lwd = 4)
  lines(x = testing$probs, y = preds_lr, col = "red", lwd = 2)
  lines(x = testing$probs, y = preds_lr_log, col = "green", lwd = 2)
  lines(x = testing$probs, y = preds_gam, col = "blue", lty = "dashed", lwd = 2)
  lines(x = testing$probs, y = preds_gam_log, col = "magenta", lty = "dashed", lwd = 2)
  lines(x = testing$probs, y = preds_iso, col = "orange", lwd = 2)
  lines(x = testing$probs, y = preds_beta, col = "brown", lwd = 2)
  lines(x = testing$probs, y = testing$gammas_adj, col = "cyan", lwd = 2)
}

if(run == "10")
{
  #create arrays to hold evaluation metrics
  
  ps_rmse <- numeric(10)
  ps_logit_rmse <- numeric(10)
  ps_gam_rmse <- numeric(10)
  ps_gam_logit_rmse <- numeric(10)
  iso_rmse <- numeric(10)
  beta_rmse <- numeric(10)
  analytical_rmse <- numeric(10)
  
  ps_mae <- numeric(10)
  ps_logit_mae <- numeric(10)
  ps_gam_mae <- numeric(10)
  ps_gam_logit_mae <- numeric(10)
  iso_mae <- numeric(10)
  beta_mae <- numeric(10)
  analytical_mae <- numeric(10)
  
  index <- 1
  
  #using seeds 10 to 19
  for(seed in 10:19)
  {
    #creating data for calibration models to learn from
    
    set.seed(seed)
    x1 <- runif(cal_data_size, -0.4, 0.6)
    x2 <- runif(cal_data_size, -0.2, 0.8)
    x3 <- runif(cal_data_size, -0.4, 1)
    x4 <- runif(cal_data_size, -0.1, 0.9)
    x5 <- runif(cal_data_size, 0, 5)
    x6 <- runif(cal_data_size, 0, 3)
    x7 <- runif(cal_data_size, 1, 4)
    x8 <- runif(cal_data_size, 1, 7)
    x9 <- runif(cal_data_size, 1, 3)
    x10 <- runif(cal_data_size, 0, 2)
    
    val <- x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8 + x9 + x10 +
      x1*x3 + x2*x5 + x4*x9 + x6*x7 + x8*x10 + x3*x4*x1*x2 + x9*x10*x1*x2
    val_adj <- log(99)/40*val - w*log(99)
    probs <- exp(val_adj)/(1 + exp(val_adj))
    outcome <- as.factor(rbinom(length(probs), 1, probs))
    
    gammas <- probs*1/(sampling_rate - probs*sampling_rate + probs*1)
    
    if(base_model == "perfect")
    {
      gammas_mod <- gammas
      gammas_adj <- probs
    }
    
    if(base_model == "push0.5")
    {
      gammas_mod <- pmin(pmax(-1/10*log(1/gammas - 1) + 0.5, 0), 1)
      gammas_adj <- gammas_mod*sampling_rate/(1 - gammas_mod*1 + gammas_mod*sampling_rate)
      
    }
    
    if(base_model == "pushextreme")
    {
      gammas_mod <- 1/(1 + exp(-10*(gammas - 0.5)))
      gammas_adj <- gammas_mod*sampling_rate/(1 - gammas_mod*1 + gammas_mod*sampling_rate)
    }
    
    data <- data.frame(x1 = x1, x2 = x2, x3 = x3, x4 = x4, x5 = x5, x6 = x6, x7 = x7,
                       x8 = x8, x9 = x9, x10 = x10, probs = probs, outcome = outcome,
                       gammas = gammas_mod)
    
    data <- data %>% arrange(desc(outcome))
    
    
    #creating testing dataset for evaluating the models
    
    set.seed(seed + 10)
    x1 <- runif(1000000, -0.4, 0.6)
    x2 <- runif(1000000, -0.2, 0.8)
    x3 <- runif(1000000, -0.4, 1)
    x4 <- runif(1000000, -0.1, 0.9)
    x5 <- runif(1000000, 0, 5)
    x6 <- runif(1000000, 0, 3)
    x7 <- runif(1000000, 1, 4)
    x8 <- runif(1000000, 1, 7)
    x9 <- runif(1000000, 1, 3)
    x10 <- runif(1000000, 0, 2)
    
    val <- x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8 + x9 + x10 +
      x1*x3 + x2*x5 + x4*x9 + x6*x7 + x8*x10 + x3*x4*x1*x2 + x9*x10*x1*x2
    val_adj <- log(99)/40*val - w*log(99)
    probs <- exp(val_adj)/(1 + exp(val_adj))
    gammas <- probs*1/(sampling_rate - probs*sampling_rate + probs*1)
    
    if(base_model == "perfect")
    {
      gammas_mod <- gammas
      gammas_adj <- probs
    }
    
    if(base_model == "push0.5")
    {
      gammas_mod <- pmin(pmax(-1/10*log(1/gammas - 1) + 0.5, 0), 1)
      gammas_adj <- gammas_mod*sampling_rate/(1 - gammas_mod*1 + gammas_mod*sampling_rate)
      
    }
    
    if(base_model == "pushextreme")
    {
      gammas_mod <- 1/(1 + exp(-10*(gammas - 0.5)))
      gammas_adj <- gammas_mod*sampling_rate/(1 - gammas_mod*1 + gammas_mod*sampling_rate)
    }
    
    
    testing <- data.frame(x1 = x1, x2 = x2, x3 = x3, x4 = x4, x5 = x5, x6 = x6, x7 = x7,
                          x8 = x8, x9 = x9, x10 = x10, probs = probs, gammas = gammas_mod,
                          gammas_adj = gammas_adj)
    
    testing <- testing %>% arrange(probs)
    
    testing_outcomes <- rbinom(n = nrow(testing), size = 1, prob = testing$probs)
    
    #fitting calibration models
    lr <- glm(outcome ~ gammas, data = data, family = binomial())
    lr_log <- glm(outcome ~ log(gammas/(1-gammas)), data = data, family = binomial())
    gam <- gam(outcome ~ s(gammas), data = data, family = binomial())
    gam_log <- gam(outcome ~ s(log(gammas/(1-gammas))), data = data, family = binomial())
    isofit <- as.stepfun(isoreg(data$gammas, as.numeric(data$outcome)-1))
    beta_mod <- tryCatch(beta_calibration(p = data$gammas, y = data$outcome, parameters = "abm"),
                         error = function(e){beta_calibration(p = data$gammas, y = data$outcome, parameters = "am")})

    #getting predictions
    preds_lr <- predict.glm(lr, testing, type = "response")
    preds_lr_log <- predict.glm(lr_log, testing, type = "response")
    preds_gam <- predict.gam(gam, testing, type = "response")
    preds_gam_log <- predict.gam(gam_log, testing, type = "response")
    preds_iso <- isofit(testing$gammas)
    preds_beta <- beta_predict(testing$gammas, beta_mod)
    
    #storing evaluation metrics
    
    ps_rmse[index] <- sqrt(mean((testing$probs - preds_lr)^2))
    ps_logit_rmse[index] <- sqrt(mean((testing$probs - preds_lr_log)^2))
    ps_gam_rmse[index] <- sqrt(mean((testing$probs - preds_gam)^2))
    ps_gam_logit_rmse[index] <- sqrt(mean((testing$probs - preds_gam_log)^2))
    iso_rmse[index] <- sqrt(mean((testing$probs - preds_iso)^2))
    beta_rmse[index] <- sqrt(mean((testing$probs - preds_beta)^2))
    analytical_rmse[index] <- sqrt(mean((testing$probs - testing$gammas_adj)^2))
    
    ps_mae[index] <- mean(abs(testing$probs - preds_lr))
    ps_logit_mae[index] <- mean(abs(testing$probs - preds_lr_log))
    ps_gam_mae[index] <- mean(abs(testing$probs - preds_gam))
    ps_gam_logit_mae[index] <- mean(abs(testing$probs - preds_gam_log))
    iso_mae[index] <- mean(abs(testing$probs - preds_iso))
    beta_mae[index] <- mean(abs(testing$probs - preds_beta))
    analytical_mae[index] <- mean(abs(testing$probs - testing$gammas_adj))

    index <- index + 1
  }
  
  #print mean and 95% confidence interval of the evaluation metrics
  
  print("Metrics:")
  
  print("RMSE:")
  
  print(paste0(round(mean(ps_rmse)*10^4, 2), " (",
               round((mean(ps_rmse)-2.262*sd(ps_rmse)/sqrt(10))*10^4, 2), ", ",
               round((mean(ps_rmse)+2.262*sd(ps_rmse)/sqrt(10))*10^4, 2), ")"))
  print(paste0(round(mean(ps_logit_rmse)*10^4, 2), " (",
               round((mean(ps_logit_rmse)-2.262*sd(ps_logit_rmse)/sqrt(10))*10^4, 2), ", ",
               round((mean(ps_logit_rmse)+2.262*sd(ps_logit_rmse)/sqrt(10))*10^4, 2), ")"))
  print(paste0(round(mean(ps_gam_rmse)*10^4, 2), " (",
               round((mean(ps_gam_rmse)-2.262*sd(ps_gam_rmse)/sqrt(10))*10^4, 2), ", ",
               round((mean(ps_gam_rmse)+2.262*sd(ps_gam_rmse)/sqrt(10))*10^4, 2), ")"))
  print(paste0(round(mean(ps_gam_logit_rmse)*10^4, 2), " (",
               round((mean(ps_gam_logit_rmse)-2.262*sd(ps_gam_logit_rmse)/sqrt(10))*10^4, 2), ", ",
               round((mean(ps_gam_logit_rmse)+2.262*sd(ps_gam_logit_rmse)/sqrt(10))*10^4, 2), ")"))
  print(paste0(round(mean(iso_rmse)*10^4, 2), " (",
               round((mean(iso_rmse)-2.262*sd(iso_rmse)/sqrt(10))*10^4, 2), ", ",
               round((mean(iso_rmse)+2.262*sd(iso_rmse)/sqrt(10))*10^4, 2), ")"))
  print(paste0(round(mean(beta_rmse)*10^4, 2), " (",
               round((mean(beta_rmse)-2.262*sd(beta_rmse)/sqrt(10))*10^4, 2), ", ",
               round((mean(beta_rmse)+2.262*sd(beta_rmse)/sqrt(10))*10^4, 2), ")"))
  print(paste0(round(mean(analytical_rmse)*10^4, 2), " (",
               round((mean(analytical_rmse)-2.262*sd(analytical_rmse)/sqrt(10))*10^4, 2), ", ",
               round((mean(analytical_rmse)+2.262*sd(analytical_rmse)/sqrt(10))*10^4, 2), ")"))
  
  print("MAE:")
  
  print(paste0(round(mean(ps_mae)*10^4, 2), " (",
               round((mean(ps_mae)-2.262*sd(ps_mae)/sqrt(10))*10^4, 2), ", ",
               round((mean(ps_mae)+2.262*sd(ps_mae)/sqrt(10))*10^4, 2), ")"))
  print(paste0(round(mean(ps_logit_mae)*10^4, 2), " (",
               round((mean(ps_logit_mae)-2.262*sd(ps_logit_mae)/sqrt(10))*10^4, 2), ", ",
               round((mean(ps_logit_mae)+2.262*sd(ps_logit_mae)/sqrt(10))*10^4, 2), ")"))
  print(paste0(round(mean(ps_gam_mae)*10^4, 2), " (",
               round((mean(ps_gam_mae)-2.262*sd(ps_gam_mae)/sqrt(10))*10^4, 2), ", ",
               round((mean(ps_gam_mae)+2.262*sd(ps_gam_mae)/sqrt(10))*10^4, 2), ")"))
  print(paste0(round(mean(ps_gam_logit_mae)*10^4, 2), " (",
               round((mean(ps_gam_logit_mae)-2.262*sd(ps_gam_logit_mae)/sqrt(10))*10^4, 2), ", ",
               round((mean(ps_gam_logit_mae)+2.262*sd(ps_gam_logit_mae)/sqrt(10))*10^4, 2), ")"))
  print(paste0(round(mean(iso_mae)*10^4, 2), " (",
               round((mean(iso_mae)-2.262*sd(iso_mae)/sqrt(10))*10^4, 2), ", ",
               round((mean(iso_mae)+2.262*sd(iso_mae)/sqrt(10))*10^4, 2), ")"))
  print(paste0(round(mean(beta_mae)*10^4, 2), " (",
               round((mean(beta_mae)-2.262*sd(beta_mae)/sqrt(10))*10^4, 2), ", ",
               round((mean(beta_mae)+2.262*sd(beta_mae)/sqrt(10))*10^4, 2), ")"))
  print(paste0(round(mean(analytical_mae)*10^4, 2), " (",
               round((mean(analytical_mae)-2.262*sd(analytical_mae)/sqrt(10))*10^4, 2), ", ",
               round((mean(analytical_mae)+2.262*sd(analytical_mae)/sqrt(10))*10^4, 2), ")"))
  
}


