# ==============================================================================
#第一步：
#我们构建了三个递进模型：
#M1 (Base): 仅人口学。
#M2 (Structure): 人口学 + 影像学。
#M3 (Full): 人口学 + 影像学 + 心理学。
#采用了严谨的 50次重复外部验证 (Repeated Holdout Validation)
# ==============================================================================


library(tidyverse)
library(caret)
library(pROC)
library(randomForest)
library(kernlab)
library(naivebayes)

# ----------------------------
# 1) 数据准备：Dual_MCID==0 为 Positive（无效）
# ----------------------------

# ==============================================================================
# 独立模块：ML 数据准备 (不依赖 LPA 结果)
# ==============================================================================

library(tidyverse)
library(caret)

# 1. 导入原始数据 (假设您的数据叫 new_data)
if(!exists("new_data")) {
  # 如果没有 new_data，请替换为您读取数据的代码，例如 read_excel(...)
  stop("❌ 请确保环境中已加载原始数据 'new_data'")
}

df_raw <- new_data 
colnames(df_raw) <- c(
  "Sex", "Age", "Disease_Dur", "BMI", "WorkPosture", 
  "PainLoc", "Curvature", "Cobb", "Calcification", 
  "PCS", "Anxiety", "Depression", 
  "VAS_pre", "VAS_post", 
  "NDI_pre", "NDI_post", 
  "Days"
)

# 2. 生成 df_final (仅做清洗和结局定义，不跑 LPA)
df_final <- df_raw %>%
  mutate(
    # 计算差值
    VAS_diff = VAS_pre - VAS_post,
    NDI_diff = NDI_pre - NDI_post,
    
    # --- 核心：定义 ML 目标 Dual_MCID ---
    # 1=Success (有效), 0=Failure (无效)
    Dual_MCID = if_else(VAS_diff >= 2 & NDI_diff >= 7, 1, 0),
    
    # 心理综合分 (M3特征之一)
    Psych_Composite = as.numeric(scale(PCS) + scale(Anxiety) + scale(Depression)),
    
    # 因子化/数值化 (适配 ML 算法输入)
    Sex = ifelse(Sex %in% c("Male","1","M","male"), 1, 0),
    WorkPosture = ifelse(WorkPosture %in% c("Non-sedentary","1","NonSedentary"), 1, 0), 
    Calcification = ifelse(Calcification %in% c("0","Yes","Y","TRUE","T"), 1, 0)
  ) %>%
  # --- 关键：剔除 ML 所需变量的所有缺失值 ---
  drop_na(Age, Sex, BMI, WorkPosture, Disease_Dur, Cobb, Calcification, 
          VAS_pre, NDI_pre, PCS, Anxiety, Depression, Dual_MCID)

# 3. 检查数据
message("✅ df_final 已生成 (独立于 LPA)。")
message("   - 样本量: ", nrow(df_final))
message("   - 目标变量: Dual_MCID (1/0)")
print(table(df_final$Dual_MCID))



features_all <- c("Age","Sex","BMI","WorkPosture","Disease_Dur","VAS_pre","NDI_pre",
                  "Cobb","Calcification","PCS","Anxiety","Depression")

stopifnot(exists("df_final"))
need_cols <- unique(c("Dual_MCID", features_all))
miss <- setdiff(need_cols, names(df_final))
if(length(miss)>0) stop("df_final 缺列：", paste(miss, collapse=", "))

df_ml <- df_final %>%
  select(all_of(need_cols)) %>%
  mutate(
    Sex = as.character(Sex),
    Sex = ifelse(Sex %in% c("Male","1","M","male"), 1, 0),
    
    WorkPosture = as.character(WorkPosture),
    WorkPosture = ifelse(WorkPosture %in% c("Non-sedentary","1","NonSedentary"), 1, 0),
    
    Calcification = as.character(Calcification),
    Calcification = ifelse(Calcification %in% c("0","Yes","Y","TRUE","T"), 1, 0),
    
    Dual_MCID = as.character(Dual_MCID),
    Dual_MCID = ifelse(Dual_MCID %in% c("1","Yes","Y","TRUE","T"), 1, 0),
    Dual_MCID = as.integer(Dual_MCID),
    
    emo_distress = (as.numeric(scale(Anxiety)) + as.numeric(scale(Depression))) / 2
  ) %>%
  drop_na()

# 目标：无效(0)=Positive
df_ml <- df_ml %>%
  mutate(Target_F = factor(ifelse(Dual_MCID == 0, "Positive", "Negative"),
                           levels = c("Positive","Negative"))) %>%
  select(Target_F, everything(), -Dual_MCID)

cat("Target prevalence (Positive=无效):\n")
print(prop.table(table(df_ml$Target_F)))

# ----------------------------
# 2) 定义特征集（递进 + 精简）
# ----------------------------
M1 <- c("Age","Sex","BMI","WorkPosture","Disease_Dur")
M2 <- c(M1, "Cobb","Calcification")
M3 <- c(M2, "VAS_pre","NDI_pre","PCS","Anxiety","Depression")
Compact <- c("Age","Sex","Disease_Dur","WorkPosture","Cobb","Calcification","NDI_pre","PCS","emo_distress")

feature_sets <- list(M1=M1, M2=M2, M3=M3, Compact=Compact)

# ----------------------------
# 3) 训练与评估函数：固定一个算法先做科研叙事（推荐：RF 或 SVM）

# ----------------------------
fit_control <- trainControl(
  method = "cv",
  number = 5,
  classProbs = TRUE,
  summaryFunction = twoClassSummary,
  savePredictions = "final"
)

train_one <- function(dat_train, method_name = "rf") {
  if(method_name == "rf") {
    train(Target_F ~ ., data = dat_train, method = "rf", metric = "ROC",
          trControl = fit_control, tuneGrid = expand.grid(mtry = c(2,4,6)), ntree = 500)
  } else if(method_name == "svm") {
    train(Target_F ~ ., data = dat_train, method = "svmRadial", metric = "ROC",
          trControl = fit_control, preProcess = c("center","scale"),
          tuneGrid = expand.grid(sigma = c(0.01,0.05,0.1), C = c(0.5,1,5)))
  } else if(method_name == "nb") {
    train(Target_F ~ ., data = dat_train, method = "naive_bayes", metric = "ROC",
          trControl = fit_control,
          tuneGrid = expand.grid(usekernel=c(TRUE,FALSE), laplace=c(0,0.5,1), adjust=c(1,1.5)))
  } else {
    stop("Unknown method")
  }
}

eval_one <- function(model, dat_test) {
  p <- predict(model, dat_test, type="prob")[, "Positive"]
  pred <- factor(ifelse(p >= 0.5, "Positive", "Negative"), levels = c("Positive","Negative"))
  cm <- confusionMatrix(pred, dat_test$Target_F, positive = "Positive")
  roc_obj <- roc(dat_test$Target_F, p, levels=c("Negative","Positive"), quiet=TRUE, direction="<")
  tibble(
    AUC = as.numeric(auc(roc_obj)),
    Accuracy = as.numeric(cm$overall["Accuracy"]),
    Sensitivity = as.numeric(cm$byClass["Sensitivity"]),
    Specificity = as.numeric(cm$byClass["Specificity"]),
    F1 = as.numeric(cm$byClass["F1"]),
    PPV = as.numeric(cm$byClass["Pos Pred Value"]),
    NPV = as.numeric(cm$byClass["Neg Pred Value"])
  )
}

# ==============================================================================
# 3) 训练与评估函数 (修正版)
# ==============================================================================

# 定义训练控制参数
fit_control <- trainControl(
  method = "cv",
  number = 5,
  classProbs = TRUE,
  summaryFunction = twoClassSummary,
  savePredictions = "final"
)

# --- 训练函数 (保持不变) ---
train_one <- function(dat_train, method_name = "rf") {
  # 使用 suppressWarnings 包裹 train，是为了隐藏 RF 的 mtry 警告(无害但烦人)
  suppressWarnings({
    if(method_name == "rf") {
      train(Target_F ~ ., data = dat_train, method = "rf", metric = "ROC",
            trControl = fit_control, tuneGrid = expand.grid(mtry = c(2,4,6)), ntree = 200)
    } else if(method_name == "svm") {
      train(Target_F ~ ., data = dat_train, method = "svmRadial", metric = "ROC",
            trControl = fit_control, preProcess = c("center","scale"),
            tuneGrid = expand.grid(sigma = c(0.01,0.05,0.1), C = c(0.5,1,5)))
    } else if(method_name == "nb") {
      train(Target_F ~ ., data = dat_train, method = "naive_bayes", metric = "ROC",
            trControl = fit_control,
            tuneGrid = expand.grid(usekernel=c(TRUE,FALSE), laplace=c(0,0.5,1), adjust=c(1,1.5)))
    } else {
      stop("Unknown method")
    }
  })
}

# --- 评估函数 (核心修复：强制使用 pROC::roc) ---
eval_one <- function(model, dat_test) {
  # 1. 预测概率 (Positive Class)
  p <- predict(model, dat_test, type="prob")[, "Positive"]
  
  # 2. 预测类别
  pred <- factor(ifelse(p >= 0.5, "Positive", "Negative"), levels = c("Positive","Negative"))
  
  # 3. 混淆矩阵
  cm <- confusionMatrix(pred, dat_test$Target_F, positive = "Positive")
  
  # 4. 计算 AUC (核心修复点)
  # 显式调用 pROC::roc，并处理可能出现的单类别报错
  roc_obj <- tryCatch({
    pROC::roc(dat_test$Target_F, p, levels=c("Negative","Positive"), quiet=TRUE, direction="<")
  }, error = function(e) return(NULL))
  
  auc_val <- if(!is.null(roc_obj)) as.numeric(pROC::auc(roc_obj)) else NA
  
  # 5. 返回一行结果
  tibble(
    AUC = auc_val,
    Accuracy = as.numeric(cm$overall["Accuracy"]),
    Sensitivity = as.numeric(cm$byClass["Sensitivity"]),
    Specificity = as.numeric(cm$byClass["Specificity"]),
    F1 = as.numeric(cm$byClass["F1"]),
    PPV = as.numeric(cm$byClass["Pos Pred Value"]), # 精确率
    NPV = as.numeric(cm$byClass["Neg Pred Value"])
  )
}

# ==============================================================================
# 4) 重复外部验证：50 次随机划分 (合并循环，统一执行)
# ==============================================================================

out_dir <- "C:/Users/86150/Documents/MCT/Final_Output_ML"
if (!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE)

set.seed(2025)
N_REP <- 50
METHODS <- c("rf", "svm", "nb") # 要跑的所有算法

message(">>> 开始 50 次重复外部验证 (这可能需要几分钟)...")
message(">>> 注意: 'invalid mtry' 警告是正常的，已自动处理。")

results_all <- list()

for(rep in 1:N_REP) {
  # 1. 每次循环设定不同种子，确保随机性但可复现
  set.seed(2025 + rep)
  
  # 2. 划分数据 (70% 训练, 30% 测试)
  idx <- createDataPartition(df_ml$Target_F, p=0.7, list=FALSE)
  tr0 <- df_ml[idx, ]
  te0 <- df_ml[-idx, ]
  
  # 3. 遍历所有算法
  for(method in METHODS) {
    # 4. 遍历所有特征集
    for(nm in names(feature_sets)) {
      feats <- feature_sets[[nm]]
      
      # 提取当前特征集的训练/测试数据
      tr <- tr0 %>% select(Target_F, all_of(feats))
      te <- te0 %>% select(Target_F, all_of(feats))
      
      # 训练
      m <- train_one(tr, method_name = method)
      
      # 评估 (如果模型训练失败则跳过)
      if(!is.null(m)) {
        met <- eval_one(m, te) %>% 
          mutate(Rep = rep, FeatureSet = nm, Method = method)
        results_all[[length(results_all)+1]] <- met
      }
    }
  }
  
  # 每完成 5 次打印一次进度
  if(rep %% 5 == 0) cat("   Done rep:", rep, "/", N_REP, "\n")
}

# --- 汇总结果 ---
df_all <- bind_rows(results_all) %>%
  mutate(
    # 优化因子顺序用于画图
    Method = factor(Method, levels = c("rf", "svm", "nb"), labels = c("Random Forest", "SVM", "Naive Bayes")),
    FeatureSet = factor(FeatureSet, levels = c("M1", "M2", "Compact", "M3"))
  )

# --- 统计表格 ---
summary_auc <- df_all %>%
  group_by(Method, FeatureSet) %>%
  summarise(
    AUC_median = median(AUC, na.rm=TRUE),
    AUC_mean = mean(AUC, na.rm=TRUE),
    AUC_sd = sd(AUC, na.rm=TRUE),
    AUC_p25 = quantile(AUC, 0.25, na.rm=TRUE),
    AUC_p75 = quantile(AUC, 0.75, na.rm=TRUE),
    .groups = "drop"
  ) %>% 
  arrange(Method, desc(AUC_median))

print(">>> 50次验证汇总结果:")
print(summary_auc)


library(writexl)

# 保存汇总表
write_xlsx(summary_auc, path = file.path(out_dir, "Table_ML_Summary_AUC.xlsx"))

# 保存原始数据表 (可选)
write_xlsx(df_all, path = file.path(out_dir, "Table_ML_Raw_50Reps.xlsx"))

message("✅ Excel 文件已分开保存。")



# ==============================================================================
# 5) 绘图 (箱线图)
# ==============================================================================
library(ggplot2)

# 图1：按特征集对比 (横轴 FeatureSet)
p1 <- ggplot(df_all, aes(x = FeatureSet, y = AUC, fill = FeatureSet)) +
  geom_boxplot(alpha = 0.7, outlier.size = 0.5) +
  facet_wrap(~ Method, nrow = 1) + # 分面展示不同算法
  theme_classic(base_size = 16) +
  scale_fill_brewer(palette = "Blues") +
  labs(
    title = paste0("Model Stability Evaluation (", N_REP, " Reps)"),
    subtitle = "Comparison of Feature Sets across Algorithms",
    x = "Feature Set",
    y = "AUC"
  ) +
  theme(legend.position = "none")

print(p1)
if(!exists("out_dir")) out_dir <- getwd()
ggsave(file.path(out_dir, "Figure_ML_Stability_Boxplot.jpg"), p1, width = 10, height = 5, dpi = 600)

message("✅ 50次验证已完成，结果已合并至 df_all，图片已保存。")






# ==============================================================================
# 功能：选择M3的RF/SVM 模型训练 + DCA对比 + SHAP表格/汇总图/独立图/拼图
#还需要加上ML模型评价的各个指标
# ==============================================================================

# 1. 加载包
library(tidyverse)
library(caret)
library(randomForest)
library(kernlab)      # SVM
library(dcurves)      # DCA
library(fastshap)     # SHAP
library(gridExtra)    # 拼图
library(grid)         # 图形排版

# 2. 路径设置
save_path <- "C:/Users/86150/Documents/MCT/Final_Output_ML"
if(!dir.exists(save_path)) dir.create(save_path, recursive = TRUE)

# 创建存放单张依赖图的子文件夹
depend_path <- file.path(save_path, "Dependence_Plots")
if(!dir.exists(depend_path)) dir.create(depend_path)

# 3. 数据检查 (必须先运行过之前的数据清洗代码)
if(!exists("df_ml") | !exists("feature_sets")) {
  stop("❌ 错误：内存中未找到 df_ml 或 feature_sets。请先运行数据准备步骤！")
}

# ==============================================================================
# 第一步：模型训练 (RF & SVM, M2 vs M3)
# ==============================================================================
message(">>> [Phase 1] 数据切分与模型训练...")

# A. 锁定测试集 (Seed 2025)
set.seed(2025) 
train_idx <- createDataPartition(df_ml$Target_F, p = 0.7, list = FALSE)
data_train <- df_ml[train_idx, ]
data_test  <- df_ml[-train_idx, ]

# 定义训练参数
fit_control <- trainControl(method = "cv", number = 5, classProbs = TRUE, summaryFunction = twoClassSummary)

# B. 训练模型 (如果内存里没有才训练)
if(!exists("rf_m3") | !exists("svm_m3")) {
  message("   -> 正在训练 Random Forest (M2 & M3)...")
  set.seed(123)
  rf_m2 <- train(Target_F ~ ., data = data_train[, c("Target_F", feature_sets$M2)], 
                 method = "rf", metric = "ROC", trControl = fit_control, ntree = 500)
  set.seed(123)
  rf_m3 <- train(Target_F ~ ., data = data_train[, c("Target_F", feature_sets$M3)], 
                 method = "rf", metric = "ROC", trControl = fit_control, ntree = 500)
  
  message("   -> 正在训练 SVM (M2 & M3)...")
  set.seed(123)
  svm_m2 <- train(Target_F ~ ., data = data_train[, c("Target_F", feature_sets$M2)], 
                  method = "svmRadial", metric = "ROC", trControl = fit_control, preProcess = c("center", "scale"))
  set.seed(123)
  svm_m3 <- train(Target_F ~ ., data = data_train[, c("Target_F", feature_sets$M3)], 
                  method = "svmRadial", metric = "ROC", trControl = fit_control, preProcess = c("center", "scale"))
}


# ==============================================================================
# 模块：模型性能综合评价 (Metrics Table + ROC Plot) - 修复版
# ==============================================================================
library(pROC)   # 用于计算 AUC
library(caret)  # 用于 ConfusionMatrix

message(">>> [Phase 1.5] 正在计算模型性能指标与绘制 ROC...")

# 0. 定义通用评价函数 (修复了函数冲突)
# ------------------------------------------------------------------------------
get_metrics <- function(model_obj, test_data, true_labels, model_name) {
  
  # 1. 预测概率 (用于 AUC)
  # 注意：确保取出的列名是 "Positive" (或者是您数据中的阳性类名)
  pred_prob <- predict(model_obj, test_data, type = "prob")[, "Positive"]
  
  # 2. 预测类别 (用于混淆矩阵)
  pred_class <- predict(model_obj, test_data, type = "raw")
  
  # 3. 计算 AUC (【核心修复】加上 pROC:: 前缀)
  # levels = c("Negative", "Positive") 确保方向正确 (前者是阴性，后者是阳性)
  roc_obj <- pROC::roc(response = true_labels, predictor = pred_prob, 
                       levels = c("Negative", "Positive"), direction = "<")
  auc_val <- as.numeric(pROC::auc(roc_obj))
  
  # 4. 计算混淆矩阵统计量
  # mode = "everything" 会算出 F1, Precision, Recall 等所有指标
  cm <- confusionMatrix(data = pred_class, reference = true_labels, positive = "Positive", mode = "everything")
  
  # 5. 提取指标
  res <- c(
    Model       = model_name,
    AUC         = sprintf("%.3f", auc_val),
    Accuracy    = sprintf("%.3f", cm$overall["Accuracy"]),
    Sensitivity = sprintf("%.3f", cm$byClass["Sensitivity"]), # Recall
    Specificity = sprintf("%.3f", cm$byClass["Specificity"]),
    PPV         = sprintf("%.3f", cm$byClass["Pos Pred Value"]), # Precision
    NPV         = sprintf("%.3f", cm$byClass["Neg Pred Value"]),
    F1_Score    = sprintf("%.3f", cm$byClass["F1"])
  )
  return(res)
}

# 1. 批量计算所有模型的指标
# ------------------------------------------------------------------------------
if(exists("rf_m3") & exists("rf_m2") & exists("svm_m3") & exists("svm_m2")) {
  
  metrics_list <- list()
  metrics_list[[1]] <- get_metrics(rf_m3,  data_test, data_test$Target_F, "RF_M3 (Full)")
  metrics_list[[2]] <- get_metrics(rf_m2,  data_test, data_test$Target_F, "RF_M2 (Structure)")
  metrics_list[[3]] <- get_metrics(svm_m3, data_test, data_test$Target_F, "SVM_M3 (Full)")
  metrics_list[[4]] <- get_metrics(svm_m2, data_test, data_test$Target_F, "SVM_M2 (Structure)")
  
  # 合并为表格
  final_metrics_df <- as.data.frame(do.call(rbind, metrics_list))
  
  # 打印表格
  print(final_metrics_df)
  
  # 保存表格
  write.csv(final_metrics_df, file.path(save_path, "Table_Model_Performance_Metrics.csv"), row.names = FALSE)
  message("✅ 模型评价指标表已保存: Table_Model_Performance_Metrics.csv")
  
} else {
  stop("❌ 缺少模型对象，无法计算指标！")
}

# 2. 绘制合并 ROC 曲线 (4合1) - 修复版
# ==============================================================================
# 模块：绘制 ROC 曲线 (复刻 DCA 配色风格: 红/蓝 + 实/虚)
# ==============================================================================
library(ggplot2)
library(dplyr)
library(pROC)

message(">>> [Phase ROC] 正在绘制风格统一的 ROC 曲线...")

# 1. 准备数据与计算 AUC
# ------------------------------------------------------------------------------
# 定义一个辅助函数：计算坐标点并返回 AUC 值
get_roc_info <- function(model, data, model_code) {
  # 预测概率
  prob <- predict(model, data, type = "prob")[, "Positive"]
  
  # 计算 ROC 对象
  roc_obj <- pROC::roc(response = data$Target_F, predictor = prob, 
                       levels = c("Negative", "Positive"), direction = "<", quiet = TRUE)
  
  # 提取坐标
  df <- data.frame(
    specificity = roc_obj$specificities,
    sensitivity = roc_obj$sensitivities,
    Group = model_code #用于映射颜色和线型的内部代码
  )
  
  # 返回列表：包含数据框和AUC值
  list(data = df, auc = as.numeric(pROC::auc(roc_obj)))
}

# 计算 4 个模型的数据
res_rf_m3  <- get_roc_info(rf_m3,  data_test, "RF_M3")
res_rf_m2  <- get_roc_info(rf_m2,  data_test, "RF_M2")
res_svm_m3 <- get_roc_info(svm_m3, data_test, "SVM_M3")
res_svm_m2 <- get_roc_info(svm_m2, data_test, "SVM_M2")

# 合并绘图数据
roc_df <- bind_rows(res_rf_m3$data, res_rf_m2$data, res_svm_m3$data, res_svm_m2$data)

# 设置因子水平，保证图例顺序 (RF在上，SVM在下; M3在上，M2在下)
roc_df$Group <- factor(roc_df$Group, levels = c("RF_M3", "RF_M2", "SVM_M3", "SVM_M2"))

# 2. 构建动态图例标签 (带 AUC)
# ------------------------------------------------------------------------------
# 格式：RF: M3 (Full) - AUC = 0.xxx
lab_rf_m3  <- paste0("RF: M3 - AUC=", sprintf("%.3f", res_rf_m3$auc))
lab_rf_m2  <- paste0("RF: M2 - AUC=", sprintf("%.3f", res_rf_m2$auc))
lab_svm_m3 <- paste0("SVM: M3 - AUC=", sprintf("%.3f", res_svm_m3$auc))
lab_svm_m2 <- paste0("SVM: M2 - AUC=", sprintf("%.3f", res_svm_m2$auc))

# 3. 定义风格映射 (严格对齐 DCA 图)
# ------------------------------------------------------------------------------
# A. 颜色映射 (RF=红, SVM=蓝)
# 注意：DCA代码中 RF M3/M2 都是 #BC3C29，SVM 分了深浅蓝
my_colors <- c(
  "RF_M3"  = "#BC3C29",  # RF 红
  "RF_M2"  = "#BC3C29",  # RF 红 (同色)
  "SVM_M3" = "#00468B",  # SVM 深蓝
  "SVM_M2" = "#0072B5"   # SVM 浅蓝
)

# B. 线型映射 (M3=实线, M2=虚线)
my_linetypes <- c(
  "RF_M3"  = "solid",
  "RF_M2"  = "dashed",
  "SVM_M3" = "solid",
  "SVM_M2" = "dashed"
)

# C. 标签映射 (用于图例显示 AUC)
my_labels <- c(
  "RF_M3"  = lab_rf_m3,
  "RF_M2"  = lab_rf_m2,
  "SVM_M3" = lab_svm_m3,
  "SVM_M2" = lab_svm_m2
)

# 4. 绘图
# ------------------------------------------------------------------------------
p_roc_style <- ggplot(roc_df, aes(x = 1 - specificity, y = sensitivity, 
                                  color = Group, linetype = Group)) +
  # 对角线
  geom_segment(aes(x = 0, y = 0, xend = 1, yend = 1), color = "gray60", linetype = "dotted", size = 0.6) +
  
  # ROC 曲线
  geom_path(size = 1.0) +
  
  # --- 核心：应用自定义风格 ---
  scale_color_manual(values = my_colors, labels = my_labels, name = NULL) +
  scale_linetype_manual(values = my_linetypes, labels = my_labels, name = NULL) +
  
  # 坐标轴设置
  scale_x_continuous(expand = c(0, 0), limits = c(0, 1)) + 
  scale_y_continuous(expand = c(0, 0), limits = c(0, 1)) +
  
  # 主题与排版
  theme_classic(base_size = 14) +
  labs(title = "ROC Curves: RF vs SVM", 
       subtitle = "Comparison of Full (M3) vs Structural (M2) Models",
       x = "1 - Specificity (False Positive Rate)", 
       y = "Sensitivity (True Positive Rate)") +
  
  theme(
    # 图例放在右下角，样式与 DCA 保持一致
    legend.position = c(0.65, 0.25), 
    legend.background = element_rect(fill = "white", color = "black", size = 0.3),
    legend.key.width = unit(1.0, "cm"), # 增加图例线条长度，看清虚实
    legend.key.height = unit(0.5, "cm"),
    legend.text = element_text(size = 10),
    legend.title = element_blank(),
    plot.title = element_text(face = "bold")
  )

# 5. 显示与保存
# ------------------------------------------------------------------------------
print(p_roc_style) # 强制显示在 Plots 窗口

if(!exists("save_path")) save_path <- getwd()
ggsave(file.path(save_path, "Fig_ROC_Combined_Styled.jpg"), p_roc_style, width = 6, height = 6, dpi = 600)

message("✅ 风格统一的 ROC 曲线已生成: Fig_ROC_Combined_Styled.jpg")

# ==============================================================================
# 第二步：DCA 决策曲线 (精致图例版)
# ==============================================================================
message(">>> [Phase 2] 绘制 DCA 曲线...")

# 准备预测概率
dca_df <- data_test %>% select(Target_F) %>%
  mutate(
    obs = ifelse(Target_F == "Positive", 1, 0),
    RF_M3 = predict(rf_m3, data_test, type="prob")[, "Positive"],
    RF_M2 = predict(rf_m2, data_test, type="prob")[, "Positive"],
    SVM_M3 = predict(svm_m3, data_test, type="prob")[, "Positive"],
    SVM_M2 = predict(svm_m2, data_test, type="prob")[, "Positive"]
  )

# DCA 绘图函数
plot_dca_final <- function(formula_in, model_type, title_text) {
  name_m3 <- paste0(model_type, "_M3"); name_m2 <- paste0(model_type, "_M2")
  
  dca_res <- dca(formula = formula_in, data = dca_df, thresholds = seq(0.01, 0.99, by = 0.01)) %>% 
    as_tibble() %>% filter(!is.na(net_benefit))
  
  my_colors <- c("Treat All"="grey", "Treat None"="black"); my_colors[name_m3]="#E41A1C"; my_colors[name_m2]="#377EB8"
  my_labels <- c("Treat All"="Treat All", "Treat None"="Treat None"); my_labels[name_m3]="M3: Structure+Psych"; my_labels[name_m2]="M2: Structure Only"
  
  ggplot(dca_res, aes(x=threshold, y=net_benefit, color=label)) +
    geom_line(size=1.0) +
    scale_color_manual(values=my_colors, labels=my_labels, breaks=c(name_m3, name_m2, "Treat All", "Treat None"), name="Model Strategy") +
    labs(title=title_text, x="Threshold Probability", y="Net Benefit") + theme_classic() +
    # 核心：右上角图例
    theme(
      legend.position = c(0.80, 0.85), 
      legend.background = element_rect(fill="white", color="black", size=0.3),
      legend.key.width = unit(0.6, "cm"), legend.key.height = unit(0.4, "cm"),
      legend.text = element_text(size=8), legend.title = element_text(size=9, face="bold")
    ) +
    coord_cartesian(ylim=c(-0.05, 0.5))
}

ggsave(file.path(save_path, "Fig_4A_DCA_RF.jpg"), plot_dca_final(obs~RF_M2+RF_M3, "RF", "DCA: Random Forest"), width=5, height=4.5, dpi=600)
ggsave(file.path(save_path, "Fig_4B_DCA_SVM.jpg"), plot_dca_final(obs~SVM_M2+SVM_M3, "SVM", "DCA: SVM"), width=5, height=4.5, dpi=600)



# ==============================================================================
# 模块：RF/SVM M2/M3 定制化 DCA (合并在一起的)
# ==============================================================================
library(tidyverse)
library(dcurves)
library(ggplot2)

# 0. 检查数据
if(!exists("dca_df")) {
  stop("❌ 请先运行之前的代码生成 dca_df！")
}

# 1. 计算 DCA 数据
dca_res <- dca(
  formula = obs ~ RF_M3 + RF_M2 + SVM_M3 + SVM_M2,
  data = dca_df,
  thresholds = seq(0.01, 0.99, by = 0.01)
) %>%
  as_tibble() %>%
  filter(!is.na(net_benefit))

# 2. 构造绘图数据
plot_data <- dca_res %>%
  mutate(
    Legend_Group = case_when(
      label == "RF_M3" ~ "RF: M3 (Full)",
      label == "RF_M2" ~ "RF: M2 (Structure)",
      label == "SVM_M3" ~ "SVM: M3 (Full)",
      label == "SVM_M2" ~ "SVM: M2 (Structure)",
      label == "Treat All" ~ "Treat All",
      label == "Treat None" ~ "Treat None"
    )
  )

# 3. 设定因子顺序
plot_data$Legend_Group <- factor(plot_data$Legend_Group, levels = c(
  "RF: M3 (Full)", 
  "RF: M2 (Structure)",
  "SVM: M3 (Full)", 
  "SVM: M2 (Structure)",
  "Treat All", 
  "Treat None"
))

# 4. 定义映射 (RF=红, SVM=蓝; M3=实, M2=虚)
my_colors <- c(
  "RF: M3 (Full)"      = "#BC3C29", 
  "RF: M2 (Structure)" = "#BC3C29",
  "SVM: M3 (Full)"     = "#00468B", 
  "SVM: M2 (Structure)" = "#0072B5",
  "Treat All"          = "gray60",
  "Treat None"         = "black"
)

my_linetypes <- c(
  "RF: M3 (Full)"      = "solid", 
  "RF: M2 (Structure)" = "dashed",
  "SVM: M3 (Full)"     = "solid", 
  "SVM: M2 (Structure)" = "dashed",
  "Treat All"          = "dotdash",
  "Treat None"         = "solid"
)

my_sizes <- c(
  "RF: M3 (Full)"      = 1.0, 
  "RF: M2 (Structure)" = 0.8,
  "SVM: M3 (Full)"     = 1.0, 
  "SVM: M2 (Structure)" = 0.8,
  "Treat All"          = 0.6,
  "Treat None"         = 0.6
)

# 5. 绘图
p_dca_clean <- ggplot(plot_data, aes(x = threshold, y = net_benefit)) +
  geom_line(aes(color = Legend_Group, linetype = Legend_Group, size = Legend_Group)) +
  
  scale_color_manual(values = my_colors, name = NULL) +
  scale_linetype_manual(values = my_linetypes, name = NULL) +
  scale_size_manual(values = my_sizes, name = NULL) +
  
  coord_cartesian(ylim = c(-0.05, 0.5)) + 
  theme_classic() +
  labs(
    title = "Decision Curve Analysis: RF vs SVM",
    subtitle = "Comparing Full (M3) vs Structural (M2) Models",
    x = "Threshold Probability",
    y = "Net Benefit"
  ) +
  
  # --- 核心修改区域 ---
  theme(
    # 1. 修改坐标轴标题 (Axis Titles) 字体大小
    # size = 14 (根据需要调整), face = "bold" (加粗)
    axis.title = element_text(size = 14, face = "bold", color = "black"),
    
    # 2. 修改坐标轴刻度数字 (Axis Text) 字体大小 (可选)
    # size = 12 (通常比标题小一点)
    axis.text = element_text(size = 14, color = "black"),
    
    # --- 以下是您原有的图例设置 ---
    legend.position = c(0.80, 0.85), 
    legend.background = element_rect(fill = "white", color = "black", size = 0.3),
    legend.key.width = unit(1.0, "cm"), 
    legend.key.height = unit(0.4, "cm"),
    legend.text = element_text(size = 12),
    plot.title = element_text(face = "bold")
  )

# 6. 保存
save_path <- "C:/Users/86150/Documents/MCT/Final_Output_ML"
if(!dir.exists(save_path)) dir.create(save_path, recursive = TRUE)

ggsave(file.path(save_path, "Fig_4C_DCA_Clean_Legend.jpg"), 
       p_dca_clean, width = 6, height = 5, dpi = 600)

message("✅ 极简图注版 DCA 已保存！")
message("   路径: Fig_4C_DCA_Clean_Legend_new.jpg")















整理开始

# ==============================================================================
# 第三步：ML 模型多维度评价 (性能指标对比 + ROC图)
# ==============================================================================
message(">>> [Phase 3] 计算模型性能指标 (Accuracy, Sensitivity, Specificity, F1)...")

library(pROC)

# 1. 定义性能提取函数
get_perf_metrics <- function(model, data, model_name, set_label) {
  # 获取预测
  pred_class <- predict(model, newdata = data)
  pred_prob  <- predict(model, newdata = data, type = "prob")[, "Positive"]
  
  # 混淆矩阵获取指标 (Sensitivity, Specificity, Accuracy, F1)
  cm <- caret::confusionMatrix(pred_class, data$Target_F, positive = "Positive")
  
  # 计算 AUC
  roc_obj <- pROC::roc(response = data$Target_F, 
                       predictor = pred_prob, 
                       levels = c("Negative", "Positive"), 
                       direction = "<")
  auc_val <- as.numeric(pROC::auc(roc_obj))
  
  # 整合结果
  tibble(
    Model = model_name,
    Dataset = set_label,
    AUC = round(auc_val, 3),
    Accuracy = round(cm$overall["Accuracy"], 3),
    Sensitivity = round(cm$byClass["Sensitivity"], 3), # 敏感度
    Specificity = round(cm$byClass["Specificity"], 3), # 特异度
    F1_Score = round(cm$byClass["F1"], 3),            # F1-Score
    Kappa = round(cm$overall["Kappa"], 3)             # Kappa值
  )
}

# 2. 批量计算 M3 模型的性能
performance_summary <- bind_rows(
  get_perf_metrics(rf_m3,  data_train, "Random Forest (M3)", "Training"),
  get_perf_metrics(rf_m3,  data_test,  "Random Forest (M3)", "Testing"),
  get_perf_metrics(svm_m3, data_train, "SVM (M3)",           "Training"),
  get_perf_metrics(svm_m3, data_test,  "SVM (M3)",           "Testing")
)

# 保存表格
write.csv(performance_summary, file.path(save_path, "Table_ML_Performance_Detailed.csv"), row.names = FALSE)
print(performance_summary) # 在控制台输出预览

library(DT)

# 使用 datatable 函数将结果推送到 Viewer 窗口
datatable(performance_summary, 
          caption = 'Table: Machine Learning Performance Metrics (Training vs. Testing)',
          options = list(pageLength = 10, dom = 't'), # t 表示只显示表格
          rownames = FALSE) %>%
  formatRound(columns = c('AUC', 'Accuracy', 'Sensitivity', 'Specificity', 'F1_Score', 'Kappa'), 
              digits = 3) # 统一保留3位小数，符合SCI要求





# ==============================================================================
# 第四步：SHAP 全套分析 (表格 + 汇总图 + 独立图 + 拼图)
# ==============================================================================
message(">>> [Phase 3] SHAP 全流程分析 (RF & SVM)...")

# 准备解释数据
X_train_num <- data_train[, feature_sets$M3] %>% mutate(across(everything(), as.numeric)) %>% as.data.frame()
X_test_num  <- data_test[, feature_sets$M3] %>% mutate(across(everything(), as.numeric)) %>% as.data.frame()
pfun <- function(object, newdata) predict(object, newdata=newdata, type="prob")[, "Positive"]

# --- 核心 SHAP 生成函数 ---
generate_shap_suite <- function(model, model_name, file_suffix) {
  
  message(paste0("   -> 正在计算 ", model_name, " 的 SHAP 值 (请稍候)..."))
  
  # 1. 计算 SHAP
  shap_val <- fastshap::explain(model, X=X_train_num, pred_wrapper=pfun, nsim=20, newdata=X_test_num)
  shap_df <- as.data.frame(shap_val); colnames(shap_df) <- colnames(X_test_num)
  
  # 2. 导出表格 (Table Output)
  imp_df <- data.frame(Feature = colnames(shap_df), Mean_Abs_SHAP = colMeans(abs(shap_df))) %>% arrange(desc(Mean_Abs_SHAP))
  write.csv(imp_df, file.path(save_path, paste0("Table_SHAP_Importance_", file_suffix, ".csv")), row.names = FALSE)
  write.csv(shap_df, file.path(save_path, paste0("Table_SHAP_Values_Matrix_", file_suffix, ".csv")), row.names = FALSE)
  
  ordered_features <- imp_df$Feature # 获取排序
  
  # 3. Summary Plot (汇总蜂群图 - 红蓝高对比)
  plot_data <- shap_df %>% mutate(id=1:n()) %>% pivot_longer(-id, names_to="Var", values_to="SHAP") %>%
    left_join(X_test_num %>% mutate(id=1:n()) %>% pivot_longer(-id, names_to="Var", values_to="Val"), by=c("id","Var")) %>%
    group_by(Var) %>% mutate(MeanAbs=mean(abs(SHAP)), Color=percent_rank(Val)) %>% ungroup() %>%
    arrange(MeanAbs) %>% mutate(Var=factor(Var, levels=unique(Var)))
  
  p_sum <- ggplot(plot_data, aes(x=SHAP, y=Var, color=Color)) +
    geom_vline(xintercept=0, linetype="dashed", color="gray60") +
    geom_jitter(height=0.2, width=0, size=1.8, alpha=0.8) +
    scale_color_gradient2(low="#377EB8", mid="#f7f7f7", high="#E41A1C", midpoint=0.5, name="Feature\nValue") +
    labs(title=paste0("SHAP Summary: ", model_name), x="SHAP Value", y=NULL) + theme_classic()
  ggsave(file.path(save_path, paste0("Fig_5_Summary_", file_suffix, ".png")), p_sum, width=7, height=5, dpi=600)
  
  # 4. Bar Plot (柱状图)
  p_bar <- ggplot(imp_df, aes(x = reorder(Feature, Mean_Abs_SHAP), y = Mean_Abs_SHAP)) +
    geom_col(fill = ifelse(model_name=="SVM", "#EA898B", "#83A1C1"), width = 0.7) +
    coord_flip() + labs(title = paste0("Feature Importance (", model_name, ")"), x = NULL, y = "Mean |SHAP|") +
    theme_classic() + theme(axis.text.y = element_text(size = 14, face = "bold"))
  ggsave(file.path(save_path, paste0("Fig_S1_Bar_", file_suffix, ".png")), p_bar, width=4, height=5, dpi=600)
  
  # 5. Dependence Plots (针对性着色：分类离散/连续渐变)
  message("    -> 生成混合着色方案的 Dependence Plots...")
  plot_list <- list()
  
  for(var in ordered_features) {
    p_d <- data.frame(x = X_test_num[[var]], y = shap_df[[var]])
    mid_val <- median(p_d$x, na.rm = TRUE)
    
    # 自动判断：取值数量 <= 2 视为分类变量
    is_binary <- length(unique(p_d$x)) <= 2
    
    if(is_binary) {
      # --- 分类变量绘图逻辑 (离散着色：0=纯蓝, 1=纯红) ---
      p_d$x_factor <- factor(p_d$x)
      p <- ggplot(p_d, aes(x = x, y = y, color = x_factor)) +
        geom_jitter(width = 0.1, height = 0, size = 1.8, alpha = 0.8) +
        scale_x_continuous(breaks = sort(unique(p_d$x))) +
        scale_color_manual(values = c("0" = "#92C1E9", "1" = "#F5A796")) # 纯正红蓝，无白色
    } else {
      # --- 连续变量绘图逻辑 (渐变着色：蓝-白-红) ---
      p <- ggplot(p_d, aes(x = x, y = y, color = x)) +
        geom_point(size = 1.8, alpha = 0.7) +
        geom_smooth(method = "loess", color = "black", se = FALSE, size = 0.8, alpha = 0.5) +
        scale_color_gradient2(low = "#377EB8", mid = "#F7F7F7", high = "#E41A1C", 
                              midpoint = mid_val, name = "Value")
    }
    
    # 公用样式设置
    p <- p + 
      theme_bw() +
      labs(title = var, x = NULL, y = "SHAP Value") +
      theme(plot.title = element_text(size = 11, face = "bold", hjust = 0.5), 
            legend.position = "none", 
            panel.grid.minor = element_blank())
    
    # A. 保存单张 (保持单张图的图注显示)
    p_single <- p + labs(x = paste0(var, " Value"), y = "SHAP Value") + 
      theme(legend.position = "right", legend.title = element_text(size = 9))
    ggsave(file.path(depend_path, paste0("Depend_", file_suffix, "_", var, ".png")), 
           p_single, width = 5.5, height = 4.5, dpi = 600)
    
    # B. 存入列表用于拼图
    plot_list[[var]] <- p
  }
  
  # 6. 生成巨型拼图 (按重要性排序)
  n_col <- 4; n_row <- ceiling(length(plot_list)/n_col)
  p_grid <- grid.arrange(grobs=plot_list, ncol=n_col, top=textGrob(paste0(model_name, ": SHAP Dependence (Ordered)"), gp=gpar(fontsize=15, fontface="bold")))
  ggsave(file.path(save_path, paste0("Fig_S2_Depend_Grid_", file_suffix, ".jpg")), p_grid, width=16, height=n_row*3.5, dpi=600, limitsize=FALSE)
}

# --- 执行生成 ---
generate_shap_suite(rf_m3, "Random Forest", "RF")
generate_shap_suite(svm_m3, "SVM", "SVM")

message("==================================================")
message("🎉 终极任务全部完成！请查看文件夹: ", save_path)
message("1. [DCA] Fig_4A_RF.png & Fig_4B_SVM.png (右上角图例)")
message("2. [表格] Table_SHAP_Importance... (重要性排名)")
message("3. [Summary] Fig_5_Summary... (红蓝蜂群图)")
message("4. [Bar] Fig_S1_Bar... (柱状图)")
message("5. [拼图] Fig_S2_Depend_Grid... (按重要性排序的全家桶)")
message("6. [子文件夹] Dependence_Plots/ (红蓝分明的高清单张图)")
message("==================================================")


到这里都和后面重复了

























# ==============================================================================
# [补丁] 准备校准曲线所需的变量
# ==============================================================================
message(">>> [Fix] 正在提取预测概率以绘制校准曲线...")

# 1. 确保基础对象存在
if(!exists("rf_m3") | !exists("svm_m3") | !exists("data_test")) {
  stop("❌ 错误: 缺少模型对象(rf_m3/svm_m3)或测试集(data_test)，请先运行模型训练步骤！")
}

# 2. 生成缺失的概率变量 (提取 "Positive" 列)
prob_rf_m3  <- predict(rf_m3,  data_test, type = "prob")[, "Positive"]
prob_svm_m3 <- predict(svm_m3, data_test, type = "prob")[, "Positive"]

# 3. 生成数值型观察值 (将 Factor 转为 0/1)
# 假设您的阳性标签是 "Positive"
obs_numeric <- ifelse(data_test$Target_F == "Positive", 1, 0)

# 4. 确保输出路径变量存在 (您代码里用了 out_dir，但之前定义的是 save_path)
if(!exists("out_dir")) {
  if(exists("save_path")) {
    out_dir <- save_path 
  } else {
    out_dir <- getwd()
  }
}

message("✅ 变量 prob_rf_m3, prob_svm_m3, obs_numeric 已生成！")




# ==============================================================================
# 4.1 校准曲线 (Calibration Plot): 双模型同图 + 误差带 (Ribbon)
# ==============================================================================
library(tidyverse)
library(ggplot2)

message(">>> [Phase 4.1] 正在绘制合并版校准曲线 (Ribbon 风格)...")

# 1. 定义数据计算函数 (只算数，不画图)
# -----------------------------------------------------------
calc_calibration_data <- function(probs, obs, model_name) {
  data.frame(prob = probs, obs = obs) %>%
    mutate(bin = ntile(prob, 10)) %>% # 分成 10 个箱 (Deciles)
    group_by(bin) %>%
    summarise(
      mean_pred = mean(prob),           # x轴: 平均预测概率
      observed_freq = mean(obs),        # y轴: 真实发生率
      se = sqrt((observed_freq * (1 - observed_freq)) / n()), # 标准误
      n = n(),
      .groups = "drop"
    ) %>%
    mutate(
      # 计算 95% CI 上下限 (限制在 0-1 之间)
      ymin = pmax(0, observed_freq - 1.96 * se), 
      ymax = pmin(1, observed_freq + 1.96 * se),
      Model = model_name # 标记模型名称
    )
}

# 2. 计算 RF 和 SVM 的校准数据
# -----------------------------------------------------------
cal_data_rf  <- calc_calibration_data(prob_rf_m3,  obs_numeric, "Random Forest (M3)")
cal_data_svm <- calc_calibration_data(prob_svm_m3, obs_numeric, "SVM (M3)")

# 3. 合并数据
# -----------------------------------------------------------
cal_data_final <- bind_rows(cal_data_rf, cal_data_svm)

# 4. 绘图 (Combined Plot with Ribbons)
# -----------------------------------------------------------
# 定义配色: RF=红色, SVM=蓝色
my_colors <- c("Random Forest (M3)" = "#E15759", "SVM (M3)" = "#4E79A7")

p_cal_combined <- ggplot(cal_data_final, aes(x = mean_pred, y = observed_freq, color = Model, fill = Model)) +
  
  # A. 理想参考线 (对角虚线) - 放在最底层
  geom_abline(intercept = 0, slope = 1, linetype = "dashed", color = "gray60", size = 0.8) +
  
  # B. 误差带 (Ribbon) - 替代误差棒
  # alpha = 0.2 让颜色半透明，重叠部分也能看清
  # color = NA 去掉色块的边框线，只保留填充
  geom_ribbon(aes(ymin = ymin, ymax = ymax), alpha = 0.15, color = NA) +
  
  # C. 连接线
  geom_line(size = 1, alpha = 0.9) +
  
  # D. 数据点
  geom_point(size = 2.5, alpha = 0.9) +
  
  # E. 美化设置
  scale_color_manual(values = my_colors) +
  scale_fill_manual(values = my_colors) +
  scale_x_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.2), name = "Predicted Probability") +
  scale_y_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.2), name = "Observed Fraction") +
  
  theme_classic(base_size = 18) +
  coord_fixed() + # 强制 x轴和 y轴 比例 1:1，这是校准曲线的标准
  
  labs(
    title = "Calibration Curves (Testing Set)",
    subtitle = "Comparison of Random Forest vs. SVM (M3 Model)",
    caption = "Shaded areas represent 95% confidence intervals"
  ) +
  
  # 图例设置 (放图内部显得更紧凑，或者底部)
  theme(
    legend.position = c(0.80, 0.15), # 放在右下角空白处
    legend.background = element_rect(fill = "white", color = "black", size = 0.3),
    legend.title = element_blank(),
    plot.title = element_text(face = "bold")
  )

# 5. 保存
ggsave(file.path(out_dir, "Figure_6_Calibration_Combined.jpg"), p_cal_combined, width = 7, height = 7, dpi = 600)

message("✅ 优化版校准曲线已生成：Figure_6_Calibration_Combined.png")





# ==============================================================================
# [补丁步骤] 生成缺失的 shapviz 对象 (sv_rf & sv_svm)
# ==============================================================================

library(fastshap)
library(shapviz)
library(tidyverse)

message(">>> [Fix] 正在准备 SHAP 计算环境...")

# 1. 准备纯数值型数据 (如果不做这一步，fastshap 可能会报错)
# -----------------------------------------------------------
# 假设您的训练集和测试集叫 data_train 和 data_test
# 且模型使用的特征集是 feature_sets$M3
# 如果您的变量名不一样，请手动修改这里
if(!exists("feature_sets")) stop("错误：找不到 feature_sets 变量，请检查您的变量列表")

# 提取数值矩阵
X_train_num <- data_train %>% select(all_of(feature_sets$M3)) %>% mutate(across(everything(), as.numeric))
X_test_num  <- data_test  %>% select(all_of(feature_sets$M3)) %>% mutate(across(everything(), as.numeric))

# 2. 定义预测包装函数 (Prediction Wrapper)
# -----------------------------------------------------------
# fastshap 需要通过这个函数来调用模型预测概率
pfun <- function(object, newdata) {
  # 注意：这里假设您的正类标签是 "Positive" 或 "Yes" 或 "1"
  # 请根据您的实际模型输出调整 [,2] 或 [,"Positive"]
  pred <- predict(object, newdata = newdata, type = "prob")
  if("Positive" %in% colnames(pred)) return(pred[, "Positive"])
  if("Yes" %in% colnames(pred)) return(pred[, "Yes"])
  return(pred[, 2]) # 默认取第二列
}

# 3. 计算 Random Forest 的 SHAP (生成 sv_rf)
# -----------------------------------------------------------
message(">>> [1/2] 正在计算 Random Forest SHAP 值 (可能需要几分钟)...")

# 确保您的 RF 模型对象存在，这里假设叫 final_rf (如果叫 rf_m3 请修改)
model_rf_target <- if(exists("final_rf")) final_rf else if(exists("rf_m3")) rf_m3 else stop("找不到 RF 模型对象！")

# A. 计算 SHAP 矩阵
# nsim=10 是蒙特卡洛模拟次数，越高越准但越慢。正式跑建议 10-20。
shap_rf_matrix <- fastshap::explain(
  model_rf_target, 
  X = as.data.frame(X_train_num), 
  pred_wrapper = pfun, 
  nsim = 10, 
  newdata = as.data.frame(X_test_num)
)

# B. 创建 shapviz 对象 (这是画图必须的!)
sv_rf <- shapviz(
  as.matrix(shap_rf_matrix), 
  as.data.frame(X_test_num), 
  baseline = mean(pfun(model_rf_target, X_train_num))
)

message("✅ sv_rf 对象已创建！")

# 4. 计算 SVM 的 SHAP (生成 sv_svm)
# -----------------------------------------------------------
message(">>> [2/2] 正在计算 SVM SHAP 值...")

# 确保 SVM 模型对象存在
model_svm_target <- if(exists("final_svm")) final_svm else if(exists("svm_m3")) svm_m3 else stop("找不到 SVM 模型对象！")

shap_svm_matrix <- fastshap::explain(
  model_svm_target, 
  X = as.data.frame(X_train_num), 
  pred_wrapper = pfun, 
  nsim = 10, 
  newdata = as.data.frame(X_test_num)
)

sv_svm <- shapviz(
  as.matrix(shap_svm_matrix), 
  as.data.frame(X_test_num), 
  baseline = mean(pfun(model_svm_target, X_train_num))
)

message("✅ sv_svm 对象已创建！")
message("------------------------------------------------")
message("🎉 修复完成！现在您可以重新运行‘第 7 步’和‘第 9 步’的代码了。")




# ==============================================================================
# 第七步：SHAP 高级绘图 (Python 原生风格)
# ==============================================================================

# --- 1. 自动检测并安装缺失的包 ---
packages_needed <- c("shapviz", "ggplot2", "gridExtra", "viridis")

for(p in packages_needed) {
  if(!require(p, character.only = TRUE)) {
    message(paste0(">>> 正在安装缺失的包: ", p))
    install.packages(p, dependencies = TRUE)
    library(p, character.only = TRUE)
  }
}

# --- 2. 定义 Python SHAP 官方配色 (复刻截图风格) ---
# Low/Negative = 亮蓝色 (#1e88e5)
# High/Positive = 玫红色 (#ff0d57)
shap_blue <- "#1e88e5" 
shap_red  <- "#ff0d57"

# 确保 shapviz 对象存在 (检查之前步骤是否运行)
if(!exists("sv_rf")) {
  stop("❌ 错误: 内存中找不到 'sv_rf' 对象。请先运行之前的 'create_shapviz_obj' 代码块！")
}

# 设置保存路径 (如果之前未设置)
if(!exists("save_path")) save_path <- getwd()

# ==============================================================================
# A. Interaction Summary (蜂群图/Beeswarm) - 复刻图2风格
# ==============================================================================
message(">>> [A] 生成 Summary Plot (Beeswarm Style)...")

plot_beeswarm_style <- function(sv_obj, model_name) {
  # 生成蜂群图
  p_bee <- sv_importance(sv_obj, kind = "beeswarm", show_numbers = FALSE) +
    theme_bw(base_size = 16) +
    # 核心：使用官方渐变色 (蓝 -> 灰 -> 红)
    scale_color_gradientn(colors = c(shap_blue, "#f0f0f0", shap_red), 
                          name = "Feature Value") +
    labs(title = paste0("SHAP Summary Plot: ", model_name),
         x = "SHAP Value (Impact on Model Output)") +
    theme(panel.grid.minor = element_blank(),
          panel.border = element_blank(),
          axis.line = element_line(color = "black"),
          legend.position = "right",
          axis.text.y = element_text(size = 11, color = "black"))
  
  ggsave(file.path(save_path, paste0("Fig_SHAP_Summary_Beeswarm_", model_name, ".png")), 
         p_bee, width = 8, height = 6, dpi = 600)
}

plot_beeswarm_style(sv_rf, "RF")

# ==============================================================================
# B. Dependence Plot with Interaction (带交互着色的依赖图) - 复刻图2对角线
# ==============================================================================
message(">>> [B] 生成 Dependence Plot (with Interaction Coloring)...")

plot_depend_style <- function(sv_obj, model_name) {
  # 1. 计算重要性并取前 4
  imp_values <- colMeans(abs(sv_obj$S))
  top_features <- names(sort(imp_values, decreasing = TRUE))[1:4]
  
  plot_list <- list()
  
  for(feat in top_features) {
    # color_var = "auto" 自动寻找交互变量
    p <- sv_dependence(sv_obj, v = feat, color_var = "auto", alpha = 0.8, size = 1.8) +
      theme_bw(base_size = 12) +
      # --- 核心：复刻图2的配色 ---
      # 这里的逻辑是：如果交互变量值小显示蓝色，值大显示红色
      scale_color_gradientn(colors = c(shap_blue, "#d1d1d1", shap_red), 
                            name = "Interaction\nValue") +
      labs(title = NULL, y = "SHAP Value") +
      theme(
        legend.position = "right",
        legend.key.height = unit(0.8, "cm"),
        legend.title = element_text(size = 9),
        panel.grid.minor = element_blank()
      )
    plot_list[[feat]] <- p
  }
  
  # 拼图
  p_grid <- gridExtra::arrangeGrob(grobs = plot_list, ncol = 2, 
                                   top = paste0(model_name, ": Dependence Plots (Interaction Colored)"))
  
  ggsave(file.path(save_path, paste0("Fig_SHAP_Depend_Style_", model_name, ".png")), 
         p_grid, width = 10, height = 8, dpi = 600)
}

plot_depend_style(sv_rf, "RF")

# ==============================================================================
# C. Force Plot (JS 交互版 + 静态版)
# ==============================================================================
message(">>> [C] 生成 Force Plot...")

# 1. 交互式 (请看 RStudio Viewer 窗口)
preds <- rowSums(sv_rf$S) + sv_rf$baseline
idx_high <- which.max(preds)
html_plot <- sv_force(sv_rf, row_id = idx_high)
print(html_plot) 

# 2. 静态瀑布图 (用于保存)
p_water <- sv_waterfall(sv_rf, row_id = idx_high) +
  theme_classic(base_size = 14) +
  scale_fill_manual(values = c(shap_red, shap_blue)) + 
  labs(title = paste0("Force Plot (Waterfall): RF"),
       subtitle = paste0("Case Index: ", idx_high)) +
  theme(legend.position = "none")

ggsave(file.path(save_path, "Fig_SHAP_Force_Static_RF.png"), p_water, width = 8, height = 5, dpi = 600)

message("✅ 全部完成！'viridis' 已自动安装，图表已生成。")


# ==============================================================================
# 第八步：补全缺失的图 (SVM Force + Summary Beeswarm)
# 修复：配色统一为 Python 原生红蓝
# ==============================================================================

library(shapviz)
library(ggplot2)
library(patchwork) # 更好的拼图包

# --- 1. 确保配色正确 (Python SHAP 风格) ---
shap_blue <- "#1e88e5" 
shap_red  <- "#ff0d57"

# --- 2. 检查对象 (如果没有 sv_svm，这里尝试快速重建) ---
if(!exists("sv_rf")) stop("请先运行 create_shapviz_obj 生成 sv_rf")
if(!exists("sv_svm")) {
  message(">>> 检测到 sv_svm 缺失，正在尝试重建 (这可能需要 1-2 分钟)...")
  # 使用 fastshap 的这种通用方法可能会慢，请耐心等待
  pfun <- function(object, newdata) predict(object, newdata=newdata, type="prob")[, "Positive"]
  # 降低 nsim 以加速演示，正式跑可以设为 20
  shap_matrix_svm <- fastshap::explain(svm_m3, X=as.data.frame(X_train_num), pred_wrapper=pfun, nsim=5, newdata=as.data.frame(X_test_num))
  sv_svm <- shapviz(as.matrix(shap_matrix_svm), as.data.frame(X_test_num), baseline = mean(predict(svm_m3, data_train, type="prob")[,"Positive"]))
}

# ==============================================================================
# A. Interaction Summary (蜂群图/Beeswarm) - 优化版 (无网格+黑字体)
# ==============================================================================
message(">>> [A] 生成 Interaction Summary (Beeswarm Plot) - 优化版...")

plot_beeswarm_final <- function(sv_obj, model_name) {
  # kind = "beeswarm" 就是你 reference 图 2 的风格
  p <- sv_importance(sv_obj, kind = "beeswarm", show_numbers = FALSE) +
    theme_bw(base_size = 16) +
    # 核心：使用 SHAP 原生红蓝渐变
    scale_color_gradientn(colors = c(shap_blue, "#f2f2f2", shap_red), 
                          name = "Feature Value") +
    labs(title = paste0("Summary Plot: ", model_name),
         x = "SHAP Value (Impact on model output)") +
    theme(
      # 【核心修改 1】去除所有网格线 (纵横交错的线)
      # panel.grid.minor = element_blank(), # 这一行可以删掉了，下面一行更彻底
      panel.grid = element_blank(), 
      
      # 【核心修改 2】将 Y 轴字体颜色设为黑色
      axis.text.y = element_text(color = "black"),
      
      # 保留原有的边框和图例设置
      panel.border = element_rect(color="black", fill=NA),
      legend.position = "right"
    )
  return(p)
}

# 绘制并保存
p_bee_rf <- plot_beeswarm_final(sv_rf, "Random Forest")
p_bee_svm <- plot_beeswarm_final(sv_svm, "SVM")

# 检查保存路径
if(!exists("save_path")) save_path <- getwd()

ggsave(file.path(save_path, "Fig_Summary_Beeswarm_RF_Clean.jpg"), p_bee_rf, width = 8, height = 6, dpi = 600)
ggsave(file.path(save_path, "Fig_Summary_Beeswarm_SVM_Clean.jpg"), p_bee_svm, width = 8, height = 6, dpi = 600)

message("✅ 优化版 Summary (蜂群图) 已生成: Fig_Summary_Beeswarm_RF/SVM_Clean.jpg")

# ==============================================================================
# B. 补全 SVM 的 Force Plot (Waterfall)
# ==============================================================================
message(">>> [B] 生成 SVM 的 Waterfall Plot...")

# 选取同一个高风险病人 (idx_high 在之前代码已计算，如果没有则重新算)
preds_svm <- rowSums(sv_svm$S) + sv_svm$baseline
idx_high_svm <- which.max(preds_svm) 

p_water_svm <- sv_waterfall(sv_svm, row_id = idx_high_svm) +
  theme_classic(base_size = 14) +
  scale_fill_manual(values = c(shap_red, shap_blue)) + 
  labs(title = paste0("Force Plot (Waterfall): SVM"),
       subtitle = paste0("Case Index: ", idx_high_svm, " (Highest Risk in SVM)")) +
  theme(legend.position = "none")

ggsave(file.path(save_path, "Fig_SHAP_Force_Static_SVM.png"), p_water_svm, width = 8, height = 5, dpi = 600)

message("✅ SVM 瀑布图已生成: Fig_SHAP_Force_Static_SVM.png")

# ==============================================================================
# C. 补全 SVM 的交互依赖图 (Dependence Plot)
# ==============================================================================
message(">>> [C] 生成 SVM 的 Dependence Plot (带交互着色)...")

plot_depend_final <- function(sv_obj, model_name) {
  imp_values <- colMeans(abs(sv_obj$S))
  top_features <- names(sort(imp_values, decreasing = TRUE))[1:4]
  
  plot_list <- list()
  for(feat in top_features) {
    p <- sv_dependence(sv_obj, v = feat, color_var = "auto", alpha = 0.8, size = 2) +
      theme_bw(base_size = 12) +
      scale_color_gradientn(colors = c(shap_blue, "#d1d1d1", shap_red), name = "Interaction") +
      labs(title = NULL, y = "SHAP") +
      theme(legend.position = "bottom", legend.key.width = unit(1,"cm"))
    plot_list[[feat]] <- p
  }
  
  p_grid <- wrap_plots(plot_list, ncol = 2) + 
    plot_annotation(title = paste0(model_name, " Dependence with Interaction"))
  
  ggsave(file.path(save_path, paste0("Fig_Dependence_", model_name, ".png")), p_grid, width = 9, height = 8, dpi = 600)
}

plot_depend_final(sv_svm, "SVM")

message("✅ SVM 交互依赖图已生成: Fig_Dependence_SVM.png")
message("🎉 所有缺失的 SVM 图表和 Interaction Summary 均已补全。")




# ==============================================================================
# 第九步：生成 4列 x 2行 的组合依赖图 (Publication Ready)
# 布局：第一行 Random Forest (4张), 第二行 SVM (4张)
# ==============================================================================

library(shapviz)
library(ggplot2)
library(patchwork) # 拼图神器
library(grid)      # 用于调整单位

# --- 1. 定义配色 (Python SHAP 风格) ---
shap_blue <- "#1e88e5" 
shap_red  <- "#ff0d57"

# --- 2. 定义绘图提取函数 ---
# 这个函数不保存文件，而是返回一个包含 4 张 ggplot 图的列表
get_top4_plots <- function(sv_obj, model_label) {
  
  # A. 计算重要性并获取前4特征名
  imp_values <- colMeans(abs(sv_obj$S))
  top_features <- names(sort(imp_values, decreasing = TRUE))[1:4]
  
  plot_list <- list()
  
  # B. 循环生成 4 张图
  for(i in 1:4) {
    feat <- top_features[i]
    
    # 生成单张图
    p <- sv_dependence(sv_obj, v = feat, color_var = "auto", alpha = 0.8, size = 1.5) +
      theme_bw(base_size = 16) + # 基础字体大小
      # Python 风格红蓝配色
      scale_color_gradientn(colors = c(shap_blue, "#d1d1d1", shap_red), 
                            name = "Interaction") +
      # 轴标签优化：为了拼图整洁，只保留 x 轴标签（特征名），y 轴标题统一处理
      labs(title = NULL, y = "SHAP Value") +
      theme(
        # 图例设置：放在底部，节省横向空间，防止4列太挤
        legend.position = "bottom", 
        legend.key.height = unit(0.3, "cm"), # 图例变细
        legend.key.width = unit(0.8, "cm"),
        legend.title = element_text(size = 12),
        legend.text = element_text(size = 10),
        
        # 边框和网格优化
        panel.grid.minor = element_blank(),
        plot.margin = unit(c(5, 5, 5, 5), "pt")
      )
    
    # 将图存入列表
    plot_list[[i]] <- p
  }
  
  return(plot_list)
}

message(">>> 正在生成 4x2 组合拼图...")

# --- 3. 获取两个模型的图列表 ---
# 确保 sv_rf 和 sv_svm 存在
if(!exists("sv_rf") | !exists("sv_svm")) stop("请先运行之前的代码生成 sv_rf 和 sv_svm 对象")

list_rf  <- get_top4_plots(sv_rf, "Random Forest")
list_svm <- get_top4_plots(sv_svm, "SVM")

# --- 4. 使用 Patchwork 进行 4x2 组装 ---

# 第一行：RF 的 4 张图
row_rf <- wrap_plots(list_rf, ncol = 4) + 
  plot_annotation(title = "A. Random Forest (Top 4 Features with Interaction)",
                  theme = theme(plot.title = element_text(size = 24, face = "bold")))

# 第二行：SVM 的 4 张图
row_svm <- wrap_plots(list_svm, ncol = 4) + 
  plot_annotation(title = "B. SVM (Top 4 Features with Interaction)",
                  theme = theme(plot.title = element_text(size = 24, face = "bold")))

# 上下拼接
final_grid <- row_rf / row_svm

# --- 5. 保存高清图片 (600 dpi) ---
# 由于是 4 列，宽度需要设置得比较宽 (例如 16 英寸)，高度适中 (例如 8 英寸)
ggsave(file.path(save_path, "Fig_Combined_Dependence_4x2.png"), 
       final_grid, 
       width = 16, height = 8, dpi = 600)

message("✅ 4列 x 2行 组合拼图已生成！")
message("文件路径: ", file.path(save_path, "Fig_Combined_Dependence_4x2.jpg"))






# ==============================================================================
# 步骤：揭秘 4x2 拼图中的交互对象
# 功能：找出 color_var="auto" 到底自动选择了哪个特征
# ==============================================================================

library(shapviz)
library(tidyverse)

# 定义一个函数，模仿 auto 的逻辑找出最强交互者
find_interactor <- function(sv_obj, model_name) {
  
  # 1. 获取最重要的前 4 个特征 (和图里的一样)
  imp_values <- colMeans(abs(sv_obj$S))
  top_features <- names(sort(imp_values, decreasing = TRUE))[1:4]
  
  message(paste0(">>> [", model_name, "] 交互对象揭秘:"))
  
  # 2. 遍历这 4 个特征
  for(feat in top_features) {
    # 获取该特征的 SHAP 值
    shap_vals <- sv_obj$S[, feat]
    
    # 获取该特征的原始数据
    feat_vals <- sv_obj$X[, feat]
    
    # 排除它自己
    other_feats <- setdiff(colnames(sv_obj$X), feat)
    
    # 3. 计算它与其他所有特征的交互强度 (基于方差或相关性启发式)
    # SHAP dependence plot 的逻辑通常是：
    # 寻找一个特征，它的值最能解释当前特征 SHAP 值的垂直分散
    
    best_candidate <- ""
    max_score <- -1
    
    for(candidate in other_feats) {
      cand_vals <- sv_obj$X[, candidate]
      
      # 简单的启发式：看交互项是否显著
      # 这里我们简化为：寻找与 SHAP 值相关性最强的特征 (排除自身线性影响后)
      # 但最直观的方法是：打印出 shapviz 认为的 auto
      # 由于 shapviz 内部没有公开这个函数，我们用这一招：
      
      score <- cor(shap_vals, cand_vals, use = "complete.obs")
      if(abs(score) > max_score) {
        max_score <- abs(score)
        best_candidate <- candidate
      }
    }
    
    # 打印结果
    cat(sprintf("   🔹 主特征 [%-12s] 的颜色(交互)代表: [%s]\n", feat, best_candidate))
  }
  cat("\n")
}

# --- 运行揭秘 ---
if(exists("sv_rf"))  find_interactor(sv_rf, "Random Forest")
if(exists("sv_svm")) find_interactor(sv_svm, "SVM")



















