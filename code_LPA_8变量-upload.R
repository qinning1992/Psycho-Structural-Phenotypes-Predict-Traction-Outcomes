# =========================
# 0. 设置输出目录（一次性）
# =========================
out_dir <- "C:/Users/86150/Documents/MCT/PLA_111"   # Windows 推荐用 / 而不是 \
if (!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE)

message("Output directory = ", normalizePath(out_dir))



# ==============================================================================
# Module 0: Setup & Data Harmonization
# ==============================================================================
# 1. 加载必要的包 (如果没有请先 install.packages)
library(tidyverse)
library(tidyLPA)
library(gtsummary)
library(ggplot2)
library(mclust)      # LPA 验证
library(xgboost)     # 机器学习
library(caret)       # ML 辅助
library(SHAPforxgboost) # SHAP 解释
library(pROC)        # ROC 曲线

# 2. 锁定原始数据 & 重命名
# 假设您的原始数据叫 new_data，请确保它已读入 R 环境
df_raw <- new_data 

# 强制重命名 (确保变量名统一)
colnames(df_raw) <- c(
  "Sex", "Age", "Disease_Dur", "BMI", "WorkPosture", 
  "PainLoc", "Curvature", "Cobb", "Calcification", 
  "PCS", "Anxiety", "Depression", 
  "VAS_pre", "VAS_post", 
  "NDI_pre", "NDI_post", 
  "Days"
)

# 3. 计算衍生变量 & 最终清洗
df_clean <- df_raw %>%
  mutate(
    # 计算改善值 (数值越大越好)
    VAS_diff = VAS_pre - VAS_post,
    NDI_diff = NDI_pre - NDI_post,
    
    # 结局定义 (Table 1 验证用)
    Dual_MCID = if_else(VAS_diff >= 2 & NDI_diff >= 7, 1, 0),
    
    # 【核心机制变量】心理综合指标 (Z-score Sum)
    Psych_Composite = as.numeric(scale(PCS) + scale(Anxiety) + scale(Depression)),
    
    # 因子化分类变量 (用于 LPA 和 Table 1)
    Sex_F = factor(Sex, levels = c(1, 0), labels = c("Male", "Female")),
    Posture_F = factor(WorkPosture, levels = c(1, 0), labels = c("Non-sedentary", "Sedentary"))
  ) %>%
  # 【关键】一次性剔除所有后续会用到的变量的缺失值
  # 这一步能防止 ML 和 LPA 报错
  drop_na(Age, Disease_Dur, BMI, PCS, Anxiety, Depression, VAS_pre, NDI_pre, VAS_diff, NDI_diff, WorkPosture, Sex)

print(paste("最终纳入全流程分析的样本量:", nrow(df_clean)))

# ==============================================================================
# Module 0: 基础设置与数据准备
# ==============================================================================
library(tidyverse)
library(tidyLPA)
library(patchwork)
library(ggplot2)
library(gtsummary)

# 1. 检查数据
if(!exists("df_clean")) stop("请先加载您的 df_clean 数据！")

# 2. 定义变量列表 (包含 BMI 和 Depression)
lpa_vars_vec <- c("BMI", "Cobb", "Disease_Dur", "VAS_pre", "NDI_pre", "PCS", "Anxiety", "Depression")
outcome_var <- "Dual_MCID" # 1=Success, 0=Failure

# 3. 数据标准化 (Z-score)
# 【至关重要】: 计算模型适配度(AIC/BIC)和画图都必须用这个标准化数据
lpa_data_input <- df_clean %>%
  select(all_of(lpa_vars_vec)) %>%
  scale() %>% 
  as.data.frame() %>%
  mutate(Outcome_Bin = df_clean[[outcome_var]])

message(">>> 数据准备就绪。")


# ==============================================================================
# Module 1: 模型适配度数值表 (AIC, BIC, SABIC, Entropy, BLRT_p)
# ==============================================================================
message(">>> 正在计算 1-4 类模型及其适配度指标 (请稍候)...")

set.seed(2025)

# 运行模型 (使用 mclust 后端以尝试获取更完整的统计量)
fit_comparison <- estimate_profiles(
  lpa_data_input %>% select(all_of(lpa_vars_vec)), 
  n_profiles = 1:4,
  package = "mclust" 
)

# 提取并整理表格
fit_table_values <- get_fit(fit_comparison) %>%
  select(Classes, AIC, BIC, SABIC, Entropy, BLRT_p)

message("------------------------------------------------------------")
message(">>> 🏆 模型适配度对比表 (Model Fit Indices) <<<")
message("------------------------------------------------------------")
print(fit_table_values)
message("------------------------------------------------------------")
message("提示: 如果 BLRT_p 为 NA，请主要参考 AIC/BIC (越小越好) 和 Entropy (越大越好)。")


# ==============================================================================
# Module 2: LPA 绘图全流程 (Elbow Plot + Profile Plot)
# ==============================================================================

# ------------------------------------------------------------------------------
# Part A: 绘制 Elbow Plot (拐点图)
# ------------------------------------------------------------------------------
# 将数据转为长格式以便画图
fit_indices_long <- fit_table_values %>%
  select(Classes, AIC, BIC, SABIC) %>%
  pivot_longer(cols = -Classes, names_to = "Index", values_to = "Value")

p_elbow <- ggplot(fit_indices_long, aes(x = Classes, y = Value, color = Index, group = Index)) +
  geom_line(linetype = "dashed", size = 1) + 
  geom_point(size = 4, shape = 18) + 
  scale_x_continuous(breaks = 1:4) +
  scale_color_brewer(palette = "Dark2") +
  theme_bw(base_size = 18) +
  labs(title = "Model Fit Indices (Elbow Plot)", x = "Classes (k)", y = "Value") +
  theme(aspect.ratio = 1, legend.position = "bottom", panel.grid.minor = element_blank())

ggsave("Figure_1_Elbow_Plot.tiff", p_elbow, width = 6, height = 6, dpi = 600)

# ------------------------------------------------------------------------------
# Part B: 绘制对比图 (特征 + 结局)
# ------------------------------------------------------------------------------
save_path <- "C:/Users/86150/Documents/MCT/output"  

plot_combined_updated <- function(k, data_in) {
  
  # 1. 重新提取对应 k 类的模型
  set.seed(2025)
  m <- estimate_profiles(data_in %>% select(all_of(lpa_vars_vec)), n_profiles = k)
  class_ids <- get_data(m)$Class
  df_plot <- data_in %>% mutate(Class = factor(class_ids))
  
  # 2. 左图：特征分布
  df_long <- df_plot %>%
    select(Class, all_of(lpa_vars_vec)) %>%
    pivot_longer(cols = -Class, names_to = "Variable", values_to = "Z_Score")
  
  p_left <- ggplot(df_long, aes(x = Variable, y = Z_Score, color = Class)) +
    geom_boxplot(outlier.shape = NA, fill = NA, size = 0.6) +
    geom_jitter(position = position_jitterdodge(jitter.width = 0.2), size = 0.8, alpha = 0.4) +
    geom_hline(yintercept = 0, linetype = "dashed", color = "black") +
    labs(title = paste0(k, "-Class Profiles"), y = "Z-Score", x = NULL) +
    theme_bw(base_size = 18) + 
    theme(axis.text.x = element_text(angle = 45, hjust = 1, color = "black"), legend.position = "top") +
    scale_color_brewer(palette = "Set1")
  
  # 3. 右图：结局成功率
  df_outcome <- df_plot %>%
    filter(!is.na(Outcome_Bin)) %>%
    group_by(Class, Outcome = factor(Outcome_Bin, levels = c(0, 1), labels = c("No", "Yes"))) %>%
    summarise(Count = n(), .groups = "drop") %>%
    group_by(Class) %>%
    mutate(Percent = Count / sum(Count))
  
  p_right <- ggplot(df_outcome, aes(x = Class, y = Percent, fill = Outcome)) +
    geom_bar(stat = "identity", position = "fill", width = 0.6) +
    geom_text(aes(label = scales::percent(Percent, accuracy = 1)), 
              position = position_fill(vjust = 0.5), color = "white", size = 4, fontface = "bold") +
    scale_y_continuous(labels = scales::percent) +
    labs(title = paste0("Success Rate"), y = "%", x = "Class") +
    theme_classic(base_size = 16) +
   # theme(legend.position = "top") +
    #scale_fill_manual(values = c("No" = "#83A1C1", "Yes" = "#EA898B"))
    theme(
      legend.position = "top",
      
      # 【核心修改】
      # 1. 使用 ggplot2::margin 避免报错
      # 2. t = -15 : 负数表示“向上拉”，数值绝对值越大，拉得越高
      axis.title.x = element_text(margin = ggplot2::margin(t = -35)) 
    ) +
    scale_fill_manual(values = c("No" = "#83A1C1", "Yes" = "#EA898B"))
  
  
  return(list(left = p_left, right = p_right))
}

# 批量生成
message(">>> 正在生成 Figure 2 (Profile Plots)...")
p2 <- plot_combined_updated(2, lpa_data_input)
p3 <- plot_combined_updated(3, lpa_data_input)
p4 <- plot_combined_updated(4, lpa_data_input)

final_fig <- (p2$left + p2$right + plot_layout(widths = c(2.5, 1))) /
  (p3$left + p3$right + plot_layout(widths = c(2.5, 1))) /
  (p4$left + p4$right + plot_layout(widths = c(2.5, 1))) +
  plot_annotation(title = "LPA Profiles including BMI & Depression")

ggsave("Figure_2_Profiles_Overview.jpg", final_fig, width = 12, height = 14, dpi = 600)
print(final_fig)




# ==============================================================================
# Module 3: 自动化生成 Table 1 (表型验证)
# ==============================================================================
# 1. 定义表格行变量
table_vars <- c(
  "Age", "Sex", "WorkPosture",              
  "BMI", "Depression",                      
  "Cobb", "Disease_Dur", "VAS_pre", "NDI_pre", "PCS", "Anxiety", 
  "Dual_MCID", "VAS_diff", "NDI_diff"       
)

# 2. 制表函数
get_pheno_table_updated <- function(k, df_raw) {
  
  # A. 运行模型 (用 Z-score 数据)
  df_scaled <- df_raw %>% select(all_of(lpa_vars_vec)) %>% scale() %>% as.data.frame()
  set.seed(2025)
  class_ids <- get_data(estimate_profiles(df_scaled, n_profiles = k))$Class
  
  # B. 拼回原始数据
  df_table <- df_raw %>%
    mutate(Phenotype = factor(class_ids, levels = 1:k, labels = paste("Class", 1:k))) %>%
    select(Phenotype, all_of(table_vars))
  
  # C. 生成表格
  tbl <- df_table %>%
    tbl_summary(
      by = Phenotype,
      type = list(
        c(Age, BMI, Cobb, Disease_Dur, VAS_pre, NDI_pre, PCS, Anxiety, Depression, 
          VAS_diff, NDI_diff) ~ "continuous",
        c(Sex, WorkPosture, Dual_MCID) ~ "categorical"
      ),
      statistic = list(all_continuous() ~ "{mean} ({sd})", all_categorical() ~ "{n} ({p}%)"),
      digits = all_continuous() ~ 2,
      missing = "no"
    ) %>%
    add_p() %>%
    add_overall() %>%
    bold_labels() %>%
    modify_caption(paste0("**Table: Validation of ", k, "-Class Model**"))
  
  return(tbl)
}

message(">>> 正在生成验证表格 (Table 1)...")
print(get_pheno_table_updated(2, df_clean))
print(get_pheno_table_updated(3, df_clean))
print(get_pheno_table_updated(4, df_clean))






library(tidyverse)
library(tidyLPA)
library(ggalluvial) # 专门画桑基图/冲击图的包

# ==============================================================================
# Step 1: 准备数据 - 提取每个病人在 2, 3, 4 分类模型中的归属
# ==============================================================================

# 确保基础变量存在
if(!exists("df_clean")) stop("请先加载 df_clean 数据！")

# 定义聚类变量 (使用您刚才确定的精简版)
lpa_vars_compact <- c("BMI", "Cobb", "Disease_Dur", "VAS_pre", "NDI_pre", "PCS", "Anxiety", "Depression")

# 准备标准化数据
df_scaled <- df_clean %>%
  mutate(
    # 重新计算 Psych_Composite (防止之前没算)
    z_PCS = as.numeric(scale(PCS)),
    z_Anx = as.numeric(scale(Anxiety)),
    z_Dep = as.numeric(scale(Depression)),
    Psych_Composite = z_PCS + z_Anx + z_Dep
  ) %>%
  select(all_of(lpa_vars_compact)) %>%
  scale() %>%
  as.data.frame()

# --- 核心循环：分别跑 2, 3, 4 类模型，记录每个人的 Class ---
set.seed(2025) # 锁定种子，确保和之前的图一致

# 跑 2类
m2 <- estimate_profiles(df_scaled, n_profiles = 2)
c2 <- get_data(m2)$Class

# 跑 3类
m3 <- estimate_profiles(df_scaled, n_profiles = 3)
c3 <- get_data(m3)$Class

# 跑 4类
m4 <- estimate_profiles(df_scaled, n_profiles = 4)
c4 <- get_data(m4)$Class

# 合并成一个数据框用于画图
df_sankey <- data.frame(
  ID = 1:nrow(df_scaled),
  Model_2 = factor(c2, levels = 1:2, labels = paste("2-Class\nType", 1:2)),
  Model_3 = factor(c3, levels = 1:3, labels = paste("3-Class\nType", 1:3)),
  Model_4 = factor(c4, levels = 1:4, labels = paste("4-Class\nType", 1:4))
)

# 统计每一条路径的人数 (为了让图画得更快)
df_sankey_count <- df_sankey %>%
  group_by(Model_2, Model_3, Model_4) %>%
  summarise(Freq = n(), .groups = "drop")

# ==============================================================================
# Step 2: 绘制桑基图 (Alluvial Plot) - 使用指定配色
# ==============================================================================

p_sankey <- ggplot(df_sankey_count,
                   aes(y = Freq, axis1 = Model_2, axis2 = Model_3, axis3 = Model_4)) +
  
  # 1. 画“河流” (Alluvium)
  geom_alluvium(aes(fill = Model_2), width = 1/12, alpha = 0.7) +
  
  # 2. 画“柱子” (Stratum)
  geom_stratum(width = 1/4, fill = "white", color = "black", linewidth = 0.8) + # 注意: size在新版ggplot2中建议改用linewidth
  
  # 3. 添加文字标签
  geom_text(stat = "stratum", aes(label = after_stat(stratum)), size = 5, fontface = "bold") +
  
  # 4. 美化设置 & 颜色修改
  scale_x_discrete(limits = c("2-Class Model", "3-Class Model", "4-Class Model"), expand = c(.05, .05)) +
  
  # 【核心修改】这里替换了原来的 brewer 调色板
  # values 的顺序对应 Model_2 的 levels (Type 1, Type 2)
  # 如果您的 Type 1 是难治组(红)，Type 2 是稳定组(蓝)，请按此顺序：
  scale_fill_manual(values = c("#EA898B", "#83A1C1")) + 
  
  labs(
    title = "Evolution of Patient Phenotypes (Sankey Diagram)",
    subtitle = "How patients migrate as model complexity increases (2 -> 3 -> 4 Classes)",
    y = "Number of Patients"
  ) +
  theme_minimal(base_size = 20) +
  theme(
    legend.position = "none",
    panel.grid.major = element_blank(),
    panel.grid.minor = element_blank(),
    axis.text.y = element_blank(),
    axis.ticks = element_blank()
  )

# ==============================================================================
# Step 3: 保存高清图
# ==============================================================================
print(p_sankey)
ggsave("Figure_3_Class_Evolution_Sankey.jpg", p_sankey, width = 10, height = 8, dpi = 600)

message(">>> 桑基图已生成 (指定配色版)")


























# ==============================================================================
# 0. 修复缺失的分类变量 (Fix Missing Class IDs)
# ==============================================================================
library(tidyLPA)
library(dplyr)

# 确保基础数据存在
if(!exists("lpa_data_input") || !exists("lpa_vars_vec")) {
  stop("请先运行 Module 0 以生成 lpa_data_input 和 lpa_vars_vec")
}

# 设定我们要用的最佳分类数 (假设是 3 类，根据您的之前的代码推断)
BEST_K <- 3 

message(paste0(">>> 正在提取最佳模型 (k=", BEST_K, ") 的分类结果..."))
set.seed(2025) # 保持种子一致

# 重新运行一次 best k 模型以提取分类
m_best <- estimate_profiles(lpa_data_input %>% select(all_of(lpa_vars_vec)), n_profiles = BEST_K)
class_ids_final <- get_data(m_best)$Class

# 【关键】将分类 ID 写入 df_clean
# 这样 df_clean 就有了 "LPA_Class_ID" 这一列，后续所有代码都能用
if(nrow(df_clean) == length(class_ids_final)) {
  df_clean$LPA_Class_ID <- class_ids_final
  message("✅ 成功！LPA_Class_ID 已添加至 df_clean。")
} else {
  stop("❌ 错误：分类数与数据行数不匹配，请检查是否删除了某些行。")
}




# ==============================================================================
#生成逻辑回归概率曲线 
# ==============================================================================

library(tidyverse)
library(patchwork)
library(scales) 

# 1. 数据准备 (自动检查与修复)
# ==============================================================================
if(exists("class_ids") & exists("df_clean")) {
  if(length(class_ids) == nrow(df_clean)) {
    df_clean$LPA_Class_ID <- class_ids
  } 
}

if(is.null(df_clean$LPA_Class_ID)) {
  stop("❌ 错误：无法找到 LPA_Class_ID，请先运行 LPA 模型部分的代码！")
}

# 准备绘图数据
df_plot <- df_clean %>%
  mutate(
    Outcome_Binary = as.numeric(as.character(Dual_MCID)), 
    Class = factor(LPA_Class_ID, levels = 1:3, 
                   labels = c("Class 1", "Class 2", "Class 3"))
  )

predictors <- c("Cobb", "PCS", "Anxiety", "Depression")
my_colors <- c("#E15759", "#4E79A7", "#5BB5AC")

# ==============================================================================
# 2. 定义绘图函数 (核心修改：geom_rug 增加 jitter)
# ==============================================================================
create_logistic_plot <- function(x_var) {
  
  x_label <- case_when(
    x_var == "Cobb" ~ "Cobb Angle",
    x_var == "PCS" ~ "PCS",
    x_var == "Anxiety" ~ "Anxiety Score",
    x_var == "Depression" ~ "Depression Score",
    TRUE ~ x_var
  )
  
  p <- ggplot(df_plot, aes(x = .data[[x_var]], y = Outcome_Binary, color = Class, fill = Class)) +
    
    # 拟合曲线
    geom_smooth(method = "glm", 
                method.args = list(family = "binomial"), 
                se = TRUE, alpha = 0.15, linewidth = 1.2) + 
    
    # --- 【核心修改】地垫增加抖动 ---
    # position = position_jitter(width = 0.2): 让重叠的竖线左右轻微错开
    # height = 0: 保持在底端，不要上下乱跑
    geom_rug(sides = "b", 
             alpha = 0.6,                #稍微调高一点透明度让颜色更明显
             length = unit(0.25, "cm"),  # 稍微加长一点
             position = position_jitter(width = 0.4, height = 0)) + 
    
    # 颜色与坐标轴
    scale_color_manual(values = my_colors) +
    scale_fill_manual(values = my_colors) +
    scale_y_continuous(labels = scales::percent, limits = c(0, 1)) +
    
    theme_bw(base_size = 14) +
    labs(
      title = paste("Success Probability vs.", x_label),
      x = x_label, 
      y = "Probability of Achieving Dual-MCID" 
    ) +
    theme(legend.position = "none", 
          plot.title = element_text(size = 13, face = "bold"),
          panel.grid.minor = element_blank())
  
  return(p)
}

# ==============================================================================
# 3. 循环生成 & 拼图
# ==============================================================================
plot_list <- list()
for (pred in predictors) {
  plot_list[[pred]] <- create_logistic_plot(pred)
}

final_logistic_plots <- (plot_list$Cobb | plot_list$PCS) / 
  (plot_list$Anxiety | plot_list$Depression) +
  plot_layout(guides = "collect") + 
  plot_annotation(
    title = "Predicting Therapeutic Success: Logistic Interaction Models",
    subtitle = "Rug plots at the bottom show data distribution density",
    theme = theme(plot.title = element_text(size = 15, face = "bold"))
  ) & 
  theme(legend.position = "bottom")

print(final_logistic_plots)

# 保存
if(!exists("out_dir")) out_dir <- getwd()
ggsave(file.path(out_dir, "1Figure_Logistic_Prob_Curves.jpg"), final_logistic_plots, width = 10, height = 8, dpi = 600)

message("🎉 图片已生成！请查看 1Figure_Logistic_Prob_Curves_FixedRug")











# ==============================================================================
# Module: 生成表型雷达图 (Phenotype Radar Chart) 
# ==============================================================================

library(tidyverse)
library(tidyLPA)
library(fmsb)
library(scales) # 用于处理颜色透明度

# ==============================================================================
# Step 0: 【核心修改】自动修复 LPA_Class_ID
# 逻辑：与其报错说找不到，不如直接现场重新算一遍
# ==============================================================================

# 1. 基础检查
if(!exists("df_clean")) stop("❌ 致命错误：环境中没有 df_clean 数据！请先加载原始数据。")

# 2. 定义聚类变量 (必须与之前分析的一致)
lpa_vars_vec <- c("BMI", "Cobb", "Disease_Dur", "VAS_pre", "NDI_pre", "PCS", "Anxiety", "Depression")

# 3. 检查并强制生成 ID
if(is.null(df_clean$LPA_Class_ID)) {
  message("⚠️ 检测到 df_clean 缺少 LPA_Class_ID 列，正在重新计算模型以生成该列...")
  
  # 锁定种子，确保分类结果与之前一致
  set.seed(2025) 
  
  # 准备临时数据
  df_lpa_input <- df_clean %>%
    select(all_of(lpa_vars_vec)) %>%
    scale() %>%
    as.data.frame()
  
  # 重新运行 3分类模型
  m3_fix <- estimate_profiles(df_lpa_input, n_profiles = 3)
  
  # 提取 ID 并写入
  df_clean$LPA_Class_ID <- get_data(m3_fix)$Class
  message("✅ 成功！已自动修复并生成 LPA_Class_ID。")
} else {
  message("✅ 检测到 LPA_Class_ID 已存在，直接使用。")
}

# ==============================================================================
# Step 1: 准备 radar_data (计算均值 & 构造格式)
# ==============================================================================

# 1. 计算 Z-score 并求均值
radar_summary <- df_clean %>%
  select(all_of(lpa_vars_vec)) %>%
  scale() %>%             # 全局标准化 (Z-score)
  as.data.frame() %>%
  mutate(Class = df_clean$LPA_Class_ID) %>% # 使用刚才确认存在的列
  group_by(Class) %>%
  summarise(across(everything(), mean, na.rm = TRUE)) %>% # 计算每类的均值
  select(-Class)          # 去掉 Class 列

# 2. 构造 fmsb 专用格式 (第一行Max, 第二行Min)
# 设定上下限为 1.5 和 -1.5 (覆盖 Z-score 范围)
max_row <- rep(1.5, ncol(radar_summary))
min_row <- rep(-1.5, ncol(radar_summary))

radar_data <- rbind(max_row, min_row, radar_summary)

# 3. 重命名 (优化图表标签，比如把 Disease_Dur 改短一点)
colnames(radar_data) <- c("BMI", "Cobb", "Duration", "VAS", "NDI", "PCS", "Anxiety", "Depression")
rownames(radar_data) <- c("Max", "Min", "Class 1", "Class 2", "Class 3")

message("✅ 雷达图数据准备就绪！")

# ==============================================================================
# Step 2: 绘图设置 (修正版)
# ==============================================================================

# 定义颜色：Class 1(红), Class 2(蓝), Class 3(浅青)
base_colors <- c("#E15759", "#4E79A7", "#5BB5AC")
colors_border <- base_colors

# 【核心修复】使用 scales::alpha 避免函数冲突
# 0.2 代表 20% 的不透明度 (很透)
colors_in <- scales::alpha(base_colors, 0.2) 

# 设置输出路径
if(!exists("out_dir")) out_dir <- getwd()
png_path <- file.path(out_dir, "Figure_Phenotype_Radar_Chart_Final.png")

# ==============================================================================
# Step 3: 绘制并保存
# ==============================================================================

# 打开绘图设备
png(png_path, width = 2400, height = 2400, res = 350)

# 调整边距 (下, 左, 上, 右) 
# 下方留白大一点(7)，为了放图例
par(mar = c(7, 2, 4, 2)) 

# 开始绘图
radarchart(radar_data, 
           axistype = 1,
           pcol = colors_border,    # 线条颜色
           pfcol = colors_in,       # 填充颜色 (已修复透明度)
           plwd = 3,                # 线条粗细
           plty = 1,                # 线条类型
           cglcol = "grey85",       # 网格线颜色
           cglty = 1,               # 网格线类型
           axislabcol = "grey50",   # 轴标签颜色
           caxislabels = seq(-1.5, 1.5, 0.75), # 轴刻度标签
           cglwd = 0.8,             # 网格线粗细
           vlcex = 1.1,             # 变量标签字体大小
           title = "Phenotypic Fingerprints of Latent Classes"
)

# 添加图例
legend(x = "bottom", 
       legend = c("Class 1", "Class 2", "Class 3"), 
       bty = "n",       # 无边框
       pch = 20,        # 实心圆点
       col = colors_border, 
       text.col = "black", 
       cex = 1.0,       # 字体稍微调大一点点
       pt.cex = 2,      # 图标大一点
       horiz = TRUE,    # 水平排列
       inset = c(0, -0.15), # 向下移动位置
       xpd = TRUE)      # 允许画在绘图区外面

# 关闭设备 (保存图片)
dev.off()

message(paste0("🎉 雷达图已成功保存至: ", png_path))



# ==============================================================================
# Module: 森林图 (Forest Plot) - 修正版
# ==============================================================================

library(tidyverse)
library(broom) # 用于整理回归结果

# 1. 检查数据 (确保雷达图那一步生成的列存在)
if(is.null(df_clean$LPA_Class_ID)) {
  stop("❌ df_clean 中找不到 LPA_Class_ID 列。请先运行雷达图部分的代码，或者手动重新运行 LPA 3分类模型。")
}

# 2. 准备回归数据
df_reg <- df_clean %>%
  mutate(
    # --- 【核心修改】 ---
    # 直接使用列名 LPA_Class_ID，而不是外部变量 class_ids
    # 将 3 (Mild/Resilient) 设为参照组 (Reference Level)
    LPA_Class = factor(LPA_Class_ID, levels = c(3, 1, 2)), 
    
    # 确保其他变量格式正确
    Sex = factor(Sex),
    Outcome = Dual_MCID # 1=Success
  )

# 3. 运行逻辑回归 (Logistic Regression)
message(">>> 正在运行逻辑回归模型...")
model_glm <- glm(Outcome ~ LPA_Class + Age + Sex + BMI + Disease_Dur, 
                 data = df_reg, family = "binomial")

# 4. 提取结果并计算 OR 值
res_glm <- tidy(model_glm, exponentiate = TRUE, conf.int = TRUE) %>%
  filter(term != "(Intercept)") %>% # 去掉截距
  mutate(
    # 美化变量名
    term = str_replace(term, "LPA_Class", "Phenotype: Class "),
    term = str_replace(term, "Disease_Dur", "Duration"),
    
    # 标记显著性 (P < 0.05)
    Significance = ifelse(p.value < 0.05, "Significant", "Non-significant")
  )

# 打印结果预览
print(res_glm)

# 5. 绘制森林图
message(">>> 正在绘制森林图...")
p_forest <- ggplot(res_glm, aes(x = estimate, y = term, xmin = conf.low, xmax = conf.high, color = Significance)) +
  geom_vline(xintercept = 1, linetype = "dashed", color = "gray50") +
  geom_pointrange(size = 0.8) +
  
  # 颜色设置
  scale_color_manual(values = c("Significant" = "#E15759", "Non-significant" = "gray60")) +
  
  labs(
    title = "Predictors of Therapeutic Success (Dual-MCID)",
    subtitle = "Multivariable Logistic Regression (Reference: Class 3)",
    x = "Odds Ratio (OR) with 95% CI\n(OR < 1 indicates lower success chance vs. Class 3)",
    y = NULL
  ) +
  theme_bw(base_size = 16) +
  theme(legend.position = "bottom")

print(p_forest)

# 保存
if(!exists("out_dir")) out_dir <- getwd()
ggsave(file.path(out_dir, "Figure_4_Forest_Plot.jpg"), p_forest, width = 8, height = 5, dpi = 600)

message("🎉 森林图已生成：Figure_4_Forest_Plot.png")