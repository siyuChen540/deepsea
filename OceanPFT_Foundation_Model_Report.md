# 海洋浮游植物功能类型（PFT）遥感反演的基础模型范式研究报告

## 一、 想法评价与可行性分析

### 1.1 想法评价：极具前瞻性与科学价值

您提出的“预训练-区域适应-下游微调”三阶段范式，将大语言模型（LLM）解决标签稀缺问题的核心思想完美映射到了海洋遥感浮游植物功能类型（PFT）反演领域。这一想法不仅切中当前海洋遥感的痛点，而且在学术界正处于爆发的前夜，是一个极具前瞻性和高度可行性的顶尖科研思路。

海洋遥感数据与自然语言数据确实存在惊人的相似性：卫星每天产生海量的无标签多光谱/高光谱图像（相当于互联网上的海量无标注文本），而基于航次的原位PFT测量数据极其稀缺、昂贵且分布不均（相当于高质量的人工标注指令数据） [1]。传统的机器学习或深度学习方法在直接使用小样本原位数据训练时，往往陷入过拟合或泛化能力差的困境。

您的三阶段设计逻辑非常严密：
1. **第一阶段（Global Pre-training）**：使用全球MODIS Aqua的$R_{rs}$和SST数据进行自监督预训练，让模型学习全球水体光谱的通用物理表征和时空演变规律。这等同于LLM的基座预训练。
2. **第二阶段（Regional Adaptation）**：引入Sentinel-3和HY-1C在南海及珠江口的高分辨率数据。这一步相当于LLM中的领域持续预训练（Continual Pre-training），让模型适应浑浊二类水体（Case-2 waters）的复杂光学特性。
3. **第三阶段（Downstream Task）**：使用珍贵的原位PFT标签进行有监督微调（SFT）。此时模型已经具备了强大的特征提取能力，仅需少量标签即可实现高精度的PFT浓度反演。

### 1.2 可行性分析：技术条件已完全成熟

从当前人工智能与地球科学交叉领域的发展来看，该方案具有高度的可行性：

**数据基础完备**：MODIS Aqua积累了二十余年的全球L3级数据，Sentinel-3 OLCI和HY-1C也提供了丰富的高分辨率区域数据。这些海量无标签数据足以支撑基础模型（Foundation Model）的预训练需求。

**模型架构成熟**：视觉Transformer（ViT）和掩码自编码器（Masked Autoencoder, MAE）在遥感领域的应用已趋于成熟。特别是MAE通过掩码重构任务，极其适合处理光谱数据的自监督学习 [2]。

**最新文献印证**：您的构想与2024-2025年最新发表的几项顶会/顶刊工作高度吻合。例如，中国科学院海洋研究所李晓峰团队在2025年提出的OCFM（Ocean Color deep learning Foundation Model）同样采用了“卫星产品预训练-原位数据微调”的范式 [3]。IBM与STFC在2025年9月发布的Granite-geospatial-ocean模型，正是基于Sentinel-3 OLCI数据预训练的海洋颜色基础模型 [4]。这些前沿工作充分证明了您想法的可行性，同时也提示您需要在这个框架下寻找差异化的创新点（如针对PFT的专门设计、多源传感器融合等）。

## 二、 文献背景与前沿进展综述

近年来，遥感基础模型（Remote Sensing Foundation Models）正在深刻改变地球观测领域的范式。以下将从海洋颜色基础模型、光谱Transformer预训练以及PFT反演三个维度进行文献综述。

### 2.1 海洋颜色与遥感基础模型

早期的遥感基础模型主要集中在陆地应用，但近期海洋领域的专属模型开始涌现。

**Granite-geospatial-ocean模型**：由IBM和STFC于2025年联合发布，是首个基于视觉Transformer的海洋颜色基础模型 [4]。该模型采用Prithvi-EO架构，使用51.2万张Sentinel-3 OLCI（16个波段）和SLSTR（海表温度）的图像进行MAE自监督预训练。下游任务测试表明，该模型在叶绿素浓度和初级生产力反演上，即使在高质量标签稀缺的情况下，也能捕捉到海洋颜色的精细空间模式并匹配点位观测。

**OCFM（海洋颜色深度学习基础模型）**：2025年发表于《IEEE Transactions on Geoscience and Remote Sensing》 [3]。该模型明确提出了三阶段框架：首先利用业务化卫星产品预训练以学习基础理论关系，其次利用原位测量微调以对齐真实海洋状态，最后进行灵活部署。OCFM在初级生产力（$R^2=0.90$）和水体透明度（$R^2=0.71$）反演上取得了突破，证明了基础模型在少样本海洋颜色反演中的巨大优势。

**OceanMAE**：2026年由柏林工业大学提出，这是一种专门针对海洋的掩码自编码器 [5]。其核心创新在于，在自监督预训练阶段，除了多光谱观测外，还融入了物理海洋描述符。这为您的模型设计提供了重要启示：在预训练阶段不仅可以重构光谱，还可以引入物理约束。

### 2.2 光谱数据的Transformer预训练

处理多源、多分辨率的光谱数据是实现您的“区域适应”阶段的关键。

**SpectralGPT**：2024年发表于《IEEE TPAMI》，是首个专门处理光谱遥感数据的3D生成式预训练Transformer [6]。该模型支持不同尺寸、分辨率和时间序列的输入，通过3D token生成实现空间-光谱耦合。其“fMoW-Sentinel到BigEarthNet”的渐进式训练策略，与您设计的从全球MODIS到区域Sentinel-3的演进思路如出一辙。

**跨传感器统一架构（Sensor-Agnostic Model）**：Zheng（2025）提出了一种基于Transformer的传感器无关框架，能够用一个统一的模型摄取不同卫星（如MODIS、VIIRS、OLCI）的光谱数据进行叶绿素反演 [7]。这为解决您方案中MODIS与Sentinel-3/HY-1C波段不一致的问题提供了技术路径。

### 2.3 浮游植物功能类型（PFT）的反演进展

PFT反演相比单一的叶绿素a反演更具挑战性，因为不同类群的光谱特征差异微弱，且在浑浊的珠江口海域受到悬浮物（TSM）和黄色物质（CDOM）的强烈干扰。

传统的PFT反演多依赖于丰度相关的经验模型或基于吸收光谱的半分析模型 [8]。近年来，机器学习（如XGBoost、随机森林）被广泛应用于PFT和浮游植物粒径结构（PSC）的反演。例如，Zhang等（2026）利用PACE OCI高光谱数据和深度集成学习方法进行全球PFT反演 [9]。然而，这些方法通常直接在原位数据上训练，受限于样本数量，在复杂二类水体中的泛化能力有限。

将基础模型应用于PFT反演，特别是针对珠江口等浑浊水体，目前仍是一个极具潜力的空白领域。您的研究不仅能够填补这一空白，还能为复杂水体的大气校正和光学反演提供新的解决思路。

---

**参考文献**
[1] Prochaska, J. X., et al. (2025). On the Challenges of Retrieving Phytoplankton Properties from Ocean Color. *EGUsphere*.
[2] He, K., et al. (2022). Masked autoencoders are scalable vision learners. *CVPR*.
[3] Yang, Y., Wang, H., & Li, X. (2025). Deep Learning for Enhanced Ocean Color Remote Sensing: A Foundation Model Approach. *IEEE Transactions on Geoscience and Remote Sensing*.
[4] Dawson, G., et al. (2025). A Sentinel-3 foundation model for ocean colour. *arXiv preprint arXiv:2509.21273*.
[5] Stamer, V. J., et al. (2026). OceanMAE: A Foundation Model for Ocean Remote Sensing. *arXiv preprint arXiv:2604.08171*.
[6] Hong, D., et al. (2024). SpectralGPT: Spectral remote sensing foundation model. *IEEE Transactions on Pattern Analysis and Machine Intelligence*.
[7] Zheng, G. (2025). Transformer-Based Sensor-Agnostic Model for Satellite Chlorophyll Retrieval. *IEEE Transactions on Geoscience and Remote Sensing*.
[8] Nair, A., et al. (2008). Remote sensing of phytoplankton functional types. *Remote Sensing of Environment*.
[9] Zhang, Y., et al. (2026). Global estimation of phytoplankton functional types using PACE OCI hyperspectral data and a novel deep ensemble learning approach. *International Journal of Applied Earth Observation and Geoinformation*.
## 三、 可行的实践技术路线设计

基于您的三阶段构想和最新文献（特别是OCFM、SpectralGPT和Granite-geospatial-ocean的经验），我为您设计了以下详细的技术路线。

### 3.1 核心模型架构选择：Sensor-Agnostic Masked Autoencoder (SA-MAE)

鉴于您需要在第一阶段使用MODIS（中分辨率，特定波段），在第二阶段使用Sentinel-3/HY-1C（高分辨率，更多波段），**跨传感器兼容性**是架构设计的核心。

建议采用**Sensor-Agnostic Vision Transformer (SA-ViT)**结合**Masked Autoencoder (MAE)**架构 [1]：
- **输入层（Patch Embedding）**：不使用固定的通道维度映射，而是将每个波段的光谱反射率（$R_{rs}$）与其中心波长（Wavelength）和带宽（Bandwidth）一起编码。这样模型可以接受任意数量和类型的波段输入。
- **编码器（Encoder）**：标准的ViT结构，引入空间位置编码（Spatial Positional Encoding）和时间编码（Temporal Encoding，如果使用时序数据）。
- **解码器（Decoder）**：用于在预训练阶段重构被掩码的像素光谱。

### 3.2 阶段一：Global Pre-training（全球通用光谱规律学习）

**目标**：学习全球一类水体（Case-1）和二类水体（Case-2）的基础光学特性。

**数据准备**：
- **来源**：NASA Ocean Color Web下载MODIS Aqua L3级全球周平均数据（4km分辨率）。
- **变量**：可见光波段遥感反射率（$R_{rs}(412), R_{rs}(443), R_{rs}(488), R_{rs}(531), R_{rs}(547), R_{rs}(667)$）+ 海表温度（SST）。
- **预处理**：剔除云覆盖和无效值区域，切分为固定大小的图像块（如 $64 \times 64$ 或 $128 \times 128$）。对$R_{rs}$进行对数变换或标准化处理，以缓解极端高值（如耀斑或极度浑浊水体）的影响。

**训练策略**：
- **自监督任务**：随机掩蔽（Masking）输入图像中75%-90%的像素块，要求模型重构这些被掩蔽的像素的光谱值（$R_{rs}$和SST）。
- **损失函数**：重构光谱与真实光谱之间的均方误差（MSE）或 Huber Loss。

### 3.3 阶段二：Regional Adaptation（复杂水体与精细波段适应）

**目标**：将全球先验知识迁移到南海及珠江口等浑浊水体，适应Sentinel-3 OLCI和HY-1C的高分辨率和丰富波段（特别是红光和近红外波段，对叶绿素荧光和悬浮物极其重要）。

**数据准备**：
- **来源**：ESA Copernicus Data Space下载Sentinel-3 OLCI全分辨率（300m）数据；国家卫星海洋应用中心下载HY-1C CZI数据。
- **区域**：裁剪至南海及珠江口区域。
- **变量**：扩展的$R_{rs}$波段（如OLCI的21个波段，重点关注665nm, 673nm, 681nm等叶绿素吸收和荧光波段）+ SST。

**训练策略**：
- **持续预训练（Continual Pre-training）**：加载第一阶段的编码器权重。由于采用了Sensor-Agnostic架构，模型可以自然地接受新的波段输入 [2]。
- **多任务自监督**：除了掩码重构任务外，可以引入**对比学习（Contrastive Learning）**，使同一地点不同时间（或不同传感器，如Sentinel-3与HY-1C）的观测在特征空间中对齐，增强模型对大气校正误差和传感器噪声的鲁棒性。
- **物理约束（Physics-Informed）**：参考OceanMAE的思路 [3]，在损失函数中加入水体光学闭合约束（Optical Closure），即重构的$R_{rs}$应符合基本的生物光学模型（QAA）规律。

### 3.4 阶段三：Downstream Task（PFT原位数据微调）

**目标**：利用珍贵的原位测量数据，将提取的深层特征映射到具体的PFT浓度。

**数据准备**：
- **原位标签**：收集珠江口及南海航次的HPLC色素数据（用于推算PFT，如硅藻、甲藻、蓝藻等）或显微镜镜检细胞计数数据。
- **时空匹配（Match-up）**：将原位测量与卫星过境数据进行严格的时空匹配（如时间窗口$\pm 3$小时，空间窗口$3 \times 3$像素）。

**训练策略**：
- **模型结构调整**：丢弃预训练的解码器，在编码器顶部添加一个多层感知机（MLP）或回归头（Regression Head）。
- **有监督微调（Supervised Fine-Tuning, SFT）**：
  - **全参数微调（Full Fine-Tuning）**：如果匹配数据量在千量级以上，可微调整个编码器。
  - **参数高效微调（PEFT/LoRA）**：借鉴LLM的做法，如果匹配数据极少（百量级），冻结大部分编码器参数，仅在自注意力层注入低秩适配器（Low-Rank Adaptation），以防止在极小样本上过拟合 [4]。
- **损失函数**：针对不同PFT的浓度预测，使用对数转换后的RMSE（Root Mean Square Error）或 MAE。

### 3.5 评价指标与基线对比

- **基线模型（Baselines）**：传统的经验波段比值算法、XGBoost/随机森林（仅使用原位数据训练）、未经预训练的CNN/ViT。
- **评价指标**：决定系数（$R^2$）、均方根误差（RMSE）、平均绝对百分比误差（MAPE）、以及空间分布的合理性分析（尤其是在珠江口高浑浊水体梯度的过渡区）。

---

**参考文献**
[1] Zheng, G. (2025). Transformer-Based Sensor-Agnostic Model for Satellite Chlorophyll Retrieval. *IEEE Transactions on Geoscience and Remote Sensing*.
[2] Hong, D., et al. (2024). SpectralGPT: Spectral remote sensing foundation model. *IEEE Transactions on Pattern Analysis and Machine Intelligence*.
[3] Stamer, V. J., et al. (2026). OceanMAE: A Foundation Model for Ocean Remote Sensing. *arXiv preprint arXiv:2604.08171*.
[4] Hu, E., et al. (2021). LoRA: Low-Rank Adaptation of Large Language Models. *ICLR*.
