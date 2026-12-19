# 面向未见手语者的孤立手语识别：手部表征、身体相对位置与语义区域研究综述

版本：2026-10-08。本文为围绕当前项目问题撰写的专题叙述性综述，可作为研究计划和论文相关工作部分的初稿，不是穷尽性系统综述。

## 摘要

孤立手语识别需要从单个手语片段中预测词类，其输入同时包含手形、方向、运动、身体位置和非手部线索，也包含外观、体型、动作习惯及拍摄环境等个体差异。如何保留词义相关信息并提高对未见手语者的泛化能力，是该任务的重要问题。本文围绕手部表征、身体相对坐标、几何量化、语义身体区域和身份信息抑制梳理代表性研究，并结合数据集与评价协议分析现有证据的适用边界。已有工作表明，手部与身体位置的结合、身体相对关系编码以及位置离散化均有先例；但不同论文的数据、模型和划分设置差异较大，不能仅根据总体识别率判断某种表征更有利于跨手语者泛化。本文据此提出一个待验证的问题：在固定手部输入、模型与严格人员隔离协议下，语义身体区域能否相较连续归一化坐标及普通几何量化，更好地兼顾词类区分、检测误差鲁棒性与较低的身份可预测性？回答这一问题需要受控消融与细粒度错误分析，而不能预设语义区域一定优于连续坐标。

**关键词：** 孤立手语识别；手语者独立评估；手部表征；身体相对位置；语义身体区域；表征学习

## 1 引言

手语识别中的一个根本难点，是同一词在不同手语者之间存在变化，而不同词又可能共享相似的局部动作。手部形状和运动轨迹并不足以在所有情况下区分词类：相似手形在不同身体部位附近出现，可能表达不同的词。另一方面，图像中的绝对位置又受到拍摄距离、身体站位和尺度的影响。识别系统因此需要在保留位置区别与降低无关变化之间作出选择。

大规模视频基准推动了外观与姿态方法的发展。WLASL 将词级美国手语识别扩展到较大的词表，并比较视频外观和人体姿态方法，为后续研究提供了重要基准[1]。但模型在一个既定视频划分上的表现，并不自动等同于其识别未见手语者的能力。对于以泛化为目标的研究，输入表征与数据划分应当共同构成研究设计，而不能只比较网络结构。

本文关注的核心问题是：能否通过表征设计保留手形、运动、方向及身体相对位置，同时减少对个体几何细节的依赖？这一问题包含两个相互关联但不能等同的目标：其一，提高未见手语者上的词识别性能；其二，降低表征中可被预测的身份信息。前者改善不必然意味着后者下降，反之亦然。

## 2 文献范围与任务边界

本文依据项目已收集的英文原始论文、官方出版页面及现有文献记录撰写。重点文献包括 Martínez-Camarena 等的身体部位关系表征、Gruber 等的手部外观与位置融合、Boháček 和 Hrúz 的姿态归一化、Rubaiyeat 等的相对量化，以及 Baytaş 和 Erdoğan 的特征解耦。数据与评价讨论涉及 WLASL、AUTSL、ASL Citizen 和 NationalCSL-DP。

对已有本地全文的论文，本文核对了与论点有关的方法、数据或实验段落；未对所有论文的全部结果逐项复核，也未复现其代码。Baytaş 和 Erdoğan 的论文目前依据官方摘要讨论，不对其未核验的具体损失实现和划分细节作推断。此前计划收集的 2026 年综合综述尚未取得全文，因此不以它为本文论据。

孤立识别、连续识别和翻译应明确区分。孤立识别通常输出一个词类；连续识别需要输出词或 gloss 序列；翻译需要输出目标语言句子。Camgoz 等的联合识别与翻译模型、How2Sign 和 CLIP-SLA 展示了连续任务的发展[13–15]，但这类任务的序列建模、监督信号和评价指标与孤立分类不同。本文只将其作为领域背景，不把 BLEU、ROUGE 或连续识别的词错误率换算为孤立词准确率。

## 3 手语者独立评价与数据基础

### 3.1 人员隔离决定泛化结论的含义

手语者独立评价要求测试人员在训练中未出现。如果验证人员与训练人员重合，超参数选择仍可能偏向已见人员，因此“测试人员独立”与“训练、验证、测试三方人员互斥”必须分别说明。面向严格泛化比较，应满足：

\[
S_{train}\cap S_{val}=S_{train}\cap S_{test}=S_{val}\cap S_{test}=\varnothing.
\]

随机划分视频并不能保证这一条件。同一动作的不同视角、重复拍摄或相邻片段也可能产生额外泄漏。测试集应在模型与区域规则定稿前保持隔离；已经用于观察错误和修改规则的人员属于开发过程的一部分。

AUTSL 的 2021 年 ChaLearn 挑战论文明确讨论了这一差别：原数据集验证集由训练数据随机划分，而挑战重新建立人员独立的验证集，采用 31、6、6 位人员分别用于训练、验证和测试[2]。因此，引用“AUTSL 结果”时，必须进一步说明是原始协议还是挑战协议，不能仅凭数据集名称认定可比性。

Artiaga 等对翻译模型开展人员交叉验证，发现人员独立设置下的表现明显降低，并讨论了 CSL-Daily 中重复目标句子对评价的影响[12]。这一结果提醒我们审查评价协议；但其具体下降幅度属于翻译任务和相应模型，不能直接作为孤立词识别的预期降幅。对于闭集孤立分类，各集合共享词类是任务要求，不能照搬翻译中的“句子不重叠”要求而让测试词类全部变成未见类别。

### 3.2 代表性数据集的价值与限制

| 数据集 | 对本问题的价值 | 使用时需要核验的事项 |
|---|---|---|
| WLASL[1] | 大词表词级识别；具有外观和姿态基准 | 数据版本、视频可用性、人员标识与实际划分；不能默认所有使用它的实验都人员独立 |
| AUTSL 挑战协议[2] | 明确的训练、验证、测试人员隔离 | 区分原始与挑战划分；统一 RGB、深度及额外输入条件 |
| ASL Citizen[3] | 社区采集的孤立美国手语数据，为更贴近实际使用的评估提供条件 | 使用的版本、人员划分、类别覆盖和群体代表性 |
| NationalCSL-DP[4] | 大词表中国手语及双视角记录，与本项目语言和任务相符 | 公开抽帧版与完整视频的区别、signer ID、词类映射、帧序和同动作跨视角泄漏 |

NationalCSL-DP 数据论文报告 6,707 个词类、10 位手语者以及正面和侧面视角[4]。词表较大并不等于人员变化已被充分覆盖：有限人员下的测试表现仍可能受个人习惯和采集条件影响。双视角既提供更多观察信息，也要求同一人员、同一动作的视角共同归属一个集合。

项目当前使用公开版开展数据可行性检查。公开抽帧的分辨率与完整视频不同，手指细节可见性和关键点缺失需要根据实际数据评价。本文不将数据论文中的规模和结果直接视为本地可用样本规模或本项目识别结果。

## 4 手部表征：减少背景依赖与保留细节

### 4.1 外观、关键点与多模态输入

手部外观保留纹理、轮廓和可见的细微姿态差别，但也可能包含肤色、饰物和检测框变化等信息。手部关键点提供紧凑的几何结构，便于计算关节关系与运动，但检测器输出会受遮挡、模糊和分辨率影响。两者的取舍不能简单归结为“关键点去除了身份”：骨骼比例、动作速度和缺失模式仍可能与人员有关。

SAM-SLR 将骨架与视觉模态共同用于孤立识别[5]；Gruber 等也采用多个外观、姿态与手部表征分支[8]。这些研究支持多种线索具有互补性的判断，却不能单独回答仅手部输入能达到何种能力，也不能替代固定输入条件下的位置表征消融。

SignBERT 将检测到的手部姿态作为视觉 token，通过掩码与重建开展预训练，并引入手模型先验[6]。SignBERT+ 扩展为关节、帧和片段层面的掩码建模，覆盖孤立、连续识别及翻译任务[7]。这为利用手部结构和处理不完整观察提供了思路。不过，预训练数据、目标函数和模型能力同时改变时，性能差异不能只归因于某种位置编码；模拟掩码的效果也不能自动证明模型对真实检测错误同样鲁棒。

Wu 等通过 RGB 与姿态的跨模态一致性学习缓解两种输入各自的局限[10]。其动机提示，姿态输入的紧凑性可能伴随语义细节损失，而 RGB 的丰富性又带来无关视觉变化。对本项目而言，手部关键点应先建立清晰基线；若细粒度手形始终无法区分，再考虑加入手部图像，并单独验证其收益。

### 4.2 “Hand-only”需要可操作的定义

若手部关键点保留在整幅图像坐标中，其数值已经携带全局位置。因而，“只取手部点”不等于“只保留手形”。为了分离手形与位置，本综述建议分别定义手部局部坐标和全局位置通道：局部坐标用于关节构型与局部运动，位置通道则记录手在身体附近的位置。

这种分离是实验设计建议，不是某篇论文的完整复现方案。局部尺度归一化、旋转对齐以及左右手映射也应逐项说明，因为过强的归一化可能删除具有词义作用的方向和双手关系。手部图像裁剪同样需要核查是否包含大量身体或背景，以及裁剪规则是否引入新的尺度线索。

## 5 身体相对空间表征

### 5.1 从绝对轨迹到身体部位关系

Martínez-Camarena 等的扩展预印本以 Kinect 获取的三维身体信息为基础，将手与其他身体关节之间的相对关系组成 Relative Body Parts Descriptor（RBPD），结合手部姿态与动作建模，并使用训练序列中的关系描述学习 K-means 编码[9]。这一工作已体现出“动作必须放在身体上下文中理解”的思路：相近的全局轨迹若发生在不同身体部位，可能需要区别对待。

相对差向量能够消除共同平移，但不必然消除体型、尺度或旋转差异。因此，身体相对表征不应被笼统理解为已完成所有归一化。该论文采用三维传感信息，其评估也包含手势或一般动作数据；这些条件与从低分辨率 RGB 图像提取二维关键点的中国手语实验不同，不能直接迁移其性能结论。

### 5.2 连续归一化与局部手部坐标

Boháček 和 Hrúz 的 SPOTER 使用身体与手部姿态作为输入，并为身体周围的手语表达空间和局部手部姿态设计归一化[11]。其 WLASL100 消融表中，无归一化、无增强的配置为 44.96%，加入归一化而仍无增强的配置为 58.97%，相差 14.01 个百分点。这一受控对照支持“归一化对该模型和该划分有帮助”，但不能据此认定它已经消除了身份信息，也不能将论文中 LSA64 的随机样本划分结果描述成严格人员独立结果。

为说明后续可比较的变量，可考虑下面的示意表征：设手部位置为 \(h_t\)，身体参照中心为 \(c_t\)，肩宽为 \(w_t\)，躯干长度为 \(l_t\)，则

\[
r_t=\left(\frac{h_{t,x}-c_{t,x}}{w_t},\frac{h_{t,y}-c_{t,y}}{l_t}\right).
\]

这是本文用于解释的候选公式，**不是 SPOTER、RBPD 或 RQE 的原始公式**，也不是项目已确定的实现。真正采用时，需要定义具体参照关节、尺度有效范围、缺失处理和视角假设。二维尺度除法无法保证消除透视变化，肩点误差也可能放大手部位置误差。

连续位置的优势是保留精细轨迹和局部区别；潜在局限是仍保留个体动作幅度及比例差异。是否需要进一步压缩，应由类别混淆和跨人员实验决定。

### 5.3 几何量化：用有限精度表示位置

Rubaiyeat 等提出 Relative Quantization Encoding（RQE），通过身体参照和位置量化处理 landmark 输入，并研究肩部稳定变体[16]。论文报告收益随数据规模和视角而变化，固定量化并非在所有设置下都有效。因此，不能把“离散化减少变化”直接推导为“离散化一定提升泛化”。

量化可能把小幅几何变化映射为同一编码，也可能把有区分价值的位置或运动细节合并。本文由此推断：应将量化粒度视为需要验证的变量，并在相同手部输入与训练设置下比较连续坐标和量化坐标。还应单独核验人员协议；论文中测试人员隔离与验证样本的抽取方式，不能统称为三方人员互斥。

普通几何量化与语义区域也应区分。等间距格子或聚类中心可以表达有限精度的位置，但并不天然对应“下巴”“胸部”等有身体意义的区域。二者可能有不同的信息损失，正是需要控制区域数量或编码容量进行比较的原因。

## 6 语义身体区域：已有先例与尚待验证的问题

### 6.1 手部外观与身体区域融合已有直接先例

Gruber 等定义 15 类位置，包括中性空间、头部上方、脸部不同部位、颈、肩、胸、腰以及另一只手附近的位置，并借助身体和脸部关键点构建区域。手部点与区域之间的接近程度形成位置向量，再与手部外观嵌入连接，输入 Transformer[8]。

这里的位置编码并非仅为一个离散区域标签；它保留了对区域的相对接近程度。手部外观嵌入空间中的“语义”与位置区域的身体含义也应区分，不能因为两者均被称作语义，就认定它们具有同一监督或解释。

该论文最终集成模型在 AUTSL 挑战测试集取得 95.46% 识别率，但系统包含多个 I3D、姿态和手部表征模型。其表 2 展示的是集成增益，不能将最终成绩全部归因于身体区域编码；作者也指出仍需进一步开展组件消融。因此，它是本项目最接近的先行工作，同时也是研究证据边界的例子：系统级提升与表征变量的独立作用不是同一个结论。

### 6.2 语义区域的潜在收益与代价

从表征角度推断，语义区域可能把“手在下巴附近”这类关系保留下来，同时降低对微小坐标差异的依赖，并使位置错误更便于解释。但收益是否成立取决于区域能否覆盖词义区别，以及关键点是否足够稳定。

区域过粗可能合并位置相近的词；区域过细又可能重新引入几何噪声。硬分配在边界附近可能发生跳变，软分配更连续，却保留了额外几何细节。区域缺失时，不能直接赋值为“中性空间”：观察不到与确实位于中性空间是不同状态。

此外，空间是随时间变化的。若只统计每个区域出现次数，两个具有相同区域集合但访问顺序相反的动作可能变得无法区分。评估语义区域时应保留时序，并检查双手相对关系、掌向、进入和离开身体部位的运动是否被删除。

这些是由表征定义得到的潜在风险，不是本项目已经观察到的识别结果。区域名称、锚点和粒度均应配置化，并优先参考相关语言学或标注资料，而不是为获得较高验证分数不断修改测试人员上的区域规则。

## 7 身份信息抑制与机制证据

Baytaş 和 Erdoğan 从特征解耦出发，在 CNN/LSTM 框架中利用对抗训练、身份预测正则及跨人员表征约束学习手语表征，官方摘要报告在两个土耳其孤立手语数据集上进行评价[17]。这说明抑制身份信息已经是明确的研究方向；本文仅依据摘要介绍方法路线，不对未获取全文的实现和具体协议作深入评价。

这一学习式路线与几何表征设计可以分别研究。身体归一化、量化和区域映射显式约束输入保留哪些信息；身份相关目标则约束模型学习怎样的特征。将二者同时加入模型，会让初期结果难以归因。因此，更合适的起点是固定学习器，比较输入表征，再考虑解耦训练是否提供额外作用。

身份探针可作为辅助证据：冻结表征后，用单独的分类器预测人员身份。但探针准确率下降可能来自容量不足、词类分布变化或整体信息损失，并不证明身份信息完全消失。探针应控制人员样本量、词类覆盖和训练条件，同时报告词识别性能。探针在已知人员集合内部的划分，也应与词识别的未见人员测试区分，避免把不同问题混为一谈。

## 8 现有证据的综合比较

| 路线 | 代表研究 | 主要保留的信息 | 对本项目的启示与证据边界 |
|---|---|---|---|
| 外观与骨架融合 | SAM-SLR、CCL-SLR[5,10] | 视觉细节和关节运动 | 模态互补值得检验；收益不直接说明位置编码作用 |
| 手部结构预训练 | SignBERT、SignBERT+[6,7] | 手部构型及序列上下文 | 可借鉴结构先验；需区分预训练与表征变更 |
| 身体部位关系 | RBPD[9] | 手与身体关节的连续三维关系 | 相对位置已有先例；三维传感结果不能直接迁移到二维低清输入 |
| 连续归一化 | SPOTER[11] | 身体参照下的姿态与局部手部结构 | 有归一化消融；不等于已验证身份抑制 |
| 相对量化 | RQE[16] | 有限精度的位置与运动 | 必须检验粒度和信息损失；不同人员协议需分别说明 |
| 身体语义位置融合 | Gruber 等[8] | 手部外观及身体区域接近程度 | 与当前设想直接重叠；最终集成成绩不能替代位置分支消融 |
| 学习式特征解耦 | Baytaş、Erdoğan[17] | 受身份相关目标约束的特征 | 目标已有先例；本文对该工作仅核验官方摘要 |

综合这些研究，更有价值的问题不是“能否加入身体位置”，而是“在可比条件下，位置应以何种精度和语义组织方式保留”。现有论文尚不能直接回答本项目低分辨率中国手语输入上的这一问题；这属于应用条件下需要实验回答的问题，不能据此宣称整个领域不存在相关比较。

## 9 面向当前项目的研究建议

本节为本文提出的研究建议，尚未执行，也不改变仓库当前协议。项目应先完成数据版本与人员隔离核验，建立可独立训练和评价的简单基线，再固定手部特征、序列采样、优化器、训练轮数与随机种子策略。

位置比较可依次设置为：仅手部局部表征、增加绝对位置、增加连续身体归一化位置、增加普通几何量化位置、增加语义区域位置。几何量化和语义区域应比较多个粒度，并说明编码维度、额外参数和可用输入。若语义区域依赖脸部点，其他方法只使用肩部点，应说明并尽可能控制这一输入差异。

所有方案应采用相同缺失策略和质量门槛。身体参照不可用时保留缺失标识，并报告有效帧覆盖；不能让某个方案通过丢弃更多困难样本而获得不可比的成绩。Varanasi 等的 MediaPipe 识别研究说明此类关键点输入已有应用[18]，但其使用手、脸和身体点，不能作为严格 hand-only 方案；其更复杂架构也不是当前必须采用的起点。

评价至少包含 Top-1、适用时的 Top-5、逐类准确率、混淆矩阵和逐人员表现，并区分样本总体准确率与类别宏平均。多随机种子结果用于观察训练波动；若开展人员交叉验证，还应分别报告人员折之间的变化。错误分析应重点检查位置相近词、相似手形词、双手关系与方向错误，以及低覆盖样本。

如果语义区域提高词识别率，而身份探针没有下降，合理结论是它在该设置下帮助识别，身份抑制机制尚未得到支持。如果探针下降而词识别率也下降，则可能只是过度压缩。如果普通量化与语义区域同样有效，则不能把收益全部归因于区域的语义含义。上述结果都具有研究价值，应如实报告。

## 10 结论

手部信息和身体位置共同构成孤立手语识别的重要线索。已有研究已经提出身体部位关系、身体与手部归一化、位置量化、手部外观与语义身体区域融合，以及身份信息抑制方法。因此，单纯采用这些概念不足以形成新的贡献。

面向未见手语者的研究需要进一步区分三层证据：某种输入或系统能否识别手语；在受控条件下是否提高人员独立性能；提升是否确实伴随身份可预测性下降。对当前项目，最明确的推进方向是以可靠数据管线和简单基线为基础，比较连续位置、普通量化和语义区域的信息取舍，并通过人员隔离、受控消融与错误分析确定其适用条件。语义区域的价值应由这些证据支持，而不是由表示名称或设计动机预先决定。

## 参考文献

[1] Li D, Rodriguez C, Yu X, Li H. Word-level Deep Sign Language Recognition from Video: A New Large-scale Dataset and Methods Comparison. WACV, 2020. [CVF](https://openaccess.thecvf.com/content_WACV_2020/html/Li_Word-level_Deep_Sign_Language_Recognition_from_Video_A_New_Large-scale_WACV_2020_paper.html).

[2] Sincan O M, Junior J C S J, Escalera S, Keles H Y. ChaLearn LAP Large Scale Signer Independent Isolated Sign Language Recognition Challenge: Design, Results and Future Research. CVPR Workshops, 2021. [CVF](https://openaccess.thecvf.com/content/CVPR2021W/ChaLearn/html/Sincan_ChaLearn_LAP_Large_Scale_Signer_Independent_Isolated_Sign_Language_Recognition_CVPRW_2021_paper.html).

[3] Desai A, et al. ASL Citizen: A Community-Sourced Dataset for Advancing Isolated Sign Language Recognition. NeurIPS Datasets and Benchmarks, 2023. [正式论文](https://papers.nips.cc/paper/2023/file/f29cf8f8b4996a4a453ef366cf496354-Paper-Datasets_and_Benchmarks.pdf).

[4] Jin P, Li H, Yang J, et al. A large dataset covering the Chinese national sign language for dual-view isolated sign language recognition. Scientific Data, 2025, 12: 660. DOI: 10.1038/s41597-025-04986-x. [出版社](https://www.nature.com/articles/s41597-025-04986-x).

[5] Jiang S, Sun B, Wang L, Bai Y, Li K, Fu Y. Skeleton Aware Multi-Modal Sign Language Recognition. CVPR Workshops, 2021. [CVF](https://openaccess.thecvf.com/content/CVPR2021W/ChaLearn/papers/Jiang_Skeleton_Aware_Multi-Modal_Sign_Language_Recognition_CVPRW_2021_paper.pdf).

[6] Hu H, Zhao W, Zhou W, Wang Y, Li H. SignBERT: Pre-Training of Hand-Model-Aware Representation for Sign Language Recognition. ICCV, 2021. [CVF](https://openaccess.thecvf.com/content/ICCV2021/html/Hu_SignBERT_Pre-Training_of_Hand-Model-Aware_Representation_for_Sign_Language_Recognition_ICCV_2021_paper.html).

[7] Hu H, Zhao W, Zhou W, Li H. SignBERT+: Hand-model-aware Self-supervised Pre-training for Sign Language Understanding. IEEE TPAMI, 2023. 本文使用作者预印本。 [arXiv](https://arxiv.org/abs/2305.04868).

[8] Gruber I, Krnoul Z, Hruz M, Kanis J, Bohacek M. Mutual Support of Data Modalities in the Task of Sign Language Recognition. CVPR Workshops, 2021. [CVF](https://openaccess.thecvf.com/content/CVPR2021W/ChaLearn/html/Gruber_Mutual_Support_of_Data_Modalities_in_the_Task_of_Sign_CVPRW_2021_paper.html).

[9] Martínez-Camarena M, Oramas J, Montagud-Climent M, Tuytelaars T. Reasoning about Body-Parts Relations for Sign Language Recognition. arXiv:1607.06356, 2016. 扩展预印本；不将 2016 视为已核验的期刊发表年份。 [arXiv](https://arxiv.org/abs/1607.06356).

[10] Wu K, Li Z, Zhao W, Hu H, Zhou W, Li H. Cross-Modal Consistency Learning for Sign Language Recognition. CVPR Workshops, 2025. [CVF](https://openaccess.thecvf.com/content/CVPR2025W/SLRTP/html/Wu_Cross-Modal_Consistency_Learning_for_Sign_Language_Recognition_CVPRW_2025_paper.html).

[11] Boháček M, Hrúz M. Sign Pose-Based Transformer for Word-Level Sign Language Recognition. WACV Workshops, 2022. [CVF](https://openaccess.thecvf.com/content/WACV2022W/HADCV/papers/Bohacek_Sign_Pose-Based_Transformer_for_Word-Level_Sign_Language_Recognition_WACVW_2022_paper.pdf).

[12] Artiaga K, Kamila S, Afli H, Lynch C, Hasanuzzaman M. Rethinking Sign Language Translation: The Impact of Signer Dependence on Model Evaluation. Findings of EMNLP, 2025: 18379–18391. [ACL Anthology](https://aclanthology.org/2025.findings-emnlp.997/).

[13] Camgoz N C, Koller O, Hadfield S, Bowden R. Sign Language Transformers: Joint End-to-End Sign Language Recognition and Translation. CVPR, 2020. [CVF](https://openaccess.thecvf.com/content_CVPR_2020/papers/Camgoz_Sign_Language_Transformers_Joint_End-to-End_Sign_Language_Recognition_and_Translation_CVPR_2020_paper.pdf).

[14] Duarte A, et al. How2Sign: A Large-Scale Multimodal Dataset for Continuous American Sign Language. CVPR, 2021. [CVF](https://openaccess.thecvf.com/content/CVPR2021/html/Duarte_How2Sign_A_Large-Scale_Multimodal_Dataset_for_Continuous_American_Sign_Language_CVPR_2021_paper.html).

[15] Alyami S, Luqman H. CLIP-SLA: Parameter-Efficient CLIP Adaptation for Continuous Sign Language Recognition. CVPR Workshops, 2025. [CVF](https://openaccess.thecvf.com/content/CVPR2025W/SLRTP/papers/Alyami_CLIP-SLA_Parameter-Efficient_CLIP_Adaptation_for_Continuous_Sign_Language_Recognition_CVPRW_2025_paper.pdf).

[16] Rubaiyeat H A, Youssouf N, Hasan M K, Mahmud H. Transformer-based word level Bangla sign language recognition using relative quantization encoding. Scientific Reports, 2026, 16: 25259. [出版社](https://www.nature.com/articles/s41598-026-53835-3).

[17] Baytaş İ M, Erdoğan İ. Signer-independent sign language recognition with feature disentanglement. Turkish Journal of Electrical Engineering and Computer Sciences, 2024, 32(3): 420–435. 本文依据官方摘要，尚未取得全文。 [出版社](https://journals.tubitak.gov.tr/elektrik/vol32/iss3/5/).

[18] Varanasi A B, Sinha M, Dasgupta T. Isolated Sign Language Recognition via MediaPipe Landmarks: A Case Study On Indian Sign Language. CVPR Workshops, 2026. [CVF](https://openaccess.thecvf.com/content/CVPR2026W/MSLR/html/Varanasi_Isolated_Sign_Language_Recognition_via_MediaPipe_Landmarks_A_Case_Study_CVPRW_2026_paper.html).
