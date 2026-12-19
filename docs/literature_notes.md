# 文献记录

## 2026-11-30 Stage 0 工程模型依据

本轮选择单层、64 隐藏维度 GRU，仅用于小样本拟合、缺失／补位接口及保存恢复检查。输入为身体参考左右匹配后的手部图像相对 xyz（126 维）和逐点 mask（42 维），保留完整时间序列；按真实帧平均 GRU 输出后接 6 类分类头。身体坐标不进入模型，没有身体归一化、语义位置分支或手部外观输入。原始缺失由显式 mask 编码，时间补位通过打包变长序列排除。

GRU 的通用循环单元参考 Cho 等人的 [Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation（2014）](https://arxiv.org/abs/1406.1078)；实现接口核对 [PyTorch 2.14 GRU 文档](https://docs.pytorch.org/docs/2.14/generated/torch.nn.GRU.html)、[变长序列打包文档](https://docs.pytorch.org/docs/2.14/generated/torch.nn.utils.rnn.pack_padded_sequence.html) 和 [确定性设置文档](https://docs.pytorch.org/docs/2.14/notes/randomness.html)。这是通用模型的工程检查，不是复现该翻译系统、Gruber 手语系统或已确认的正式 SLR 基线，不构成方法创新。正式基线选择与受控表征比较仍待冻结。

2026-10-29：完成 Gruber 2021 本地英文原文精读，主文、图 1–8、表 1–2 和公式 1–3 已核对。完整阅读记录、原图、来源映射和证据动作 JSON 见 精读报告（本地 `outputs/paper_readings/gruber_20261029/reading-note.md`）。95.46% 是 17 模型集成测试成绩；开发集加入 VLE 的 0.38 个百分点增量不能隔离位置编码效应。后续方案需要分开比较硬规则、平滑固定区域、平滑可学习区域和软对称约束；时序 positional encoding 不等于可学习身体区域。公开实现的左右部位合并通道、缺手中性空间回退以及 `lower_face` 半径例外已重新核对，细节见既有代码阅读。上述均为文献分析与候选实验建议，没有变更研究协议或运行识别训练。

2026-09-30 首轮针对性查重：已找到直接重叠的先行研究，不能将“手部特征＋身体语义位置”“身体相对坐标/量化”或“去除 signer 信息”本身宣称为新方法。当前尚无完整方法定义或实验结果，也没有完成穷尽性系统综述。

后续每条文献记录标题、作者、年份、原始来源、数据集、signer 划分协议、输入表征、位置编码、可复现材料以及与当前假设的关系。明确区分论文结论、复现结果和本项目推测。

## 检索范围与边界

检索词覆盖 sign language recognition、body-relative hand position、semantic body regions、relative quantization、signer invariant、feature disentanglement，以及中文“手语识别 身体 语义区域 手形 位置”。以作者/机构论文、CVF、ACL Anthology 和期刊原文为依据；没有把论坛或聚合网页当成创新性证据。年份按论文标注，不按搜索引擎抓取日期。

本次足以否定宽泛的“无人做过”，不能证明一个尚未固定的细化组合不存在。所有下列方法均未在本项目复现，论文成绩不能和本项目直接比较。未核验的具体协议明确留待后续。

## 1. 最直接重叠：手部外观＋身体区域位置

Ivan Gruber, Zdeněk Krňoul, Marek Hrúz, Jakub Kanis, Matyáš Boháček. **Mutual Support of Data Modalities in the Task of Sign Language Recognition**, CVPR Workshops 2021. DOI: 10.1109/CVPRW53098.2021.00381。

- [CVF 原文](https://openaccess.thecvf.com/content/CVPR2021W/ChaLearn/papers/Gruber_Mutual_Support_of_Data_Modalities_in_the_Task_of_Sign_CVPRW_2021_paper.pdf)；[作者机构库](https://dspace.zcu.cz/items/73cfeeab-79a3-4882-bd9f-8777d0183c4a)。
- CVF 原文索引的图 6–8 与方法段落：手部图像 VLE 与位置向量拼接；15 个身体位置，每手对区域的接近程度构成向量，双手合计 30 维。区域包括嘴、下巴、胸部等，由身体/脸部点确定；指向手势时可使用食指尖定位。
- 数据包含 AUTSL；具体人员划分、各模态消融和代码版本尚待全文/代码逐项核验。本轮网页全文打开失败，依据 CVF 原始 PDF 的已索引方法文字以及机构书目核验，不声称通读全文。
- **关系：与我们“手部信息＋身体语义区域”直接重叠。软接近程度也已有先例，不能把软分配作为天然创新点。** 必须作为最接近对照，不能仅以换中文数据集来声称方法创新。
- 2026-10-26 公开代码补充核验：[阅读记录](gruber_location_code_reading.md)。固定版本 `8da15855185ae7bb873b43e1fbb8a465f8fb7f35` 使用固定比例矩形、半对角线归一的线性距离评分、点加权求和及每手总和归一化；waist 调用被注释。手中心实际为包围框中心，且合并阶段存在零分改成 0.01 的细节。已用合成坐标执行原几何函数和合并代码块，未复现完整识别流程；未确认公开版本与 2021 实验历史版本完全一致。

## 2. 身体相对位置与手形融合的早期研究

M. Martinez-Camarena, J. Oramas M., T. Tuytelaars. **Towards Sign Language Recognition Based on Body Parts Relations**, ICIP 2015。[作者机构 PDF](https://webserver.idlab.uantwerpen.be/~joramasmogrovejo/papers/martinezc_al-bodyPartsRelations-icip15.pdf)。

- 已读取方法：Kinect RGB-D，手形描述与手相对其他身体关节的差向量 RBPD；相对描述经训练集聚类量化，再作时序识别及融合。
- 评估含 ChaLearn Gestures 2013、MSRC-12；不能把所有评估都等同于我们所需的严格三组 signer 隔离，具体人员名单未核验。
- 关系：身体相对位置、手形融合和量化均非新概念；其连续差向量/学习字典不同于手工命名身体区域，但这是实现区别，不自动构成贡献。

## 3. 身体锚定与量化的近年研究

Husne Ara Rubaiyeat, Njayou Youssouf, Md. Kamrul Hasan, Hasan Mahmud. **Transformer-based word level Bangla sign language recognition using relative quantization encoding**, Scientific Reports 16, 25259, 2026（6 月 3 日发表）。[期刊原文](https://www.nature.com/articles/s41598-026-53835-3)。

- 已读取方法与划分段落：RQE 对关键点作生理参照定位及离散量化；含腕相对手指、身体参照和肩稳定变体 RQE-SF。并非直接等同于脸/胸等命名区域。
- BdSLW401：测试保留 S04/S08；验证从剩余人员的 signer-word 组合抽 trial，所以不能描述成训练、验证、测试人员三方互斥。另评估 WLASL 等数据，具体各数据协议尚待代码核验。
- 文中提供 [RQE 代码链接](https://github.com/hasanssl/RQE)，本轮未检查或复现代码。论文报告量化并非在所有规模/视角设置都改善，因此也不能预设其效果。
- **关系：与“舍弃几何细节以降低个体变化”的动机、相对坐标及量化消融高度相关。** 需比较几何量化与身体语义区域，而非仅比较有/无位置。

## 4. 去除手语者身份信息已有专门方法

İnci Meliha Baytaş, İpek Erdoğan. **Signer-independent sign language recognition with feature disentanglement**, Turkish Journal of Electrical Engineering and Computer Sciences 32(3), 420–435, 2024。[期刊原文页](https://journals.tubitak.gov.tr/elektrik/vol32/iss3/5/)。

- 已核验摘要：CNN/LSTM、对抗训练，身份分类输出的均匀分布 KL 正则，以及跨 signer 同词表征的 OT/MSE 约束；评估 BosphorusSign22k 和 AUTSL。具体划分和开源实现尚未核验。
- 关系：降低 signer 信息的研究目标本身已有先行工作；我们的几何表征设计若有价值，需要通过受控实验支持。

Ronglai Zuo, Brian Mak. **Improving Continuous Sign Language Recognition with Consistency Constraints and Signer Removal**, 2022 预印本。[作者预印本](https://arxiv.org/abs/2212.13023)。

- 已核验摘要：特征解耦的 signer removal，涉及 PHOENIX-2014-SI 等；任务是连续识别，不能直接等同于孤立词实验。正文/代码未复现。

## 5. 发音位置分类和中文身体区域编码

**Recognition of Static Features in Sign Language Using Key-Points**, LREC Sign Language Workshop 2020。[ACL 书目](https://aclanthology.org/2020.signlang-1.20/)，[全文](https://aclanthology.org/2020.signlang-1.20.pdf)。

- 已读取全文相关段落：OpenPose 点用于手形、掌向和发音位置分类；涉及希腊/丹麦手语，33 类位置。它预测音系属性，不能把相关准确率当作词识别准确率；严格人员隔离仍需核验。

**面向信息处理的中国手语音系学标注加工规范**, CCL 2025。[ACL 原文入口](https://aclanthology.org/2025.ccl-1.28/)。

- 已核验原始索引摘要/方法片段，包含位置代码如 TMC（躯干中部中心）。这是标注规范层面的相关工作，不是已验证的跨 signer 识别方法。本轮未完成全文评审。
- 关系：将身体位置编码为有名字的区域已有语言学/标注基础；区域定义应参考先行规范，不以随意分区作为创新证据。

## 对本项目的建议（尚未改变实验协议）

候选问题缩小为：在同一手部输入、模型容量与严格 signer 隔离下，身体语义区域相较连续归一化坐标和普通量化，是否更好地兼顾词义区分与身份信息抑制？这只是待查证、待实验的问题，并非确认的文献空白。

先核对并复现最接近的 Gruber 位置向量分支和 RQE 类表征，再决定是否有必要开发新区域规则。后续可检查区域粒度、缺失鲁棒性、位置相近词的损失，并设计身份探针；探针须控制词类、容量和样本量，识别率降低本身不证明身份信息消失。换数据集、加 mask、增加消融或测身份探针都不能单独保证创新。

现有数据审计与提取代码仍可复用；不必推倒重来，但应先修正创新性定位，再扩大训练投入。
