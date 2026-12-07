# 多视角 RGB 手型标定参考

目标：每位被试标定一次左右手各自的原生 MANO β，在 HO-Cap 正式跑批中固定使用；不引入深度，也不更换现有检测和三角化。当前左拇指在清晰视角上有可见偏差，单看三角化一致性不能完成验收。

| 参考 | 论文方法与公开实现 | 对当前项目的价值 |
| --- | --- | --- |
| HARP | [论文 §3.3](https://openaccess.thecvf.com/content/CVPR2023/papers/Karunratanakul_HARP_Personalized_Hand_Reconstruction_From_a_Monocular_RGB_Video_CVPR_2023_paper.pdf)以单目 RGB 视频优化全序列共享 MANO β 与逐帧姿态，并额外优化顶点和外观。[公开优化代码](https://github.com/korrawe/harp/blob/master/optimize_sequence.py#L166-L179)明确创建一个共享 `shape`，粗阶段有[轮廓损失及关节锚点](https://github.com/korrawe/harp/blob/master/optimize_sequence.py#L460-L493)。[默认配置](https://github.com/korrawe/harp/blob/master/utils/config_utils.py#L3-L26)及[模型加载代码](https://github.com/korrawe/harp/blob/master/utils/hand_model_utils.py)并非可直接用于原生左手的双手标定接口。 | 借用共享 β 和轮廓项，不搬入外观、逐顶点变形或单目相机估计；后两者与现有的输出约定不同。 |
| FreiHAND | [论文 §4.1](https://openaccess.thecvf.com/content_ICCV_2019/papers/Zimmermann_FreiHAND_A_Dataset_for_Markerless_Capture_of_Hand_Pose_and_ICCV_2019_paper.pdf)用同一时刻的已标定多视角 RGB，联合拟合可见 2D 点、可用 3D 点和分割/轮廓（含距离变换）。这一步针对每个采样的姿态和形状。[官方仓库](https://github.com/lmb-freiburg/freihand)公开的是数据查看和评测工具，未找到可直接复用的标注拟合入口。 | 借用相机固定、同帧共享姿态、只监督可见点和高质量轮廓的做法。对左拇指，可加少量人工核验的 RGB 指尖点，避免额外依赖相同检测误差。 |
| IdHandMesh | [论文 §3.4 式 (7)](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136650526.pdf)按学习到的图像置信度加权，在各图预测姿态固定时最小化共享 β 网格与单图预测网格的距离。[官方校准脚本](https://github.com/deyingk/PersonalizedHandMeshEstimation/blob/main/calibrate_from_shape_params.py#L37-L64)的主输出则直接平均预测 β，并用右手 MANO 生成静态模板。 | 它支持“标定一次，后续固定”的设计，但如果单图预测都有类似拇指偏差，仅聚合预测不能提供独立纠偏证据，不值得据此换掉目前中位数基线。 |
| Dynamic Multiview Refinement | [论文 §3.1–3.4](https://openaccess.thecvf.com/content/ICCV2023W/AMFG/papers/Karvounas_Dynamic_Multiview_Refinement_of_3D_Hand_Datasets_Using_Differentiable_Ray_ICCVW_2023_paper.pdf)正是标定 RGB 多视角、逐帧姿态和跨帧共享 β，不过还联合拟合纹理、光照并做可微光线追踪，需要已有的 3D 标注或可还原的初始化。查阅论文与[作者发布页](https://nkyriazis.github.io/publications/Karvounas2023)未确认可直接运行的官方代码。 | 提供联合建模依据，不建议为这次左拇指标定引入完整光线追踪。 |

[HOnnotate](https://github.com/shreyashampali/HOnnotate/blob/master/README.md)的公开入口针对单 RGB-D 相机，姿态阶段接收预先标好的 `betaFileName`，不能直接替换 RGB-only 标定。旧 EasyMocap 骨段方法保留作对照，不等价于直接在多路 RGB 上约束轮廓。

## 建议的小试验

1. 只动 `head_clip/01/clip_000` 的左手标定。使用 RGB、同步帧清单及内外参，抽取拇指清楚可见且姿态有变化的帧；已有 FAH 结果用于初始化，右手参数保持不变。
2. 在原生 `MANO_LEFT` 基底上用一组 β 拟合所有抽取帧，每个时刻共享一套姿态与平移，固定相机和尺度。先做“鲁棒 2D 重投影 + β 先验”的对照；再加少量人工核验的左拇指尖点、或可信手轮廓的局部距离项。低质、遮挡轮廓不强制拟合。先不加纹理和逐顶点形变，保证最终交付仍是一套普通 β。
3. 候选输出到新目录，不覆盖 `02_standard` 和现有 trial。`Basic_Joint_Accuracy_01`、`Severe_occlusion_01` 只做验收，冻结输入及 HO-Cap 拟合设置。比较左拇指尖在清晰视角的投影、其他四指与整手指标、有效覆盖率；仅在拇指改善且整手收益保住时替换左手。没有真实 3D 指尖标记时，不把三角化一致性当绝对精度。
