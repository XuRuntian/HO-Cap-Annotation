# 多视角 MANO 拟合：可见性、置信度与鲁棒损失

当前问题是固定 `02_standard` 手型时，`Severe_occlusion_01` 的右手食指在 MANO 拟合后相对三角化关节持续偏离。这个偏离不是绝对 3D 真值误差，也不足以认定模糊视角、MANO 骨长或姿态正则中的哪一项是原因。现有流程使用三角化内点作为 2D 有效掩码，并保留 3D 关节、姿态正则和连续段平滑；FAH 适配器写出的 `detection_score` 是整手分数，不是逐关节的可见性或定位方差。见 [拟合代码](../hocap_annotation/rgb_hand_pipeline.py#L396)和 [FAH 适配器](../hocap_annotation/wrappers/fah_detector.py#L45)。

## 可直接参考的实现

| 来源 | 实际做法 | 对本项目的意义 |
| --- | --- | --- |
| [HOnnotate，CVPR 2020，式 (6)](https://openaccess.thecvf.com/content_CVPR_2020/papers/Hampali_HOnnotate_A_Method_for_3D_Annotation_of_Hand_and_Object_CVPR_2020_paper.pdf#page=3) | MANO 的 21 个关节逐相机投影，2D 残差平方乘对应关节热图峰值作为置信权重。其 Tukey 鲁棒项用于深度项，并非式 (6) 的 2D 项。 | 最接近所讨论的「一个视角的某根手指降权」；无需复制论文的 RGB-D、物体或联合优化部分。论文中的热图峰值不是 FAH 的整手分数，也未给出现成的 FAH 标定。 |
| [FreiHAND，ICCV 2019，§4.1 式 (4)](https://openaccess.thecvf.com/content_ICCV_2019/papers/Zimmermann_FreiHAND_A_Dataset_for_Markerless_Capture_of_Hand_Pose_and_ICCV_2019_paper.pdf) | 多视角 MANO 拟合的 2D 项只纳入各视角可见关节，另有 3D 关节以及形状、姿态等项。 | 支持把可见性作为「这条观测是否应参与」的依据，先人工标记少量样本即可做对照，不必先训练可见性模块。 |
| [EasyMocap 的 Keypoints2D 与 GMoF 源码](https://raw.githubusercontent.com/zju3dv/EasyMocap/master/myeasymocap/operations/loss.py) | 2D 投影项可使用观测置信度；Geman–McClure 实现以权重总和归一化，限制大残差的影响。代码在经逆内参归一化的相机平面计算投影项。 | 可参考「权重 × 鲁棒惩罚」的实现方式，不直接移植其阈值：当前 HO-Cap 在按图像宽高归一化的坐标中计算 2D 损失，尺度定义不同。 |
| [Learnable Triangulation，Iskakov 等，ICCV 2019](https://openaccess.thecvf.com/content_ICCV_2019/papers/Iskakov_Learnable_Triangulation_of_Human_Pose_ICCV_2019_paper.pdf) | 用学习出的相机×关节置信度对代数三角化加权。 | 是将来改变三角化时的参考；不是后端 MANO 拟合权重，也不必在当前对照中一起改。 |

## 先验证，再推广

1. 固定原 2D/3D 输入、`02_standard`、选帧、初始化和优化步数。在连续帧内，仅对人工判为模糊或遮挡的右手食指观测，把拟合用 2D 内点权重降到低值或零；不改三角化内点、3D 损失和其他手指权重。对照原始拟合，先确认干预能否修正清晰机位中的食指，而不是只让目标函数变小。
2. 核对可见视角的腕点和食指尖、其他指尖偏移及局部时间稳定性。可人工点少量清晰帧或用未参与本轮拟合的清晰视角辅助验证；稀疏 2D 对照不能充当完整 3D 真值。若效果稳定，再分别试「逐点权重」与「鲁棒损失」，不要同时改两项后归因给其中一项。注意有效权重为零的情况，并明确归一化如何改变 2D 和 3D 损失的相对量级。
3. 后续自动权重应是 `[帧, 相机, 手, 关节]`。可见性是能否观察，热图置信度是模型内部的可信程度，逆方差是从定位误差统计得到的精度权重，鲁棒损失则随当前残差施加影响限制。高置信或低残差不保证正确，多个视角也可能共享系统偏差；在清晰/模糊或可见/遮挡子集上验证逐关节分数能否预测独立误差，再把它用于生产。三角化目标与 2D 项来自同一批观测，不是独立证据。
4. 若把模糊观测降权仍无效，优先单独核对 FAH/MANO 指尖定义、固定手型的食指骨长以及姿态/时序正则。没有理由先给右手食指设永久的特权权重，也不需要为此新建一套检查工具。
