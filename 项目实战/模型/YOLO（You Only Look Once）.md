框架性能对比：mAP（mean Average Precision）平均精度、FPS（每秒能处理的图片数）
将目标检测看作是一个**单一的回归问题，对整张图进行预测，从图像像素得到边界框坐标和类别概率**
# 1. yolo v1
input: $244*244$的图像
## 1.1 思想
1. 将一副图分成$S\times S$个网格（grid cell）。如果某个目标（object）中心落在一个网格中，该网格就负责预测目标。如果样本的bounding box中心落在网格中，就交给该网格预测
2. 每个网格预测B个bounding box，以及C个类别的分数。每个b-box还附带一个置信度（confidence）值

以Pascal VOC为例，S=7,B=2,C = 20
![[Pasted image 20240921131500.png|300]]
每个grid cell预测2个b-box，每个b-box包含五个参数`(x_center，y_center，w，h，confidence)`，再对网格预测20个类别的分数。综上是$5\times 2+20=30$个数值

经过v1网络最终得到张量`tensor.size=([7,7,30])` ，深度为30（即$7\times7$的网格上每个格子有30个数值）
注意：*v1中并没有使用anchor*，而是在每个ceil上预测b-box和分类
`x_center，y_center`：是当前cell的相对坐标，介于0-1。
`w，h`：也是相对于整个图像的高和宽，介于0-1。
`confidence = Pr（object）*IOU`：也可以简单地理解为IOU
1. `Pr（object）`：当存在目标时为1，不存在为0
2. 预测b-box和真实b-box的交并比（IOU）
**IoU：** 用于预测两个框的相似度
$$
J(A,B)=\frac{A\cap B}{A\cup B}
$$
![[Pasted image 20240921150909.png|250]]
最终预测得到的概率：$类别分数*confidence =Pr(class_i|Object)*confidence=Pr(class_i)*IOU$
## 1.2 网络
![[Pasted image 20240921140210.png]]
经过最后的`(3*3,1025)`的conv还需要经过展平处理(flatten)，才能输入fc（4096）
最后一个全连接层，$7*7*30=1470$，需要将其reshape成`(7,7,30)`的特征矩阵
## 1.3 损失函数
需要计算bounding box损失、confidence损失和classes损失，主要通过误差平方和进行计算。
# 2. yolo v2
相较v1：
1. 在每个conv层后添加了BN层，能提升mAP，由于提供了正则化操作可防止过拟合也就能移除dropout层。
2. 使用了`448*448`更高分辨率的分类器，提升了mAP
3. 使用基于锚框（anchor）的b-box预测，能简化b-box预测问题，并能使网络更易收敛
4. Dimension Cluster（聚类），对数据集所有b-box采用k-means聚类来获取anchor
### 2.1 anchor（锚框）
锚框用于对bounding box的预测。
它通常生成多个anchor，观察多个anchor中有无目标。
之后预测从包含目标的anchor到b-box的偏移。
- 对一张图生成许多锚框，计算锚框和真实边界框的IoU。并设定阈值，小于阈值的为背景，大于阈值的和最接近的真实边界框关联起来。
- 对所有锚框预测偏移量
- 选择目标的最大预测值，通过非极大值抑制（NMS）抑制同一目标类似冗余的预测边界框（两个锚框IoU大于阈值时舍去）
