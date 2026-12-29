from numpy.testing import measure
import collections
import math
import os
import shutil
import pandas as pd
from mxnet import gluon, init, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l

npx.set_np()

#@save
d2l.DATA_HUB['cifar10_tiny'] = (d2l.DATA_URL + 'kaggle_cifar10_tiny.zip',
                                '2068874e4b9a9f0fb07ebe0ad2b29754449ccacd')

# 如果使用完整的Kaggle竞赛的数据集，设置demo为False
demo = True

if demo:
    data_dir = d2l.download_extract('cifar10_tiny')
else:
    data_dir = '../data/cifar-10/'


# 整理数据集
# 我们需要整理数据集来训练和测试模型。 首先，我们用以下函数读取CSV文件中的标签，它返回一个字典，该字典将文件名中不带扩展名的部分映射到其标签。
#@save
def read_csv_labels(fname):
    """读取fname来给标签字典返回一个文件名"""
    with open(fname, 'r') as f:
        # 跳过文件头行(列名)
        lines = f.readlines()[1:]
    tokens = [l.rstrip().split(',') for l in lines]
    return dict(((name, label) for name, label in tokens))

labels = read_csv_labels(os.path.join(data_dir, 'trainLabels.csv'))
print('# 训练样本 :', len(labels))
print('# 类别 :', len(set(labels.values())))

def copyfile(filename, target_dir):
    """Copy a file into a target directory."""
    os.makedirs(target_dir, exist_ok=True)
    shutil.copy(filename, target_dir)


# 从原始训练集中拆分出验证集, 整理后的路径train_valid_test/train | train_valid_test/valid
def reorg_train_valid(data_dir, labels, valid_ratio):
    """Split the validation set out of the original training set."""
    # The number of examples of the class that has the fewest examples in the
    # training dataset
    n = collections.Counter(labels.values()).most_common()[-1][1]
    # The number of examples per class for the validation set
    n_valid_per_label = max(1, math.floor(n * valid_ratio))
    label_count = {}
    for train_file in os.listdir(os.path.join(data_dir, 'train')):
        label = labels[train_file.split('.')[0]]
        fname = os.path.join(data_dir, 'train', train_file)
        copyfile(fname, os.path.join(data_dir, 'train_valid_test',
                                     'train_valid', label))
        if label not in label_count or label_count[label] < n_valid_per_label:
            copyfile(fname, os.path.join(data_dir, 'train_valid_test',
                                         'valid', label))
            label_count[label] = label_count.get(label, 0) + 1
        else:
            copyfile(fname, os.path.join(data_dir, 'train_valid_test',
                                         'train', label))
    return n_valid_per_label

# reorg_test 函数整理测试集目录结构，以便在预测阶段加载读取。
def reorg_test(data_dir):
    """Organize the testing set for data loading during prediction."""
    for test_file in os.listdir(os.path.join(data_dir, 'test')):
        copyfile(os.path.join(data_dir, 'test', test_file),
                 os.path.join(data_dir, 'train_valid_test', 'test',
                              'unknown'))

def reorg_cifar10_data(data_dir, valid_ratio):
    labels = read_csv_labels(os.path.join(data_dir, 'trainLabels.csv'))
    reorg_train_valid(data_dir, labels, valid_ratio)
    reorg_test(data_dir)

batch_size = 32 if demo else 128
valid_ratio = 0.1
reorg_cifar10_data(data_dir, valid_ratio)


# 我们使用图像增广来解决过拟合的问题。例如在训练中，我们可以随机水平翻转图像。
# 我们还可以对彩色图像的三个 RGB 通道执行标准化。下面，我们列出了其中一些可以调整的操作
transform_train = gluon.data.vision.transforms.Compose([
    # Scale the image up to a square of 40 pixels in both height and width
    gluon.data.vision.transforms.Resize(40),
    # Randomly crop a square image of 40 pixels in both height and width to
    # produce a small square of 0.64 to 1 times the area of the original
    # image, and then scale it to a square of 32 pixels in both height and
    # width
    gluon.data.vision.transforms.RandomResizedCrop(32, scale=(0.64, 1.0),
                                                   ratio=(1.0, 1.0)),
    gluon.data.vision.transforms.RandomFlipLeftRight(),
    gluon.data.vision.transforms.ToTensor(),
    # Standardize each channel of the image
    gluon.data.vision.transforms.Normalize([0.4914, 0.4822, 0.4465],
                                           [0.2023, 0.1994, 0.2010])])

# 在测试期间，我们只对图像执行标准化，以消除评估结果中的随机性。
transform_test = gluon.data.vision.transforms.Compose([
    gluon.data.vision.transforms.ToTensor(),
    gluon.data.vision.transforms.Normalize([0.4914, 0.4822, 0.4465],
                                           [0.2023, 0.1994, 0.2010])])

# 接下来读取由原始图像文件整理而成的数据集，每个样本包含一张图像和一个标签。
#
# ● 这四个数据集对应 Kaggle CIFAR-10 这类比赛的组织方式；目录 train_valid_test/
#   下每个子目录里，每个类别对应一个文件夹，ImageFolderDataset
#   会自动把子文件夹名当作类别标签。它们的用途如下：
#   ┌────────────────┬──────────────────────────────────┬────────────────────────────────────┐
#   │     数据集     │               内容               │                用途                │
#   ├────────────────┼──────────────────────────────────┼────────────────────────────────────┤
#   │                │                                  │ 调参阶段用来训练模型参数。每次梯度 │
#   │ train_ds       │ 训练集（有标签）                 │ 更新都基于它，通常还会配合图像增广 │
#   │                │                                  │ 。                                 │
#   ├────────────────┼──────────────────────────────────┼────────────────────────────────────┤
#   │                │ 验证集（有标签，与 train         │ 每个 epoch 训练完成后，用它评估模  │
#   │ valid_ds       │ 不重叠）                         │ 型并选择超参数，例如学习率、epoch  │
#   │                │                                  │ 数、增广策略。它不参与梯度更新。   │
#   ├────────────────┼──────────────────────────────────┼────────────────────────────────────┤
#   │                │ 由 train 和 valid                │ 超参数确定后，用它重新训练最终模型 │
#   │ train_valid_ds │ 合并得到（有标签）               │ 。因为多了一部分数据，通常泛化效果 │
#   │                │                                  │ 更好；之后不必再做验证。           │
#   ├────────────────┼──────────────────────────────────┼────────────────────────────────────┤
#   │                │ 测试集（无真实标签，通常放在一个 │ 最终模型训练好后，用它做预测并生成 │
#   │ test_ds        │  unknown                         │ 提交文件。不能拿它调参，也不能用它 │
#   │                │ 这类占位子目录里，标签没有意义） │ 评估模型，否则会造成信息泄露，也就 │
#   │                │                                  │ 是用测试集的信息影响模型选择。     │
#   └────────────────┴──────────────────────────────────┴────────────────────────────────────┘
#   典型流程就是 d2l 里展示的两步：
#   1. 调参阶段：用 train_ds 训练，用 valid_ds 验证，选出效果最好的训练配置。
#   2. 最终训练 + 预测：用 train_valid_ds 重新训练（把验证集也算进训练数据），再用 test_ds 做
#      predict，写出 CSV 提交。
#   所以 train_valid_ds 不是又一个独立的数据集，而是 train 和 valid
#   的并集，只有在调参结束、需要训练最终模型时才会用到。
train_ds, valid_ds, train_valid_ds, test_ds = [
    gluon.data.vision.ImageFolderDataset(
        os.path.join(data_dir, 'train_valid_test', folder))
    for folder in ['train', 'valid', 'train_valid', 'test']]

# 训练期间需要应用上面定义的全部图像增广操作；而在超参数调优期间使用验证集评估模型时，
# 则不应引入图像增广的随机性。在生成最终测试预测之前，我们会在合并后的训练集与验证集上重新训练模型，以充分利用全部带标签数据。
train_iter, train_valid_iter = [gluon.data.DataLoader(
    dataset.transform_first(transform_train), batch_size, shuffle=True)
    for dataset in (train_ds, train_valid_ds)]

valid_iter = gluon.data.DataLoader(
    valid_ds.transform_first(transform_test), batch_size, shuffle=False)

test_iter = gluon.data.DataLoader(
    test_ds.transform_first(transform_test), batch_size, shuffle=False)

# 定义模型
# 残差块
class Residual(nn.HybridBlock):
    def __init__(self, num_channels, use_1x1conv=False, strides=1):
        super(Residual, self).__init__()
        # No conv biases: the batch normalization after each conv removes them
        self.conv1 = nn.Conv2D(num_channels, kernel_size=3, padding=1,
                               strides=strides, use_bias=False)
        self.conv2 = nn.Conv2D(num_channels, kernel_size=3, padding=1,
                               use_bias=False)
        if use_1x1conv:
            self.conv3 = nn.Conv2D(num_channels, kernel_size=1,
                                   strides=strides, use_bias=False)
            self.bn3 = nn.BatchNorm()
        else:
            self.conv3 = None
        self.bn1 = nn.BatchNorm()
        self.bn2 = nn.BatchNorm()

    def forward(self, X):
        Y = npx.relu(self.bn1(self.conv1(X)))
        Y = self.bn2(self.conv2(Y))
        if self.conv3:
            X = self.bn3(self.conv3(X))
        return npx.relu(Y + X)

# 定义 ResNet-18 模型。
def resnet18(num_classes):
    net = nn.HybridSequential()
    net.add(nn.Conv2D(64, kernel_size=3, strides=1, padding=1,
                      use_bias=False),
            nn.BatchNorm(), nn.Activation('relu'))

    def resnet_block(num_channels, num_residuals, first_block=False):
        blk = nn.HybridSequential()
        for i in range(num_residuals):
            if i == 0 and not first_block:
                blk.add(Residual(num_channels, use_1x1conv=True, strides=2))
            else:
                blk.add(Residual(num_channels))
        return blk

    net.add(resnet_block(64, 2, first_block=True),
            resnet_block(128, 2),
            resnet_block(256, 2),
            resnet_block(512, 2))
    net.add(nn.GlobalAvgPool2D(), nn.Dense(num_classes))
    return net

# 在开始训练前，我们使用适合 ReLU 激活函数网络的 He 初始化（4.4.2.2 节）来初始化模型权重。
def get_net(devices):
    num_classes = 10
    net = resnet18(num_classes)
    net.initialize(ctx=devices, init=init.MSRAPrelu('in', 0))  # He
    return net

loss = gluon.loss.SoftmaxCrossEntropyLoss()

# 定义训练函数
def train(net, train_iter, valid_iter, num_epochs, lr, wd, devices, lr_period, lr_decay):
    trainer = gluon.Trainer(net.collect_params(), 'sgd',
                            {'learning_rate': lr, 'momentum': 0.9, 'wd': wd})
    num_batches, timer = len(train_iter), d2l.Timer()
    legend = ['train loss', 'train acc']
    if valid_iter is not None:
        legend.append('valid acc')
    animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs], legend=legend)

    for epoch in range(num_epochs):
        metric = d2l.Accumulator(3)
        if epoch > 0 and epoch % lr_period == 0:
            trainer.set_learning_rate(trainer.learning_rate * lr_decay)
        for i, (features, labels) in enumerate(train_iter):
            timer.start()
            l, acc = d2l.train_batch_ch13(
                    net, features, labels.astype('float32'), loss, trainer,
                    devices, d2l.split_batch)
            metric.add(l, acc, labels.shape[0])
            timer.stop()
            if (i + 1) % (num_batches // 5) == 0 or i == num_batches - 1:
                animator.add(epoch + (i + 1) / num_batches,
                             (metric[0] / metric[2], metric[1] / metric[2],
                              None))
        if valid_iter is not None:
            valid_acc = d2l.evaluate_accuracy_gpus(net, valid_iter, d2l.split_batch)
            animator.add(epoch + 1, (None, None, valid_acc))
    measures = (f'train loss {metric[0] / metric[2]:.3f}, '
                f'train acc {metric[1] / metric[2]:.3f}')
    if valid_iter is not None:
        measures += f', valid acc {valid_acc:.3f}'

    print(measures + f'\n{metric[2] * num_epochs / timer.sum():.1f}'
              f' examples/sec on {str(devices)}')

# 训练模型, 训练集和验证集合分开，用于超参数调整
devices, num_epochs, lr, wd = [d2l.try_gpu()], 20, 0.005, 5e-4
lr_period, lr_decay, net = 4, 0.9, get_net(devices)
# net.hybridize()
train(net, train_iter, valid_iter, num_epochs, lr, wd, devices, lr_period, lr_decay)


# 在获得具有超参数的满意的模型后，我们使用所有标记的数据（包括验证集）来重新训练模型并对测试集进行分类。
# net, preds = get_net(devices), []
# # net.hybridize()
# train(net, train_valid_iter, None, num_epochs, lr, wd, devices, lr_period, lr_decay)

# for X, _ in test_iter:
#     y_hat = net(X.as_in_context(devices[0]))
#     preds.extend(y_hat.argmax(axis=1).astype(int).asnumpy())
# sorted_ids = list(range(1, len(test_ds) + 1))
# sorted_ids.sort(key=lambda x: str(x))
# df = pd.DataFrame({'id': sorted_ids, 'label': preds})
# df['label'] = df['label'].apply(lambda x: train_valid_ds.synsets[x])
# df.to_csv('submission.csv', index=False)
