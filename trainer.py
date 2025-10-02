import argparse
import logging
import os
import random
import sys
import time
import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from tensorboardX import SummaryWriter
from torch.nn.modules.loss import CrossEntropyLoss
from torch.utils.data import DataLoader
from torchvision import transforms
from torch.cuda.amp import GradScaler, autocast

from utils.dataset_synapse import Synapse_dataset, RandomGenerator
from utils.misc import CrossEntropyLoss2d
from utils.utils import powerset
from utils.utils import one_hot_encoder
from utils.utils import DiceLoss
from utils.utils import val_single_volume

import torch
import torch.nn as nn
import torch.nn.functional as F


# CrossEntropyLoss2d定义
class CrossEntropyLoss2d(nn.Module):
    def __init__(self, weight=None):
        super(CrossEntropyLoss2d, self).__init__()
        self.loss_fn = nn.CrossEntropyLoss(weight=weight)

    def forward(self, inputs, targets):
        return self.loss_fn(inputs, targets)


# Dice Loss定义
def dice_loss(pred, target, smooth=1e-6):
    """
    Dice loss for multi-class segmentation.
    pred: Predicted tensor (B, C, H, W)
    target: Ground truth tensor (B, H, W)
    smooth: Smoothing factor to avoid division by zero
    """
    device = pred.device  # 获取预测张量所在设备
    pred = F.softmax(pred, dim=1)  # 对模型输出做 softmax
    target_onehot = torch.eye(pred.size(1), device=device)[target.long()]  # one-hot 编码并确保在相同设备上
    target_onehot = target_onehot.permute(0, 3, 1, 2)  # 调整形状以匹配预测张量

    intersection = torch.sum(pred * target_onehot, dim=(2, 3))  # 计算交集
    union = torch.sum(pred, dim=(2, 3)) + torch.sum(target_onehot, dim=(2, 3))  # 计算并集

    dice = (2 * intersection + smooth) / (union + smooth)  # Dice 系数
    return 1 - dice.mean()  # 返回 Dice 损失



# CombinedLoss定义
class CombinedLoss(nn.Module):
    def __init__(self, weight=None, lc1=0.1, lc2=0.9):
        super(CombinedLoss, self).__init__()
        self.ce_loss = CrossEntropyLoss2d(weight=weight)
        self.dice_loss = dice_loss
        self.lc1 = lc1  # 权重调整
        self.lc2 = lc2

    def forward(self, inputs, targets):
        loss_ce = self.ce_loss(inputs, targets)
        loss_dice = self.dice_loss(inputs, targets)
        loss = self.lc1 * loss_ce + self.lc2 * loss_dice
        return loss


def inference(args, model, best_performance):
    db_test = Synapse_dataset(base_dir=args.volume_path, split="test_vol", list_dir=args.list_dir, nclass=args.num_classes)
    
    testloader = DataLoader(db_test, batch_size=1, shuffle=False, num_workers=1)
    logging.info("{} test iterations per epoch".format(len(testloader)))
    model.eval()
    metric_list = 0.0
    for i_batch, sampled_batch in tqdm(enumerate(testloader)):
        h, w = sampled_batch["image"].size()[2:]
        image, label, case_name = sampled_batch["image"], sampled_batch["label"], sampled_batch['case_name'][0]
        metric_i = val_single_volume(image, label, model, classes=args.num_classes, patch_size=[args.img_size, args.img_size],
                                      case=case_name, z_spacing=args.z_spacing)
        metric_list += np.array(metric_i)
    metric_list = metric_list / len(db_test)
    performance = np.mean(metric_list, axis=0)
    logging.info('Testing performance in val model: mean_dice : %f, best_dice : %f' % (performance, best_performance))
    return performance

def trainer_synapse(args, model, snapshot_path):
    """
    在Sybapse数据集上训练
    args: 命令行参数
    model: 要训练的模型
    snapshot_path: 保存训练日志和模型快照的路径
    """
    # 配置日志记录到文件并输出到控制台
    logging.basicConfig(filename=snapshot_path + "/log.txt", level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))

    # 设置基础学习率，类别数和批量大小
    base_lr = args.base_lr
    num_classes = args.num_classes
    batch_size = args.batch_size * args.n_gpu

    # 初始化训练数据集并打印数据集长度
    db_train = Synapse_dataset(base_dir=args.root_path, list_dir=args.list_dir, split="train", nclass=args.num_classes,
                               transform=transforms.Compose(
                                   [RandomGenerator(output_size=[args.img_size, args.img_size])]))
    print("The length of train set is: {}".format(len(db_train)))

    # 设置随机种子以确保可重复性
    def worker_init_fn(worker_id):
        random.seed(args.seed + worker_id)

    # 初始化训练数据集的数据加载器
    trainloader = DataLoader(db_train, batch_size=batch_size, shuffle=True, num_workers=8, pin_memory=True,
                             worker_init_fn=worker_init_fn)
    # 如果GPU>1，使用DataParallel进行多GPU并行计算
    if args.n_gpu > 1:
        model = nn.DataParallel(model)
    model.train()  # 设置为训练模式
    ce_loss = CrossEntropyLoss()  #初始化交叉损失熵和dice损失函数
    dice_loss = DiceLoss(num_classes)

    optimizer = optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.0001)  # 初始化AdamW优化器
    writer = SummaryWriter(snapshot_path + '/log')   # 初始化TensorBoard用于日志记录
    iter_num = 0           # 设置迭代次数和最大迭代次数
    max_epoch = args.max_epochs
    max_iterations = args.max_epochs * len(trainloader)
    logging.info("{} iterations per epoch. {} max iterations ".format(len(trainloader), max_iterations))
    best_performance = 0.0 #0.83191 #0.0  初始化最佳性能指标
    iterator = tqdm(range(max_epoch), ncols=70)

    # 生成所有可能的子模型组合
    l = [0, 1, 2, 3]
    # # l = [0]
    ss = [x for x in powerset(l)]
    # # ss = [[0],[1],[2],[3]]
    # # s = [0]
    #
    print(ss)
    # 初始化 CombinedLoss
    # combined_loss = CombinedLoss(weight=None, lc1=0.2, lc2=0.8)


    # 开始循环训练
    for epoch_num in iterator:
        # 循环遍历数据集中的批次
        for i_batch, sampled_batch in enumerate(trainloader):
            image_batch, label_batch = sampled_batch['image'], sampled_batch['label']
            image_batch, label_batch = image_batch.cuda(), label_batch.squeeze(1).cuda()  # 将数据移动到GPU
           
            P = model(image_batch)  # 模型前向传播


            # 计单张预测图损失
            loss = 0.0    # 初始化总损失
            # loss_ce = ce_loss(P, label_batch.long())  # 交叉熵损失
            # loss_dice = dice_loss(P, label_batch, softmax=True)  # Dice 损失
            lc1, lc2 = 0.1, 0.9
            # loss = lc1 * loss_ce + lc2 * loss_dice  # 总损失
            # 计算损失
            # loss = combined_loss(P, label_batch)  # 使用结合损失函数



            # 计算所有模型的组合损失
            for s in ss:
                iout = 0.0
                if(s==[]):
                    continue
                for idx in range(len(s)):
                    iout += P[s[idx]]
                loss_ce = ce_loss(iout, label_batch[:].long())
                loss_dice = dice_loss(iout, label_batch, softmax=True)
                loss += (lc1 * loss_ce + lc2 * loss_dice)
            # 计算一张输出图的损失


            # 反向传播和优化器步进
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            #lr_ = base_lr * (1.0 - iter_num / max_iterations) ** 0.9 # we did not use this
            lr_ = base_lr   # 设置学习率
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr_

            iter_num = iter_num + 1  # 更新迭代次数 记录学习率和总损失
            writer.add_scalar('info/lr', lr_, iter_num)
            writer.add_scalar('info/total_loss', loss, iter_num)
            

            if iter_num % 50 == 0:      # 每50次迭代记录损失和学习率
                logging.info('iteration %d, epoch %d : loss : %f, lr: %f' % (iter_num, epoch_num, loss.item(), lr_))
             
        logging.info('iteration %d, epoch %d : loss : %f, lr: %f' % (iter_num, epoch_num, loss.item(), lr_))
        
        save_mode_path = os.path.join(snapshot_path, 'last.pth')    # 保存最新模型权重
        torch.save(model.state_dict(), save_mode_path)

        # 如果模型性能有提升，测评并保存模型
        performance = inference(args, model, best_performance)
        
        save_interval = 50

        if(best_performance <= performance):
            best_performance = performance
            save_mode_path = os.path.join(snapshot_path, 'best.pth')
            torch.save(model.state_dict(), save_mode_path)
            logging.info("save model to {}".format(save_mode_path))

        # 定期保存模型
        if (epoch_num + 1) % save_interval == 0:
            save_mode_path = os.path.join(snapshot_path, 'epoch_' + str(epoch_num) + '.pth')
            torch.save(model.state_dict(), save_mode_path)
            logging.info("save model to {}".format(save_mode_path))
        # 如果完成最后一个epoch，则保存模型
        if epoch_num >= max_epoch - 1:
            save_mode_path = os.path.join(snapshot_path, 'epoch_' + str(epoch_num) + '.pth')
            torch.save(model.state_dict(), save_mode_path)
            logging.info("save model to {}".format(save_mode_path))
            iterator.close()
            break

    writer.close()
    return "Training Finished!"



