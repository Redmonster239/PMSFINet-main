import os
import numpy as np
import argparse
from datetime import datetime
import logging
import time
import json

import torch
import torch.nn.functional as F
from torch.autograd import Variable

import matplotlib.pyplot as plt

from PMSFINet.Networks import PVT_PMSFINet

from utils.dataloader import get_loader, test_dataset
from utils.utils import clip_gradient, adjust_lr, AvgMeter
from utils.utils import powerset

from ptflops import get_model_complexity_info
from torchsummaryX import summary


# Setup logging
def setup_logging(model_name):
    log_dir = f"./model_pth/{model_name}"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    log_file = os.path.join(log_dir, "log.txt")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return log_file


# Initialize best results tracker
class BestResultsTracker:
    def __init__(self):
        self.best_dice = 0
        self.best_epoch = 0
        self.best_metrics = {}
        self.train_start_time = None

    def update(self, current_dice, current_metrics, epoch):
        if current_dice > self.best_dice:
            self.best_dice = current_dice
            self.best_epoch = epoch
            self.best_metrics = current_metrics.copy()
            logging.info(f"New best Dice score: {current_dice:.4f} at epoch {epoch}")
            return True
        return False

    def get_summary(self, total_epochs):
        if not self.train_start_time:
            return ""

        training_time = time.time() - self.train_start_time
        return {
            "best_dice": self.best_dice,
            "best_epoch": self.best_epoch,
            "training_time_seconds": training_time,
            "avg_epoch_time": training_time / total_epochs,
            "metrics": self.best_metrics
        }


# Initialize best results tracker
best_tracker = BestResultsTracker()

l = [0, 1, 2, 3]
ss = [x for x in powerset(l)]
ss = [[0], [1], [2], [3]]
print(ss)


def structure_loss(pred, mask):
    weit = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduce='none')
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))

    pred = torch.sigmoid(pred)
    inter = ((pred * mask) * weit).sum(dim=(2, 3))
    union = ((pred + mask) * weit).sum(dim=(2, 3))
    wiou = 1 - (inter + 1) / (union - inter + 1)

    return (wbce + wiou).mean()


def test(model, path, dataset):
    data_path = os.path.join(path, dataset)
    image_root = '{}/images/'.format(data_path)
    gt_root = '{}/masks/'.format(data_path)
    model.eval()
    num1 = len(os.listdir(gt_root))
    test_loader = test_dataset(image_root, gt_root, args.img_size)
    DSC = 0.0
    for i in range(num1):
        image, gt, name = test_loader.load_data()
        gt = np.asarray(gt, np.float32)
        gt /= (gt.max() + 1e-8)
        image = image.cuda()

        res1, res2, res3, res4 = model(image)  # forward

        res = F.upsample(res1 + res2 + res3 + res4, size=gt.shape, mode='bilinear', align_corners=False)
        res = res.sigmoid().data.cpu().numpy().squeeze()
        res = (res - res.min()) / (res.max() - res.min() + 1e-8)

        # eval Dice
        input = res >= 0.5
        target = np.array(gt >= 0.5)
        N = gt.shape
        smooth = 1
        input_flat = np.reshape(input, (-1))
        target_flat = np.reshape(target, (-1))
        intersection = (input_flat * target_flat)
        dice = (2 * intersection.sum() + smooth) / (input.sum() + target.sum() + smooth)
        dice = '{:.4f}'.format(dice)
        dice = float(dice)
        DSC = DSC + dice

    return DSC / num1, num1


def train(train_loader, model, optimizer, epoch, test_path, model_name='PVT-APFNet'):
    model.train()
    global best
    global total_train_time
    time_before_epoch_start = time.time()
    size_rates = [0.75, 1, 1.25]
    loss_record = AvgMeter()

    for i, pack in enumerate(train_loader, start=1):
        for rate in size_rates:
            optimizer.zero_grad()

            # ---- data prepare ----
            images, gts = pack
            images = Variable(images).cuda()
            gts = Variable(gts).cuda()

            # ---- rescale ----
            trainsize = int(round(args.img_size * rate / 32) * 32)
            if rate != 1:
                images = F.upsample(images, size=(trainsize, trainsize), mode='bilinear', align_corners=True)
                gts = F.upsample(gts, size=(trainsize, trainsize), mode='bilinear', align_corners=True)

            # ---- forward ----
            P = model(images)

            loss = 0.0

            for s in ss:
                iout = 0.0
                if (s == []):
                    continue
                for idx in range(len(s)):
                    iout += P[s[idx]]
                loss += structure_loss(iout, gts)

            # ---- backward ----
            loss.backward()
            clip_gradient(optimizer, args.clip)
            optimizer.step()
            # ---- recording loss ----
            if rate == 1:
                loss_record.update(loss.data, args.batchsize)

        # ---- train visualization ----
        if i % 50 == 0 or i == total_step:
            logging.info('Epoch [{:03d}/{:03d}], Step [{:04d}/{:04d}], loss: {:0.4f}'.format(
                epoch, args.epoch, i, total_step, loss_record.show()))

    time_after_epoch_end = time.time()
    epoch_time = time_after_epoch_end - time_before_epoch_start
    total_train_time += epoch_time
    logging.info(f'Epoch {epoch} completed in {epoch_time:.2f} seconds')
    logging.info(f'Total training time: {total_train_time:.2f} seconds')

    # save model
    save_path = (args.train_save)
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    torch.save(model.state_dict(), save_path + '' + model_name + '-last.pth')

    # Validation and best model tracking
    if (epoch + 1) % 1 == 0:
        dataset_metrics = {}
        total_dice = 0
        total_images = 0

        for dataset in ['CVC-ClinicDB', 'Kvasir', 'CVC-ColonDB', 'CVC-300']:
            dataset_dice, n_images = test(model, test_path, dataset)
            total_dice += (n_images * dataset_dice)
            total_images += n_images
            dataset_metrics[dataset] = dataset_dice
            dict_plot[dataset].append(dataset_dice)

        meandice = total_dice / total_images
        dict_plot['test'].append(meandice)
        dataset_metrics['mean_dice'] = meandice

        # Log validation results
        logging.info(f"Validation results - Epoch {epoch}:")
        for dataset, dice in dataset_metrics.items():
            if dataset != 'mean_dice':
                logging.info(f"{dataset}: {dice:.4f}")
        logging.info(f"Mean Dice: {meandice:.4f}")

        # Update best results
        if best_tracker.update(meandice, dataset_metrics, epoch):
            torch.save(model.state_dict(), save_path + '' + model_name + '-best.pth')
            # Save best metrics to file
            with open(os.path.join(save_path, 'best_metrics.json'), 'w') as f:
                json.dump({
                    'epoch': epoch,
                    'dice': meandice,
                    'metrics': dataset_metrics
                }, f, indent=4)


if __name__ == '__main__':
    dict_plot = {'CVC-ClinicDB': [], 'Kvasir': [], 'CVC-ColonDB': [], 'CVC-300': [], 'test': []}
    name = ['CVC-ClinicDB', 'Kvasir', 'CVC-ColonDB', 'CVC-300', 'test']

    ##################model_name#############################
    model_name = 'Polyp_MFIUNet_img_size352bs4_Run1'

    # Setup logging
    log_file = setup_logging(model_name)
    logging.info(f"Training log will be saved to: {log_file}")
    logging.info(f"Starting training for model: {model_name}")
    best_tracker.train_start_time = time.time()

    parser = argparse.ArgumentParser()
    parser.add_argument('--encoder', type=str, default='PVT', help='Name of encoder: PVT or MERIT')
    parser.add_argument('--skip_aggregation', type=str, default='additive',
                        help='Type of skip-aggregation: additive or concatenation')
    parser.add_argument('--epoch', type=int, default=200, help='epoch number')
    parser.add_argument('--lr', type=float, default=1e-4, help='learning rate')
    parser.add_argument('--optimizer', type=str, default='AdamW', help='choosing optimizer AdamW or SGD')
    parser.add_argument('--augmentation', default=False, help='choose to do random flip rotation')
    parser.add_argument('--batchsize', type=int, default=24, help='training batch size')
    parser.add_argument('--img_size', type=int, default=224, help='training dataset size')
    parser.add_argument('--clip', type=float, default=0.5, help='gradient clipping margin')
    parser.add_argument('--decay_rate', type=float, default=0.1, help='decay rate of learning rate')
    parser.add_argument('--decay_epoch', type=int, default=300, help='every n epochs decay learning rate')
    parser.add_argument('--train_path', type=str, default='./data/polypSize/TrainDataset/', help='path to train dataset')
    parser.add_argument('--test_path', type=str, default='./data/polypSize/TestDataset/',
                        help='path to testing Kvasir dataset')
    parser.add_argument('--train_save', type=str, default='./model_pth/' + model_name + '/')

    args = parser.parse_args()

    # Log configuration
    logging.info("Training Configuration:")
    for arg in vars(args):
        logging.info(f"{arg}: {getattr(args, arg)}")

    # ---- build models ----
    if args.encoder == 'PVT':
        # model = APFNet(class_num=1)
        model = PVT_PMSFINet(n_class=1, img_size=args.img_size, k=11, padding=5, conv='mr', gcb_act='gelu',
                           skip_aggregation=args.skip_aggregation)
    else:
        logging.error('Implementation not found for this encoder. Exiting!')
        # sys.exit()
        print('Implementation not found for this encoder')

    logging.info('Model %s created' % (args.encoder + '-GCASCADE: '))
    model.cuda()

    macs, params = get_model_complexity_info(model, (3, args.img_size, args.img_size), as_strings=True,
                                             print_per_layer_stat=True, verbose=True)
    logging.info('{:<30}  {:<8}'.format('Computational complexity: ', macs))
    logging.info('{:<30}  {:<8}'.format('Number of parameters: ', params))

    best = 0
    params = model.parameters()

    if args.optimizer == 'AdamW':
        optimizer = torch.optim.AdamW(params, args.lr, weight_decay=1e-4)
    else:
        optimizer = torch.optim.SGD(params, args.lr, weight_decay=1e-4, momentum=0.9)
    logging.info(f"Optimizer: {optimizer}")

    image_root = '{}/images/'.format(args.train_path)
    gt_root = '{}/masks/'.format(args.train_path)

    train_loader = get_loader(image_root, gt_root, batchsize=args.batchsize, trainsize=args.img_size,
                              shuffle=True, augmentation=args.augmentation)
    total_step = len(train_loader)

    logging.info("#" * 20 + " Start Training " + "#" * 20)
    total_train_time = 0

    for epoch in range(1, args.epoch):
        adjust_lr(optimizer, args.lr, epoch, args.decay_rate, args.decay_epoch)
        train(train_loader, model, optimizer, epoch, args.test_path, model_name=model_name)

    # Final summary
    avg_epoch_time = total_train_time / (args.epoch - 1)
    logging.info(f'Average epoch time: {avg_epoch_time:.2f} seconds')

    # Save best results summary
    summary = best_tracker.get_summary(args.epoch - 1)
    logging.info("\n=== TRAINING SUMMARY ===")
    logging.info(f"Best Dice score: {summary['best_dice']:.4f} at epoch {summary['best_epoch']}")
    logging.info(f"Total training time: {summary['training_time_seconds']:.2f} seconds")
    logging.info(f"Average epoch time: {summary['avg_epoch_time']:.2f} seconds")

    # Save summary to file
    with open(os.path.join(args.train_save, 'training_summary.json'), 'w') as f:
        json.dump(summary, f, indent=4)

    logging.info("Training completed!")