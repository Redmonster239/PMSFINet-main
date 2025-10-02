import os
import sys
import logging
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.nn.modules.loss import CrossEntropyLoss
import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader
import torch.backends.cudnn as cudnn
import random
import time

import numpy as np
from tqdm import tqdm
from medpy.metric import dc, hd95
from scipy.ndimage import zoom

from utils.utils import powerset
from utils.utils import DiceLoss, calculate_dice_percase, val_single_volume
from utils.dataset_ACDC import ACDCdataset, RandomGenerator
from test_ACDC import inference

from PMSFINet.Networks import PVT_PMSFINet

parser = argparse.ArgumentParser()
parser.add_argument('--encoder', default='PVT', help='Name of encoder: PVT or MERIT')
parser.add_argument('--skip_aggregation', default='additive',
                    help='Type of skip-aggregation: additive or concatenation')
parser.add_argument("--batch_size", default=6, help="batch size")
parser.add_argument("--lr", default=0.0001, help="learning rate")
parser.add_argument("--max_epochs", default=300)
parser.add_argument("--img_size", default=224)
parser.add_argument("--save_path", default="./model_pth/ACDC")
parser.add_argument("--n_gpu", default=1)
parser.add_argument("--checkpoint", default=None)
parser.add_argument("--list_dir", default="./data/ACDC/lists_ACDC")
parser.add_argument("--root_dir", default="./data/ACDC/")
parser.add_argument("--volume_path", default="./data/ACDC/test")
parser.add_argument("--z_spacing", default=10)
parser.add_argument("--num_classes", default=4)
parser.add_argument('--test_save_dir', default='./predictions', help='saving prediction as nii!')
parser.add_argument('--deterministic', type=int, default=1,
                    help='whether use deterministic training')
parser.add_argument('--seed', type=int,
                    default=2222, help='random seed')
args = parser.parse_args()

if not args.deterministic:
    cudnn.benchmark = True
    cudnn.deterministic = False
else:
    cudnn.benchmark = False
    cudnn.deterministic = True

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
torch.cuda.manual_seed(args.seed)

args.is_pretrain = True
args.exp = 'PVT_APFNet_SCA_w3_7_Run2_ACDC_' + str(args.img_size)
snapshot_path = "{}/{}/{}".format(args.save_path, args.exp, 'PVT_APFNet_SCA_w3_7_Run2_ACDC')
snapshot_path = snapshot_path + '_pretrain' if args.is_pretrain else snapshot_path
snapshot_path = snapshot_path + '_epo' + str(args.max_epochs) if args.max_epochs != 30 else snapshot_path
snapshot_path = snapshot_path + '_bs' + str(args.batch_size)
snapshot_path = snapshot_path + '_lr' + str(args.lr) if args.lr != 0.01 else snapshot_path
snapshot_path = snapshot_path + '_' + str(args.img_size)
snapshot_path = snapshot_path + '_s' + str(args.seed) if args.seed != 1234 else snapshot_path

if not os.path.exists(snapshot_path):
    os.makedirs(snapshot_path)

args.test_save_dir = os.path.join(snapshot_path, args.test_save_dir)
test_save_path = os.path.join(args.test_save_dir, args.exp)
if not os.path.exists(test_save_path):
    os.makedirs(test_save_path, exist_ok=True)

if args.encoder == 'PVT':

    net = PVT_PMSFINet(n_class=args.num_classes, img_size=args.img_size, k=11, padding=5, conv='mr', gcb_act='gelu',
                       skip_aggregation=args.skip_aggregation)
else:
    print('Implementation not found for this encoder. Exiting!')
    sys.exit()

if args.checkpoint:
    net.load_state_dict(torch.load(args.checkpoint))

train_dataset = ACDCdataset(args.root_dir, args.list_dir, split="train", transform=
transforms.Compose(
    [RandomGenerator(output_size=[args.img_size, args.img_size])]))
print("The length of train set is: {}".format(len(train_dataset)))
Train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
db_val = ACDCdataset(base_dir=args.root_dir, list_dir=args.list_dir, split="valid")
valloader = DataLoader(db_val, batch_size=1, shuffle=False)
db_test = ACDCdataset(base_dir=args.volume_path, list_dir=args.list_dir, split="test")
testloader = DataLoader(db_test, batch_size=1, shuffle=False)

if args.n_gpu > 1:
    net = nn.DataParallel(net)

net = net.cuda()
net.train()
ce_loss = CrossEntropyLoss()
dice_loss = DiceLoss(args.num_classes)
save_interval = 10
iterator = tqdm(range(0, args.max_epochs), ncols=70)
iter_num = 0

Loss = []
Test_Accuracy = []

Best_dcs = 0.80
Best_test_dcs = 0.80
Best_test_epoch = 0
logging.basicConfig(filename=snapshot_path + "/log.txt", level=logging.INFO,
                    format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
logging.info("----- Starting training -----")
logging.info(f"Total epochs: {args.max_epochs}")
logging.info(f"Batch size: {args.batch_size}")
logging.info(f"Learning rate: {args.lr}")
logging.info(f"Image size: {args.img_size}")
logging.info(f"Seed: {args.seed}")

max_iterations = args.max_epochs * len(Train_loader)
base_lr = args.lr
optimizer = optim.AdamW(net.parameters(), lr=base_lr, weight_decay=0.0001)


def val():
    logging.info("Validation ===>")
    dc_sum = 0
    metric_list = 0.0
    net.eval()
    for i, val_sampled_batch in enumerate(valloader):
        val_image_batch, val_label_batch = val_sampled_batch["image"], val_sampled_batch["label"]
        val_image_batch, val_label_batch = val_image_batch.squeeze(0).cpu().detach().numpy(), val_label_batch.squeeze(
            0).cpu().detach().numpy()
        x, y = val_image_batch.shape[0], val_image_batch.shape[1]
        if x != args.img_size or y != args.img_size:
            val_image_batch = zoom(val_image_batch, (args.img_size / x, args.img_size / y), order=3)
        val_image_batch = torch.from_numpy(val_image_batch).unsqueeze(0).unsqueeze(0).float().cuda()

        P = net(val_image_batch)

        val_outputs = 0.0
        for idx in range(len(P)):
            val_outputs += P[idx]

        val_outputs = torch.softmax(val_outputs, dim=1)
        val_outputs = torch.argmax(val_outputs, dim=1).squeeze(0)
        val_outputs = val_outputs.cpu().detach().numpy()

        if x != args.img_size or y != args.img_size:
            val_outputs = zoom(val_outputs, (x / args.img_size, y / args.img_size), order=0)
        else:
            val_outputs = val_outputs
        dc_sum += dc(val_outputs, val_label_batch[:])
    performance = dc_sum / len(valloader)
    return performance


l = [0, 1, 2, 3]
ss = [x for x in powerset(l)]
print(ss)

for epoch in iterator:
    net.train()
    train_loss = 0
    for i_batch, sampled_batch in enumerate(Train_loader):
        image_batch, label_batch = sampled_batch["image"], sampled_batch["label"]
        image_batch, label_batch = image_batch.type(torch.FloatTensor), label_batch.type(torch.FloatTensor)
        image_batch, label_batch = image_batch.cuda(), label_batch.cuda()

        P = net(image_batch)

        loss = 0.0
        lc1, lc2 = 0.3, 0.7

        for s in ss:
            iout = 0.0
            if (s == []):
                continue
            for idx in range(len(s)):
                iout += P[s[idx]]
            loss_ce = ce_loss(iout, label_batch[:].long())
            loss_dice = dice_loss(iout, label_batch, softmax=True)
            loss += (lc1 * loss_ce + lc2 * loss_dice)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        lr_ = base_lr
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr_

        iter_num = iter_num + 1
        if iter_num % 50 == 0:
            logging.info('iteration %d : loss : %f lr_: %f' % (iter_num, loss.item(), lr_))
            print('iteration %d : loss : %f lr_: %f' % (iter_num, loss.item(), lr_))
        train_loss += loss.item()

    # Log training loss for this epoch
    epoch_loss = train_loss / len(Train_loader)
    Loss.append(epoch_loss)
    logging.info('Epoch [%d/%d] : loss : %f' % (epoch + 1, args.max_epochs, epoch_loss))
    print('Epoch [%d/%d] : loss : %f' % (epoch + 1, args.max_epochs, epoch_loss))

    # Save last model
    save_model_path = os.path.join(snapshot_path, 'last.pth')
    torch.save(net.state_dict(), save_model_path)

    # Validation
    avg_dcs = val()
    logging.info('Epoch [%d/%d] validation mean_dice: %f (best: %f)' %
                 (epoch + 1, args.max_epochs, avg_dcs, Best_dcs))
    print('Epoch [%d/%d] validation mean_dice: %f (best: %f)' %
          (epoch + 1, args.max_epochs, avg_dcs, Best_dcs))

    # Testing after each epoch
    avg_test_dcs, avg_hd, avg_jacard, avg_asd = inference(args, net, testloader, args.test_save_dir)
    logging.info('Epoch [%d/%d] test mean_dice: %f (best test: %f at epoch %d)' %
                 (epoch + 1, args.max_epochs, avg_test_dcs, Best_test_dcs, Best_test_epoch + 1))
    print('Epoch [%d/%d] test mean_dice: %f (best test: %f at epoch %d)' %
          (epoch + 1, args.max_epochs, avg_test_dcs, Best_test_dcs, Best_test_epoch + 1))

    Test_Accuracy.append(avg_test_dcs)

    # Save best validation model
    if avg_dcs >= Best_dcs:
        Best_dcs = avg_dcs
        save_model_path = os.path.join(snapshot_path, 'best_val.pth')
        torch.save(net.state_dict(), save_model_path)
        logging.info("Saved best validation model at epoch %d with dice: %f" % (epoch + 1, Best_dcs))
        print("Saved best validation model at epoch %d with dice: %f" % (epoch + 1, Best_dcs))

    # Save best test model
    if avg_test_dcs >= Best_test_dcs:
        Best_test_dcs = avg_test_dcs
        Best_test_epoch = epoch
        save_model_path = os.path.join(snapshot_path, 'best_test.pth')
        torch.save(net.state_dict(), save_model_path)
        logging.info("Saved best test model at epoch %d with dice: %f" % (epoch + 1, Best_test_dcs))
        print("Saved best test model at epoch %d with dice: %f" % (epoch + 1, Best_test_dcs))

    # Save periodic models
    if (epoch + 1) % save_interval == 0:
        save_model_path = os.path.join(snapshot_path, f'epoch_{epoch + 1}.pth')
        torch.save(net.state_dict(), save_model_path)
        logging.info("Saved periodic model at epoch %d" % (epoch + 1))
        print("Saved periodic model at epoch %d" % (epoch + 1))

# Final model save
save_model_path = os.path.join(snapshot_path, f'final_epoch_{args.max_epochs}.pth')
torch.save(net.state_dict(), save_model_path)
logging.info("Saved final model after %d epochs" % args.max_epochs)
print("Saved final model after %d epochs" % args.max_epochs)

# Log best results
logging.info("----- Training completed -----")
logging.info(f"Best validation Dice: {Best_dcs:.4f}")
logging.info(f"Best test Dice: {Best_test_dcs:.4f} at epoch {Best_test_epoch + 1}")
print("----- Training completed -----")
print(f"Best validation Dice: {Best_dcs:.4f}")
print(f"Best test Dice: {Best_test_dcs:.4f} at epoch {Best_test_epoch + 1}")