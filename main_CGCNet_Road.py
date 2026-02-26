# -*- coding: utf-8 -*-
from __future__ import division
from __future__ import print_function
from __future__ import absolute_import

import cv2
import os
from time import time
from tqdm import tqdm
import numpy as np

import torch
import torch.nn as nn
import torch.utils.data as data
from torch.autograd import Variable as V

# networks中定义了模型。导入模型
# from networks.cenet import CE_Net_
# 导入自己的模型
# from networks.our_net import CE_attention_Net_
import sys
sys.path.append('./networks')
from networks.CGCNet import CGCNet
from networks.RCFSNet import RCFSNet
from networks.DLinkNet import DinkNet34
from networks.Nlinknet import NLinkNet34
from networks.deeplabv3plus import DeepLabv3_plus
from networks.DBRANet import DBRANet
from networks.MACUNet import MACUNet
from networks.Linknet import LinkNet34
# framework：保存基本框架，测试图像，进行训练，导入保存的模型等功能的函数
from framework import MyFrame
# loss：定义损失函数，diceloss， 多类的diceloss，focalloss等
from loss import dice_bce_loss, focal_tversky_loss
# data ：定义数据，定义数据的导入，数据的扩增函数
from data import ImageFolder
from src.preprocessing import preprocess_pipeline
from src.post_processing import refine_mask
from src.topology import skeletonize_mask, construct_graph, compute_degrees
from src.scripts.visualize_results import visualize_pipeline
# 可视化工具
# from Visualizer import Visualizer

# 定义超参数，图像大小，图像的
import Constants

###########修改使用的显卡
# Please specify the ID of graphics cards that you want to use
os.environ['CUDA_VISIBLE_DEVICES'] = "0"


def CE_Net_Train():
    NAME = 'D-CGCNet' + Constants.ROOT.split('/')[-1]

    print(NAME)
    # run the Visdom
    # viz = Visualizer(env=NAME)

    solver = MyFrame(CGCNet, dice_bce_loss, 2e-4)
    # solver.load('./weights/CGCNet-FFM_CSAM_onlyMP_2.th')
    if torch.cuda.is_available():
        batchsize = torch.cuda.device_count() * Constants.BATCHSIZE_PER_CARD
    else:
        batchsize = Constants.BATCHSIZE_PER_CARD
    # For different 2D medical image segmentation tasks, please specify the dataset which you use
    # for examples: you could specify "dataset = 'DRIVE' " for retinal vessel detection.

    # Limit dataset to first 1000 images and masks
    dataset = ImageFolder(root_path=Constants.ROOT, datasets='DeepGlobe_Flat')
    if hasattr(dataset, '__getitem__') and hasattr(dataset, '__len__'):
        class LimitedDataset(torch.utils.data.Dataset):
            def __init__(self, base_dataset, limit=1000):
                self.base_dataset = base_dataset
                self.limit = min(limit, len(base_dataset))
            def __len__(self):
                return self.limit
            def __getitem__(self, idx):
                return self.base_dataset[idx]
        dataset = LimitedDataset(dataset, limit=1000)

    data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batchsize,
        shuffle=True,
        num_workers=0)

    # start the logging files
    mylog = open('logs/' + NAME + '.log', 'w')
    tic = time()

    no_optim = 0
    total_epoch = Constants.TOTAL_EPOCH
    train_epoch_best_loss = Constants.INITAL_EPOCH_LOSS
    iters_per_epoch = len(dataset) // batchsize
    for epoch in range(1, total_epoch + 1):
        data_loader_iter = iter(data_loader)
        train_epoch_loss = 0
        index = 0

        pbar = tqdm(enumerate(data_loader), total=iters_per_epoch,
                    desc=f"Epoch: [{epoch + 1}/{total_epoch + 1}] Iter: [{0}/{iters_per_epoch}] LR: {solver.old_lr:.8f} Loss: {train_epoch_loss:.8f}")


        for iters, (img, mask) in pbar:
            # Preprocess the batch
            img_np_batch = img.cpu().numpy().transpose(0, 2, 3, 1)  # [B, H, W, C]
            img_pre_list = [preprocess_pipeline(im, size=Constants.Image_size, augment_data=True) for im in img_np_batch]
            img_pre_batch = torch.stack(img_pre_list)  # [B, C, H, W]
            solver.set_input(img_pre_batch, mask)
            train_loss, pred = solver.optimize()
            train_epoch_loss += train_loss
            index = index + 1

            # Post-processing and visualization for first image in batch
            pred_np = pred[0].detach().cpu().numpy().squeeze()
            refined = refine_mask(pred_np)
            skeleton = skeletonize_mask(refined)
            G = construct_graph(skeleton)
            degrees = compute_degrees(G)

            img_vis = img_np_batch[0]
            if img_vis.max() <= 1.0:  # If float, scale to [0,255]
                img_vis = (img_vis * 255).clip(0, 255).astype(np.uint8)
            elif img_vis.min() < 0:   # If normalized, rescale to [0,255]
                img_vis = ((img_vis + 1.6) / 3.2 * 255).clip(0, 255).astype(np.uint8)
            # Use img_vis instead of img_np
            visualize_pipeline([
                img_vis,
                pred_np,
                refined,
                skeleton
            ], [
                f'logs/{NAME}_input_epoch{epoch}_iter{iters}.png',
                f'logs/{NAME}_pred_epoch{epoch}_iter{iters}.png',
                f'logs/{NAME}_refined_epoch{epoch}_iter{iters}.png',
                f'logs/{NAME}_skeleton_epoch{epoch}_iter{iters}.png'
            ])

            pbar.set_description(
                f"Epoch: [{epoch + 1}/{total_epoch + 1}] Iter: [{iters + 1}/{iters_per_epoch}] LR: {solver.old_lr:.8f} Loss: {train_epoch_loss / (iters + 1):.8f}  Loss.item: {train_loss.item():.8f}")

        train_epoch_loss = train_epoch_loss / len(data_loader_iter)
        print('********', file=mylog)
        print('epoch:', epoch, '    time:', int(time() - tic), file=mylog)
        print('train_loss:', train_epoch_loss, file=mylog)
        print('SHAPE:', Constants.Image_size, file=mylog)
        print('********')
        print('epoch:', epoch, '    time:', int(time() - tic))
        print('train_loss:', train_epoch_loss)
        print('SHAPE:', Constants.Image_size)

        if train_epoch_loss >= train_epoch_best_loss:
            no_optim += 1
        else:
            no_optim = 0
            train_epoch_best_loss = train_epoch_loss
            solver.save('./weights/' + NAME + '.th')

        if no_optim > Constants.NUM_EARLY_STOP:
            print('early stop at %d epoch' % epoch, file=mylog)
            print('early stop at %d epoch' % epoch)
            break
        if no_optim > Constants.NUM_UPDATE_LR:
            if solver.old_lr < 5e-7:
                break
            solver.load('./weights/' + NAME + '.th')
            solver.update_lr(5.0, factor=True, mylog=mylog)
        mylog.flush()

    print('Finish!', file=mylog)
    print('Finish!')
    mylog.close()


if __name__ == '__main__':
    print(torch.__version__)
    CE_Net_Train()
