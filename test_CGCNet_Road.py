import torch
import torch.nn as nn
import torch.utils.data as data
from torch.autograd import Variable as V

# import sklearn.metrics as metrics
import cv2
import os
import numpy as np

from time import time
from PIL import Image

import warnings
import Constants

warnings.filterwarnings('ignore')

# from networks.cenet import CE_Net_
from networks.RCFSNet import RCFSNet
from networks.CGCNet import CGCNet
from networks.DLinkNet import DinkNet34
from networks.Nlinknet import NLinkNet34
from networks.deeplabv3plus import DeepLabv3_plus
from networks.DBRANet import DBRANet
from networks.MACUNet import MACUNet
from networks.Linknet import LinkNet34

os.environ['CUDA_VISIBLE_DEVICES'] = '0'

BATCHSIZE_PER_CARD = 2

import sys
sys.path.append('./src/models')
sys.path.append('./src')
from src.models.cgc_net import CGCNet
from src.preprocessing import preprocess_pipeline
from src.post_processing import refine_mask
from src.topology import skeletonize_mask, construct_graph, compute_degrees
from src.scripts.visualize_results import visualize_pipeline

#
# def calculate_auc_test(prediction, label):
#     # read images
#     # convert 2D array into 1D array
#     result_1D = prediction.flatten()
#     label_1D = label.flatten()
#
#
#     label_1D = label_1D / 255
#
#     auc = metrics.roc_auc_score(label_1D, result_1D)
#
#     # print("AUC={0:.4f}".format(auc))
#
#     return auc

def accuracy(pred_mask, label):
    '''
    acc=(TP+TN)/(TP+FN+TN+FP)
    '''
    # Ensure inputs are single channel
    if len(label.shape) == 3:
        label = label[:, :, 0]
    if len(pred_mask.shape) == 3:
        pred_mask = pred_mask[:, :, 0]

    pred_mask = (pred_mask > 0).astype(np.uint8)
    label = (label > 0).astype(np.uint8)

    TP = np.sum((pred_mask == 1) & (label == 1))
    TN = np.sum((pred_mask == 0) & (label == 0))
    FP = np.sum((pred_mask == 1) & (label == 0))
    FN = np.sum((pred_mask == 0) & (label == 1))

    acc = (TP + TN) / (TP + FN + TN + FP + 1e-6)
    sen = TP / (TP + FN + 1e-6)
    iou = TP / (TP + FN + FP + 1e-6)
    pre = TP / (TP + FP + 1e-6)
    f1 = (2 * pre * sen) / (pre + sen + 1e-6)
    return acc, sen, iou, pre, f1


class TTAFrame():
    def __init__(self, net):
        if torch.cuda.is_available():
            self.net = net().cuda()
            self.net = torch.nn.DataParallel(self.net, device_ids=range(torch.cuda.device_count()))
        else:
            self.net = net()

    def test_one_img_from_path(self, path, evalmode=True):
        if evalmode:
            self.net.eval()
        if torch.cuda.is_available():
            batchsize = torch.cuda.device_count() * BATCHSIZE_PER_CARD
        else:
            batchsize = BATCHSIZE_PER_CARD
            
        if batchsize >= 8:
            return self.test_one_img_from_path_1(path)
        elif batchsize >= 4:
            return self.test_one_img_from_path_2(path)
        elif batchsize >= 2:
            return self.test_one_img_from_path_4(path)

    def test_one_img_from_path_8(self, path):
        img = cv2.imread(path)  # .transpose(2,0,1)[None]
        img90 = np.array(np.rot90(img))
        img1 = np.concatenate([img[None], img90[None]])
        img2 = np.array(img1)[:, ::-1]
        img3 = np.array(img1)[:, :, ::-1]
        img4 = np.array(img2)[:, :, ::-1]

        img1 = img1.transpose(0, 3, 1, 2)
        img2 = img2.transpose(0, 3, 1, 2)
        img3 = img3.transpose(0, 3, 1, 2)
        img4 = img4.transpose(0, 3, 1, 2)

        img1 = V(torch.Tensor(np.array(img1, np.float32) / 255.0 * 3.2 - 1.6).cuda())
        img2 = V(torch.Tensor(np.array(img2, np.float32) / 255.0 * 3.2 - 1.6).cuda())
        img3 = V(torch.Tensor(np.array(img3, np.float32) / 255.0 * 3.2 - 1.6).cuda())
        img4 = V(torch.Tensor(np.array(img4, np.float32) / 255.0 * 3.2 - 1.6).cuda())

        maska = self.net.forward(img1).squeeze().cpu().data.numpy()
        maskb = self.net.forward(img2).squeeze().cpu().data.numpy()
        maskc = self.net.forward(img3).squeeze().cpu().data.numpy()
        maskd = self.net.forward(img4).squeeze().cpu().data.numpy()

        mask1 = maska + maskb[:, ::-1] + maskc[:, :, ::-1] + maskd[:, ::-1, ::-1]
        mask2 = mask1[0] + np.rot90(mask1[1])[::-1, ::-1]

        return mask2

    def test_one_img_from_path_4(self, path):
        img = cv2.imread(path)  # .transpose(2,0,1)[None]
        img = cv2.resize(img, Constants.Image_size)
        img90 = np.array(np.rot90(img))
        img1 = np.concatenate([img[None], img90[None]])
        img2 = np.array(img1)[:, ::-1]
        img3 = np.array(img1)[:, :, ::-1]
        img4 = np.array(img2)[:, :, ::-1]

        img1 = img1.transpose(0, 3, 1, 2)
        img2 = img2.transpose(0, 3, 1, 2)
        img3 = img3.transpose(0, 3, 1, 2)
        img4 = img4.transpose(0, 3, 1, 2)

        img1 = np.array(img1, np.float32) / 255.0 * 3.2 - 1.6
        img2 = np.array(img2, np.float32) / 255.0 * 3.2 - 1.6
        img3 = np.array(img3, np.float32) / 255.0 * 3.2 - 1.6
        img4 = np.array(img4, np.float32) / 255.0 * 3.2 - 1.6

        if torch.cuda.is_available():
            img1 = V(torch.Tensor(img1).cuda())
            img2 = V(torch.Tensor(img2).cuda())
            img3 = V(torch.Tensor(img3).cuda())
            img4 = V(torch.Tensor(img4).cuda())
        else:
            img1 = V(torch.Tensor(img1))
            img2 = V(torch.Tensor(img2))
            img3 = V(torch.Tensor(img3))
            img4 = V(torch.Tensor(img4))

        # TODO contiguous() 张量在内存中连续
        maska = self.net.forward(img1.contiguous()).squeeze().cpu().data.numpy()
        maskb = self.net.forward(img2.contiguous()).squeeze().cpu().data.numpy()
        maskc = self.net.forward(img3.contiguous()).squeeze().cpu().data.numpy()
        maskd = self.net.forward(img4.contiguous()).squeeze().cpu().data.numpy()

        mask1 = maska + maskb[:, ::-1] + maskc[:, :, ::-1] + maskd[:, ::-1, ::-1]
        mask2 = mask1[0] + np.rot90(mask1[1])[::-1, ::-1]

        return mask2

    def test_one_img_from_path_2(self, path):
        img = cv2.imread(path)  # .transpose(2,0,1)[None]
        img90 = np.array(np.rot90(img))
        img1 = np.concatenate([img[None], img90[None]])
        img2 = np.array(img1)[:, ::-1]
        img3 = np.concatenate([img1, img2])
        img4 = np.array(img3)[:, :, ::-1]
        img5 = img3.transpose(0, 3, 1, 2)
        img5 = np.array(img5, np.float32) / 255.0 * 3.2 - 1.6
        img5 = V(torch.Tensor(img5).cuda())
        img6 = img4.transpose(0, 3, 1, 2)
        img6 = np.array(img6, np.float32) / 255.0 * 3.2 - 1.6
        img6 = V(torch.Tensor(img6).cuda())

        # TODO contiguous() 张量在内存中连续
        maska = self.net.forward(img5.contiguous()).squeeze().cpu().data.numpy()  # .squeeze(1)
        maskb = self.net.forward(img6.contiguous()).squeeze().cpu().data.numpy()

        mask1 = maska + maskb[:, :, ::-1]
        mask2 = mask1[:2] + mask1[2:, ::-1]
        mask3 = mask2[0] + np.rot90(mask2[1])[::-1, ::-1]

        return mask3

    def test_one_img_from_path_1(self, path):
        img = cv2.imread(path)  # .transpose(2,0,1)[None]
        # 修改图片尺寸
        img = cv2.resize(img, (1024, 1024))

        img90 = np.array(np.rot90(img))
        img1 = np.concatenate([img[None], img90[None]])
        img2 = np.array(img1)[:, ::-1]
        img3 = np.concatenate([img1, img2])
        img4 = np.array(img3)[:, :, ::-1]
        img5 = np.concatenate([img3, img4]).transpose(0, 3, 1, 2)
        img5 = np.array(img5, np.float32) / 255.0 * 3.2 - 1.6
        img5 = V(torch.Tensor(img5).cuda())

        # TODO contiguous() 张量在内存中连续
        mask = self.net.forward(img5.contiguous()).squeeze().cpu().data.numpy()  # .squeeze(1)
        mask1 = mask[:4] + mask[4:, :, ::-1]
        mask2 = mask1[:2] + mask1[2:, ::-1]
        mask3 = mask2[0] + np.rot90(mask2[1])[::-1, ::-1]

        return mask3

    def load(self, path):
        model = torch.load(path)
        self.net.load_state_dict(model)


def test_ce_net_vessel():

    source = 'c:/Users/kavya/Desktop/kavya/sem6/CIP/project/CGCNet/dataset/DeepGlobe/train'

    val = [f for f in os.listdir(source) if '_sat.jpg' in f]
    disc = 20
    solver = TTAFrame(CGCNet)
    # 加载训练模型权重
    modelName = 'D-CGCNet' + source.split('/')[-1]
    NAME = './weights/' + modelName + '.th'
    if os.path.exists(NAME):
        solver.load(NAME)
    else:
        print(f"Warning: Model weights not found at {NAME}")

    print(modelName)

    tic = time()

    target = './submits/' + modelName + '/'
    if not os.path.exists(target):
        os.makedirs(target)

    gt_root = source


    total_m1 = 0

    hausdorff = 0
    total_acc = []
    total_sen = []
    total_iou = []
    total_pre = []
    total_f1 = []
    threshold = 2.4
    total_auc = []

    for i, name in enumerate(val):
        # if i%10 == 0:
        #     print(i/10, '    ','%.2f'%(time()-tic))
        image_path = os.path.join(source, name)
        print(image_path)
        img = cv2.imread(image_path)
        img_pre = preprocess_pipeline(img, size=Constants.Image_size, augment_data=False)
        pred = solver.net(img_pre.unsqueeze(0))
        pred_np = pred[0].detach().cpu().numpy().squeeze()
        refined = refine_mask(pred_np)
        skeleton = skeletonize_mask(refined)
        G = construct_graph(skeleton)
        degrees = compute_degrees(G)

        ground_truth_path = os.path.join(gt_root, name.split('_')[0] + '_mask.png')
        ground_truth = np.array(Image.open(ground_truth_path))
        mask = cv2.resize(refined, dsize=(np.shape(ground_truth)[1], np.shape(ground_truth)[0]))

        predi_mask = np.zeros(shape=np.shape(mask))
        predi_mask[mask > disc] = 1
        if len(ground_truth.shape) == 3:
            gt_base = ground_truth[:, :, 0]
        else:
            gt_base = ground_truth
        gt = np.zeros(shape=np.shape(gt_base))
        gt[gt_base > 0] = 1
        acc, sen, iou, pre, f1 = accuracy(predi_mask, gt)
        total_acc.append(acc)
        total_sen.append(sen)
        total_iou.append(iou)
        total_pre.append(pre)
        total_f1.append(f1)

        # Visualization
        visualize_pipeline([
            img,
            pred_np,
            refined,
            skeleton
        ], [
            f'{target}{name.split(".")[0]}-input.png',
            f'{target}{name.split(".")[0]}-pred.png',
            f'{target}{name.split(".")[0]}-refined.png',
            f'{target}{name.split(".")[0]}-skeleton.png'
        ])

        print(i + 1, acc, sen, iou, pre, f1)
        cv2.imwrite(target + name.split('.')[0] + '-mask.png', mask.astype(np.uint8))
    print(np.mean(total_acc), np.std(total_acc))
    print(np.mean(total_sen), np.std(total_sen))
    print(np.mean(total_iou), np.std(total_iou))
    print(np.mean(total_pre), np.std(total_pre))
    print(np.mean(total_f1), np.std(total_f1))
    # print(np.mean(total_auc), np.std(total_auc))


if __name__ == '__main__':
    test_ce_net_vessel()
