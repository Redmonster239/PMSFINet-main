from torch.utils.data import Dataset
from PIL import Image
import os
import numpy as np
from torchvision import transforms
import random

class Polyp_dataset(Dataset):
    def __init__(self, base_dir, list_dir, split, transform=None):
        self.image_list = open(os.path.join(list_dir, split + '_images.txt')).readlines()
        self.mask_list = open(os.path.join(list_dir, split + '_masks.txt')).readlines()
        self.transform = transform
        self.data_dir = base_dir

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, idx):
        image_name = self.image_list[idx].strip('\n')
        mask_name = self.mask_list[idx].strip('\n')
        image_path = os.path.join(self.data_dir, image_name)
        mask_path = os.path.join(self.data_dir, mask_name)
        image = Image.open(image_path).convert('RGB')
        mask = Image.open(mask_path).convert('L')
        sample = {'image': image, 'label': mask}
        if self.transform:
            sample = self.transform(sample)
        return sample


class RandomGenerator:
    """
    随机数据增强生成器，用于息肉分割任务。
    支持随机裁剪、旋转、翻转、缩放等操作。
    """

    def __init__(self, output_size):
        """
        初始化 RandomGenerator。

        参数：
            output_size (tuple): 输出图像的尺寸 (height, width)。
        """
        self.output_size = output_size

    def __call__(self, sample):
        """
        对输入的样本进行随机增强。

        参数：
            sample (dict): 包含 'image' 和 'label' 的字典。

        返回：
            dict: 增强后的样本。
        """
        image, label = sample['image'], sample['label']

        # 将 PIL 图像转换为 NumPy 数组
        image = np.array(image)
        label = np.array(label)

        # 随机裁剪
        if random.random() > 0.5:
            image, label = self.random_crop(image, label)

        # 随机旋转
        if random.random() > 0.5:
            angle = random.uniform(-10, 10)
            image, label = self.random_rotate(image, label, angle)

        # 随机水平翻转
        if random.random() > 0.5:
            image, label = self.random_flip(image, label)

        # 随机缩放
        if random.random() > 0.5:
            scale = random.uniform(0.8, 1.2)
            image, label = self.random_scale(image, label, scale)

        # 调整图像和标签的尺寸
        image = Image.fromarray(image)
        label = Image.fromarray(label)
        resize = transforms.Resize(self.output_size)
        image = resize(image)
        label = resize(label)

        # 将图像和标签转换为 Tensor
        image = transforms.ToTensor()(image)
        label = transforms.ToTensor()(label)

        return {'image': image, 'label': label}

    def random_crop(self, image, label):
        """
        随机裁剪图像和标签。

        参数：
            image (np.ndarray): 输入图像。
            label (np.ndarray): 输入标签。

        返回：
            tuple: 裁剪后的图像和标签。
        """
        h, w = image.shape[:2]
        new_h, new_w = self.output_size

        top = np.random.randint(0, h - new_h)
        left = np.random.randint(0, w - new_w)

        image = image[top:top + new_h, left:left + new_w]
        label = label[top:top + new_h, left:left + new_w]

        return image, label

    def random_rotate(self, image, label, angle):
        """
        随机旋转图像和标签。

        参数：
            image (np.ndarray): 输入图像。
            label (np.ndarray): 输入标签。
            angle (float): 旋转角度。

        返回：
            tuple: 旋转后的图像和标签。
        """
        from scipy.ndimage import rotate
        image = rotate(image, angle, reshape=False, mode='reflect')
        label = rotate(label, angle, reshape=False, mode='reflect')
        return image, label

    def random_flip(self, image, label):
        """
        随机水平翻转图像和标签。

        参数：
            image (np.ndarray): 输入图像。
            label (np.ndarray): 输入标签。

        返回：
            tuple: 翻转后的图像和标签。
        """
        if random.random() > 0.5:
            image = np.fliplr(image)
            label = np.fliplr(label)
        return image, label

    def random_scale(self, image, label, scale):
        """
        随机缩放图像和标签。

        参数：
            image (np.ndarray): 输入图像。
            label (np.ndarray): 输入标签。
            scale (float): 缩放比例。

        返回：
            tuple: 缩放后的图像和标签。
        """
        from skimage.transform import resize
        h, w = image.shape[:2]
        new_h, new_w = int(h * scale), int(w * scale)
        image = resize(image, (new_h, new_w), mode='reflect')
        label = resize(label, (new_h, new_w), mode='reflect')
        return image, label