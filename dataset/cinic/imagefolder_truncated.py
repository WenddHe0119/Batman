import numpy as np
from PIL import Image
from torchvision.datasets import DatasetFolder

IMG_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")

def pil_loader(path):
    with open(path, "rb") as f:
        img = Image.open(f)
        return img.convert("RGB")

def default_loader(path):
    return pil_loader(path)

class ImageFolderTruncated(DatasetFolder):
    def __init__(self, root, dataidxs=None, transform=None, loader=default_loader):
        super().__init__(root, loader, IMG_EXTENSIONS, transform=transform)
        self.imgs = self.samples
        self.dataidxs = dataidxs
        self._train_labels = np.array([s[1] for s in self.imgs])
        self.__build_truncated_dataset__()

    def __build_truncated_dataset__(self):
        if self.dataidxs is not None:
            self.imgs = [self.imgs[idx] for idx in self.dataidxs]

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, index):
        path, target = self.imgs[index]
        sample = self.loader(path)
        if self.transform:
            sample = self.transform(sample)
        return sample, target

    @property
    def get_train_labels(self):
        return self._train_labels
