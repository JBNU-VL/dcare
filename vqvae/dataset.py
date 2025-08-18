import os
import einops
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from torchvision import transforms

TO_LMDB = False

CELEBA_HQ_DIR = "/home/dcare/data/in_wild/ubc_91+bCFG1jOS/images-w-mask/"


class CelebADataset(Dataset):
    def __init__(self, root, img_shape=(512, 512)):
        super().__init__()
        self.root = root
        self.img_shape = img_shape
        self.filenames = sorted(os.listdir(root))

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, index: int):
        path = os.path.join(self.root, self.filenames[index])
        img = Image.open(path)

        pipeline = transforms.Compose([
            # transforms.CenterCrop(168),
            transforms.Resize(self.img_shape),
            transforms.ToTensor()
        ])
        return pipeline(img)


def get_dataloader(type, batch_size, img_shape=None, dist_train=False, num_workers=4, use_lmdb=False, **kwargs):
    dataset = CelebADataset(CELEBA_HQ_DIR, **kwargs)

    if dist_train:
        sampler = DistributedSampler(dataset)
        dataloader = DataLoader(dataset,
                                batch_size=batch_size,
                                sampler=sampler,
                                num_workers=num_workers)
        return dataloader, sampler
    else:
        dataloader = DataLoader(dataset,
                                batch_size=batch_size,
                                shuffle=True,
                                num_workers=num_workers)
        return dataloader


if __name__ == '__main__':
    os.makedirs('work_dirs', exist_ok=True)
    if os.path.exists(CELEBA_HQ_DIR):
        dataloader = get_dataloader('CelebAHQ', 16)
        img = next(iter(dataloader))
        print(img.shape)
        N = img.shape[0]
        img = einops.rearrange(img,
                               '(n1 n2) c h w -> c (n1 h) (n2 w)',
                               n1=int(N**0.5))
        print(img.shape)
        print(img.max())
        print(img.min())
        img = transforms.ToPILImage()(img)
        img.save('work_dirs/tmp_celebahq.jpg')

