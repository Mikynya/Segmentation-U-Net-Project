from torch.utils.data import Dataset
import zipfile
import os
import cv2 as cv
import torch
from PIL import Image
__all__ = ['load_data','Datasets']

def load_data(file_path:str, transform=None):
    with zipfile.ZipFile(file_path,mode='r') as gz:
        new_dir=os.path.join(*file_path.split('/')[:-1],'segment')
        gz.extractall(path=os.path.join(*file_path.split('/')[:-1],'segment'))
    for root,dirs,files in os.walk(new_dir):
        if 'images' in dirs:
            return Datasets(os.path.join(root,'images'), os.path.join(root,'masks'), transform)

class Datasets(Dataset):


    def __init__(self,file_path, mask_direct, transform=None):


        self.file_path=file_path
        self.sorteds_image = sorted(os.listdir(path=self.file_path))
        self.mask_direct=mask_direct
        self.transform=transform

    def __len__(self):

        return len(self.sorteds_image)

    def __getitem__(self, idx):


        path_image=self.sorteds_image[idx]
        image=cv.imread(os.path.join(self.file_path,path_image))/255
        mask=cv.imread(os.path.join(self.mask_direct,path_image))[:,:,0]/255
        if self.transform:
            seed = torch.randint(1,2**12,(1,))
            torch.manual_seed(seed.item()) #требуется применять seed для сохранения траснформаций
            image = self.transform(image).to(torch.float32)
            torch.manual_seed(seed.item())
            target = self.transform(mask).to(torch.long).squeeze(0)
        return image, target


