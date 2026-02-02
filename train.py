import torch
from processing import *
from arch import *
import yaml
import config
import argparse
from torch.utils.data import random_split, DataLoader
from optimazer.optimizer import give_opimazer, give_scheduler
from torchvision import transforms
import torch.nn as nn
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
import warnings
from PIL import Image

# Suppress libpng warnings
warnings.filterwarnings("ignore", category=UserWarning, module="PIL")

# Function to suppress libpng warnings
def ignore_libpng_warning():
    Image.MAX_IMAGE_PIXELS = None

def train(model, train_loader, valid_loader, optim, shidul, epoch, device, write, treshold, loss_func):
    best = None
    finally_loss_train = []
    finally_loss_valid = []
    model.to(device)
    for i in range(epoch):
        loss_train = []
        model.train()
        with tqdm(train_loader, leave=False, desc=f'Training Epoch {i + 1}') as pbar:
            for x, y in pbar:
                optim.zero_grad()
                model.zero_grad()
                x, y = x.to(device), y.to(device)
                pred = model(x)
                loss = loss_func(pred, y)
                loss_train.append(loss.item())
                loss.backward()
                optim.step()
                pbar.set_postfix({'loss': loss.item()})
        mean = sum(loss_train) / len(loss_train)
        finally_loss_train.append(mean)
        print(f'Значение функции потерь на train {mean} за {i + 1} эпоху')

        model.eval()
        with torch.no_grad():
            loss_valid = []
            for x, y in valid_loader:
                x, y = x.to(device), y.to(device)
                pred = model.forward(x)
                loss = loss_func(pred, y)
                loss_valid.append(loss.item())
        mean = sum(loss_valid) / len(loss_valid)
        finally_loss_valid.append(mean)
        shidul.step(mean)
        print(f'Значение функции потерь на valid {mean} за {i + 1} эпоху')

        if best is None or mean < best * (1 - treshold):
            best = mean
            torch.save({
                'param': model.state_dict(),
                'epoch': i,
                'shedul': shidul.state_dict(),
                'optim': optim.state_dict(),
            }, f'.\\best_arch\\best{i}.pt')

    write.close()

def main(args):
    ignore_libpng_warning()
    with open(args.config, mode='r') as file:
        parametrs = yaml.safe_load(file)

    model = give_model(parametrs['ModelName'], parametrs['paramUnet'])
    opt = give_opimazer(parametrs['optim'], model.parameters(), parametrs['lr'])
    scheduler = give_scheduler(parametrs['nameshedul'], optim=opt, mode=parametrs['mode'], patience=parametrs['patience'])

    tran = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize(size=(256, 256)),
        transforms.RandomHorizontalFlip(0.3),
        transforms.RandomRotation(degrees=25)
    ])
    data = load_data(parametrs['file_path_data'], tran)
    torch.backends.cudnn.enabled = False

    trains, valid, test = random_split(data, parametrs['lengths'])
    train_loader = DataLoader(trains, batch_size=parametrs['batch_size'])
    valid_loader = DataLoader(valid, batch_size=parametrs['batch_size'])
    test_loader = DataLoader(test, batch_size=parametrs['batch_size'])

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    write = SummaryWriter('runs/experiment')
    loss_func = nn.CrossEntropyLoss()

    train(model, train_loader, valid_loader, opt, scheduler, parametrs['epoch'], device, write, parametrs['threshold'], loss_func)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-config', type=str, required=True, help='path to yml configuration')
    args = parser.parse_args()
    main(args)
