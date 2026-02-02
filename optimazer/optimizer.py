import torch.optim as opt

def give_opimazer(name,model_param,lr):
    if name=='Adam':
        return opt.Adam(params=model_param,lr=lr)


def give_scheduler(name,optim,mode,patience):
    if name=='Plateau':
        return opt.lr_scheduler.ReduceLROnPlateau(optimizer=optim,mode=mode,patience=patience)