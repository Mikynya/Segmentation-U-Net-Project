from arch.Unet import Unet

def give_model(name,params):
    if name =='Unet':
        model = Unet(*params)
        return model