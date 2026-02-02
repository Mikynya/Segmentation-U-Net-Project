import torch
import torch.nn as nn

class Unet(nn.Module):

    def __init__(self, input: int, output_class: int, layers: int):

        super(Unet, self).__init__()
        self.input_image = input
        self.output_image = 16
        self.encoder = nn.ModuleList()
        self.decode = nn.ModuleList()
        for i in range(layers):
            self.encoder.append(self._down_conv(self.input_image, self.output_image))
            self.encoder.append(nn.MaxPool2d(2))
            self.input_image = self.output_image
            self.output_image *= 2
        self.embed = nn.Sequential(
            self._down_conv(self.input_image, self.output_image)
        )
        for i in range(layers, 0, -1):
            self.decode.append(self._up_conv(self.output_image, self.input_image))
            self.decode.append(self._down_conv(self.output_image, self.input_image))
            self.input_image = int(self.input_image // 2)
            self.output_image = int(self.output_image // 2)
        self.finalup = self._down_conv(self.output_image, output_class)

    def _up_conv(self, out, inp):
        return nn.Sequential(
            nn.ConvTranspose2d(out, inp, 2, stride=2),
            nn.BatchNorm2d(inp),
            nn.LeakyReLU(inplace=True),
        )

    def _down_conv(self, inputs, output):
        return nn.Sequential(
            nn.Conv2d(inputs, output, 3, padding=1),
            nn.BatchNorm2d(output),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(output, output, 3, padding=1),
            nn.BatchNorm2d(output),
            nn.LeakyReLU(inplace=True)
        )

    def forward(self, x):

        skip_connection = []

        # encode
        for i in range(0, len(self.encoder), 2):
            x = self.encoder[i](x)
            skip_connection.append(x)
            x = self.encoder[i + 1](x)

        x = self.embed(x)

        ##decode
        for i in range(0, len(self.decode), 2):
            x = self.decode[i](x)
            skip = skip_connection.pop()
            x = torch.cat([x, skip], dim=1)
            x = self.decode[i + 1](x)


        x = self.finalup(x)

        return x