import numpy as np
import scipy.optimize
import scipy.signal
import scipy.special
import torch
import torch.nn as nn

from torch_utils.ops import filtered_lrelu


class FlReLU(nn.Module):
    """StyleGAN3 filtered leaky ReLU
    from xiangjun

    NOTE haven't tested `num_layers` other than 4,
    not sure whether `first_cutoff/stopband` need to change accordingly
    """

    def __init__(
        # fmt: off
        self,
        slope                 = 0.2,
        is_torgb              = False,
        img_resolution        = 512,
        is_critically_sampled = False,
        idx                   = 0,     # 0, 1, 2, 3
        # Hyperparameters.
        conv_kernel        = 1,          # Convolution kernel size. Ignored for final the ToRGB layer.
        filter_size        = 3,          # Low-pass filter size relative to the lower resolution when up/downsampling.
        lrelu_upsampling   = 2,          # Relative sampling rate for leaky ReLU. Ignored for final the ToRGB layer.
        use_radial_filters = True,       # Use radially symmetric downsampling filter? Ignored for critically sampled layers.
        first_cutoff       = 4,          # Cutoff frequency of the first layer (f_{c,0}).
        first_stopband     = 4 * 2**1.1, # Minimum stopband of the first layer (f_{t,0}).
        last_stopband_rel  = 2**0.3,     # Minimum stopband of the last layer, expressed relative to the cutoff.
        margin_size        = 10,         # Number of additional pixels outside the image.
        num_layers         = 4,          # Total number of layers,             excluding Fourier features and ToRGB.
        num_critical       = 0,          # Number of critically sampled layers at the end.
        conv_clamp         = 256,        # Clamp the output to [-X, +X],       None = disable clamping.
        max_n_channels     = 128,        # max number of channels
        reverse=False,
        # fmt: on
    ):
        super().__init__()
        self.slope = slope
        self.conv_clamp = conv_clamp
        self.is_torgb = is_torgb
        self.is_critically_sampled = is_critically_sampled
        self.idx = idx
        self.img_resolution = img_resolution
        self.out_channels = max_n_channels // (2 ** (idx + 1))
        self.num_layers = num_layers
        self.num_critical = num_critical
        self.margin_size = margin_size
        self.reverse = reverse

        last_cutoff = self.img_resolution / 2
        last_stopband = last_cutoff * last_stopband_rel
        exponents = np.minimum(np.arange(self.num_layers + 1) / (self.num_layers - self.num_critical), 1)
        ## [0, 1, 2, 3, 4] / (4 - 0) = [0, 0.25, 0.5, 0.75, 1]
        cutoffs = first_cutoff * (last_cutoff / first_cutoff) ** exponents
        ## [4, 11.31, 32, 90.51, 256]
        stopbands = first_stopband * (last_stopband / first_stopband) ** exponents
        ## [8.57, 21.11, 51.98, 128, 315.17]
        sampling_rates = np.exp2(np.ceil(np.log2(np.minimum(stopbands * 2, self.img_resolution))))
        ## [32, 64, 128, 256, 512]
        half_widths = np.maximum(stopbands, sampling_rates / 2) - cutoffs  # f_h[i]
        ## [12, 20.69, 32, 37.49, 59.17]
        sizes = sampling_rates  # + self.margin_size * 2
        ## [32, 64, 128, 256, 512]
        sizes[-1] = self.img_resolution

        if reverse:
            cutoffs = cutoffs[::-1]
            sampling_rates = sampling_rates[::-1]
            half_widths = half_widths[::-1]
            sizes = sizes[::-1]
            self.out_channels = max_n_channels // (2 ** (self.num_layers - 1 - idx))

        self.bias = torch.nn.Parameter(torch.zeros([self.out_channels]))

        prev = idx
        idx = idx + 1
        self.in_sampling_rate = int(sampling_rates[prev])
        self.out_sampling_rate = int(sampling_rates[idx])
        self.in_cutoff = cutoffs[prev]
        self.out_cutoff = cutoffs[idx]
        self.in_half_width = half_widths[prev]
        self.out_half_width = half_widths[idx]
        self.conv_kernel = 1 if is_torgb else conv_kernel
        # self.in_size=self.img_resolution // (2**(num_layers-idx))
        # self.out_size=self.img_resolution // (2**(num_layers-idx-1))
        self.in_size = sizes[prev]
        self.out_size = sizes[idx]
        self.in_size = np.broadcast_to(np.asarray(self.in_size), [2])
        self.out_size = np.broadcast_to(np.asarray(self.out_size), [2])

        self.tmp_sampling_rate = max(self.in_sampling_rate, self.out_sampling_rate) * (
            1 if is_torgb else lrelu_upsampling
        )

        # Design upsampling filter.
        self.up_factor = int(np.rint(self.tmp_sampling_rate / self.in_sampling_rate))
        assert self.in_sampling_rate * self.up_factor == self.tmp_sampling_rate
        self.up_taps = filter_size * self.up_factor if self.up_factor > 1 and not self.is_torgb else 1
        self.register_buffer(
            "up_filter",
            self.design_lowpass_filter(
                numtaps=self.up_taps,
                cutoff=self.in_cutoff,
                width=self.in_half_width * 2,
                fs=self.tmp_sampling_rate,
                radial=False,
            ),
        )

        # Design downsampling filter.
        self.down_factor = int(np.rint(self.tmp_sampling_rate / self.out_sampling_rate))
        assert self.out_sampling_rate * self.down_factor == self.tmp_sampling_rate
        self.down_taps = filter_size * self.down_factor if self.down_factor > 1 and not self.is_torgb else 1
        self.down_radial = use_radial_filters and not self.is_critically_sampled
        self.register_buffer(
            "down_filter",
            self.design_lowpass_filter(
                numtaps=self.down_taps,
                cutoff=self.out_cutoff,
                width=self.out_half_width * 2,
                fs=self.tmp_sampling_rate,
                radial=self.down_radial,
            ),
        )

        # Compute padding.
        pad_total = (self.out_size - 1) * self.down_factor + 1  # Desired output size before downsampling.
        pad_total -= (self.in_size + self.conv_kernel - 1) * self.up_factor  # Input size after upsampling.
        pad_total += self.up_taps + self.down_taps - 2  # Size reduction caused by the filters.
        # Shift sample locations according to the symmetric interpretation (Appendix C.3).
        pad_lo = (pad_total + self.up_factor) // 2
        pad_hi = pad_total - pad_lo
        self.padding = [int(pad_lo[0]), int(pad_hi[0]), int(pad_lo[1]), int(pad_hi[1])]

    def forward(self, x):
        gain = 1 if self.is_torgb else np.sqrt(2)
        slope = 1 if self.is_torgb else 0.2



        x = filtered_lrelu.filtered_lrelu(
            x=x,
            fu=self.up_filter,
            fd=self.down_filter,
            b=self.bias.to(x.dtype),
            up=self.up_factor,
            down=self.down_factor,
            padding=self.padding,
            gain=gain,
            slope=slope,
            clamp=None,
        )

        return x

    def extra_repr(self):
        return (
            f"idx={self.idx}, out_channels={self.out_channels}, reverse={self.reverse}, padding={self.padding}, "
            f"in_size={self.in_size}, out_size={self.out_size}, "
            f"up_factor={self.up_factor}, down_factor={self.down_factor}"
        )

    @staticmethod
    def design_lowpass_filter(numtaps, cutoff, width, fs, radial=False):
        assert numtaps >= 1

        # Identity filter.
        if numtaps == 1:
            return None

        # Separable Kaiser low-pass filter.
        if not radial:
            f = scipy.signal.firwin(numtaps=numtaps, cutoff=cutoff, width=width, fs=fs)
            return torch.as_tensor(f, dtype=torch.float32)

        # Radially symmetric jinc-based filter.
        x = (np.arange(numtaps) - (numtaps - 1) / 2) / fs
        r = np.hypot(*np.meshgrid(x, x))
        f = scipy.special.j1(2 * cutoff * (np.pi * r)) / (np.pi * r)
        beta = scipy.signal.kaiser_beta(scipy.signal.kaiser_atten(numtaps, width / (fs / 2)))
        w = np.kaiser(numtaps, beta)
        f *= np.outer(w, w)
        f /= np.sum(f)
        return torch.as_tensor(f, dtype=torch.float32)


class Block(nn.Module):
    def __init__(self, idx, n_frelu_layers=4, max_n_channels=128, sub_block=None, outermost=False):
        """
        idx: Block index, from innermost to outermost -> [n_frelu_layers - 1, ..., 0]
            FReLU index, from innermost to outermost
            downsampling -> [n_frelu_layers - 1, ..., 0]
            upsampling   -> [0, ..., n_frelu_layers - 1]
        see out_dir/debug/net.txt
        """
        super().__init__()

        self.idx = idx
        self.outermost = outermost

        if sub_block is None:
            innermost = True
            self.in_channels = in_channels = max_n_channels
        else:
            innermost = False
            self.in_channels = in_channels = sub_block.in_channels // 2

        in_channels_x2 = min(self.in_channels * 2, max_n_channels)

        down_conv = nn.Conv2d(3 if outermost else in_channels, in_channels_x2, 3, padding=1)

        if innermost:
            down_relu = nn.LeakyReLU(0.2, inplace=True)

            up_conv = nn.Conv2d(in_channels_x2, in_channels, 3, padding=1)
            up_relu = nn.LeakyReLU(0.2, inplace=True)
        else:
            down_relu = FlReLU(idx=idx, num_layers=n_frelu_layers, max_n_channels=max_n_channels, reverse=True)

            ## extra channels from skip connections
            up_conv = nn.Conv2d(in_channels_x2 * 2, in_channels, 3, padding=1)
            up_relu = FlReLU(idx=n_frelu_layers - 1 - idx, num_layers=n_frelu_layers, max_n_channels=max_n_channels)
        up_norm = nn.BatchNorm2d(in_channels)

        if innermost:
            self.layers = nn.ModuleList([down_conv, down_relu])
        else:
            self.layers = nn.ModuleList([down_conv, down_relu, sub_block])

        if outermost:
            self.layers.extend([up_conv, up_relu])
        elif innermost:
            self.layers.extend([up_conv, up_norm])
        else:
            self.layers.extend([up_conv, up_relu, up_norm])

        ## Please check `out_dir/debug/net.txt` for the network structure.

    def forward(self, x):
        self.vis = [x[:, :3].detach().clone()]

        y = x
        for l in self.layers:
            y = l(y)

        self.vis.append(y[:, :3].detach().clone())

        if not self.outermost:
      
            y = torch.cat([x, y], 1)
        
        return y

    def extra_repr(self):
        return f"(block idx): {self.idx}"


class Net(nn.Module):
    def __init__(self, n_layers=5, max_n_channels=128):
        super(Net, self).__init__()

        n_frelu_layers = n_layers - 1  ## no FReLU in the innermost layer

        block = None
        for i in range(n_layers):
            block = Block(
                n_frelu_layers - i, n_frelu_layers, max_n_channels, sub_block=block, outermost=i == n_frelu_layers
            )

        assert block is not None  ## satisfy type checker
        self.block = block

        self.torgb = nn.Conv2d(max_n_channels // 2**n_frelu_layers, 3, 3, 1, 1)
        self.toshading = nn.Conv2d(3, 1, 3, 1, 1)
        init_val = 1e-5

        self.toshading.weight.data.uniform_(-init_val, init_val)
        self.toshading.bias.data.zero_()
        self.tanh = nn.Tanh()
        self.sigmoid= nn.Sigmoid()

    def forward(self, x):
        y = self.block(x)
        y = self.torgb(y)
    
        y = self.toshading(y)
        y = self.sigmoid(y) - 0.5
        return y


## ===== OBSOLETE: TEST ONLY =====
# region unet


class UnetBlock(nn.Module):
    def __init__(self, sub_block=None, outermost=False):
        super().__init__()
        max_n_channels = 512

        self.outermost = outermost

        if sub_block is None:
            innermost = True
            self.in_channels = 512  ## 32 * 2**(num_layers - 1)
        else:
            innermost = False
            self.in_channels = sub_block.in_channels // 2

        in_channels_x2 = min(self.in_channels * 2, max_n_channels)

        down_conv = nn.Conv2d(6 if outermost else self.in_channels, in_channels_x2, 4, stride=2, padding=1)
        down_relu = nn.LeakyReLU(0.2, inplace=True)

        if innermost:
            up_conv = nn.ConvTranspose2d(in_channels_x2, self.in_channels, 4, stride=2, padding=1)
        else:
            ## extra channels from skip connections
            up_conv = nn.ConvTranspose2d(
                in_channels_x2 * 2, 3 if outermost else self.in_channels, 4, stride=2, padding=1
            )
        # up_relu = nn.LeakyReLU(0.2, inplace=True)
        up_relu = nn.ReLU(inplace=True)
        # up_norm = nn.InstanceNorm2d(self.in_channels)
        up_norm = nn.BatchNorm2d(self.in_channels)

        if innermost:
            self.layers = nn.ModuleList([down_conv])
        else:
            self.layers = nn.ModuleList([down_conv, down_relu, sub_block])

        if outermost:
            self.layers.extend([up_relu, up_conv, nn.Tanh()])
            # self.layers.extend([up_relu, up_conv, nn.Sigmoid()])
        else:
            self.layers.extend([up_relu, up_conv, up_norm])

        # if use_dropout and not outermost and not innermost:
        #     self.layers.append(nn.Dropout(0.5))

    def forward(self, x):
        self.vis = [x[:, :3].detach().clone()]

        y = x
        for l in self.layers:
            y = l(y)

        self.vis.append(y[:, :3].detach().clone())

        if not self.outermost:
            y = torch.cat([x, y], 1)

        return y


class Unet(nn.Module):
    def __init__(self):
        super(Unet, self).__init__()
        self.block4 = UnetBlock()
        self.block3 = UnetBlock(self.block4)
        self.block2 = UnetBlock(self.block3)
        self.block1 = UnetBlock(self.block2)
        self.block0 = UnetBlock(self.block1, outermost=True)

    def forward(self, x):
        y = self.block0(x)
        return y


# endregion
