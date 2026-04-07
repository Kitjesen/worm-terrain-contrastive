class Config(object):
    def __init__(self):
        # model configs
        self.input_channels = 40       # 8 channels x 5 segments (M2 aggregated method)
        self.kernel_size = 5
        self.stride = 2
        self.final_out_channels = 256  # TCN block-3 output channels; also encoder output dim d

        self.num_classes = 5
        self.dropout = 0.1
        self.features_len = 500

        # training configs
        self.num_epoch = 200

        # optimizer parameters (Adam)
        self.beta1 = 0.99
        self.beta2 = 0.99
        self.lr = 5e-4

        # data parameters
        self.drop_last = True
        self.batch_size = 128

        self.Context_Cont = Context_Cont_configs()
        self.TC = TC_configs()
        self.augmentation = augmentations()


class augmentations(object):
    def __init__(self):
        # ----------------------------------------------------------------
        # Strong augmentation parameters
        # ----------------------------------------------------------------
        # 1. Gaussian noise: additive noise from N(0, jitter_sigma)
        self.jitter_sigma = 0.5

        # 2. Temporal cropping: zero out a contiguous segment of this
        #    fraction of the total window (e.g. 0.3 => 30 of 100 steps)
        self.crop_ratio = 0.3

        # 3. Time warping: displacement magnitude for interior warp-path
        #    knots, expressed as a fraction of the window length
        self.warp_sigma = 0.2

        # 4. Amplitude scaling: per-sample scale factor from
        #    N(1.0, scale_sigma), clipped to [0.5, 1.5]
        self.scale_sigma = 0.1

        # 5. Random masking: zero out a contiguous block of this fraction
        #    of the window (e.g. 0.15 => 15 of 100 steps)
        self.mask_ratio = 0.15

        # ----------------------------------------------------------------
        # Weak augmentation parameters
        # ----------------------------------------------------------------
        # Mild Gaussian noise only (sigma << jitter_sigma) to preserve
        # the temporal structure and amplitude of the original signal
        self.jitter_weak_sigma = 0.05

        # ----------------------------------------------------------------
        # Legacy fields (kept for backward compatibility with saved models)
        # ----------------------------------------------------------------
        self.jitter_scale_ratio = 1
        self.jitter_ratio = 1
        self.max_seg = 2


class Context_Cont_configs(object):
    def __init__(self):
        self.temperature = 0.4
        self.use_cosine_similarity = True


class TC_configs(object):
    def __init__(self):
        self.hidden_dim = 100  # Transformer hidden/projection dim p
        self.timesteps = 2     # Future prediction steps k
