# config.py
# author: Hongsen Pang
# BSRL_lab

data_folder = r"..\data"
output_base_folder = r"../TrainData/npy/WORM_EachGait/npy"

n_steps_options = [100, 50, 25, 10, 5]
training_modes = ['self_supervised', 'train_linear_1p', 'ft_1p', 'gen_pseudo_labels', 'SupCon', 'train_linear_SupCon_1p']

# Indices for each IMU data segment
indices = list(range(0, 8)) + list(range(12, 20)) + list(range(24, 32)) + \
          list(range(36, 44)) + list(range(48, 56))


# Mapping of terrain types to integer labels
terrain_to_label_map = {
    'carpet': 2,
    'grass': 3,
    'gravel': 4,
    'sand': 0,
    'wooden': 1
}

# Mapping of gait identifiers to integer labels
gait_to_label_map = {
    '11000np1': 0,
    '11100np1': 1,
    '11110np1': 2,
    '11100np2': 3
}
