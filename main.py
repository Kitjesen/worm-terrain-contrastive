# main.py
# author: Hongsen Pang
# BSRL_lab
# For robot terrain classfication in self-learning (contrast learning)
import re
import sys
import os
import torch
import numpy as np
from datetime import datetime
import argparse
from utu.config import *
sys.path.append('/home/bsrl/RL/WORMROBOT')

from utu.utils import _logger, set_requires_grad, _calc_metrics, copy_Files
from DataLoader.dataloader import data_generator

from trainProcess.trainer import Trainer, model_evaluate, gen_pseudo_labels
from trainProcess.trainercpc import *
from trainProcess.trainerSimCLR import *

#import algorithm model
from models.TC import TC
from models.CPC import *
from models.SimCLR import *
from models.base import *

start_time = datetime.now()
home_dir = os.getcwd()


parser = argparse.ArgumentParser()

parser.add_argument('--experiment_description', default='Exp2', type=str,
                    help='Experiment Description')
parser.add_argument('--run_description', default='TC', type=str,
                    help='Experiment Description')
parser.add_argument('--seed', default=1, type=int,
                    help='seed val')
# parser.add_argument('--training_mode', default='train_linear_SupCon_1p', type=str,
#                     help='Modes of choice: random_init, supervised, self_supervised, fine_tune, train_linear')
parser.add_argument('--selected_dataset', default='WORM_all', type=str,
                    help='Wormrobot')
parser.add_argument('--logs_save_dir', default='/home/bsrl/RL/WORMROBOT/experiments_logs/11110np1/simclr', type=str,
                    help='saving directory')
parser.add_argument('--device', default='cuda2', type=str,
                    help='cpu or cuda')
parser.add_argument('--home_path', default='/home/bsrl/RL/WORMROBOT/', type=str,
                    help='Project home directory')
parser.add_argument('--data_path',
                    default='/Wormrobot/TrainData/npy/WORM_all/leave/11110np1')
args = parser.parse_args()

train_model_Name = "SimCLR"
# data_path = os.path.join(home_dir,'TrainData/npy/WORM_all/npy')
data_path = '/home/bsrl/RL/WORMROBOT/TrainData/npy/WORM_all/leave/11110np1'
# data_path = '/home/bsrl/RL/WORMROBOT/TrainData/npy/WORM_all/leave/11100np1'
# For each segment
# data_path = '/home/bsrl/RL/WORMROBOT/TrainData/npy/WORM_EachSeg/npy'
# For all segment
# data_path = '/home/bsrl/RL/WORMROBOT/TrainData/npy/WORM_all/npy/'
# data_path = '/home/bsrl/RL/WORMROBOT/TrainData/npy/borealtc'

subfolders = os.listdir(data_path)
print(subfolders)
#for borealtc
# n_steps_options = [500]
n_steps_options = [5, 10, 25, 50, 100]
for step in n_steps_options:
    # if step == 50 or step == 100 or step == 25:
    #     continue
    print(f"\n Processing  step {step} length...")
    dir_sub = os.path.join(data_path, f"window_{step}")
    subfolders = os.listdir(dir_sub)
    # subfolders = ['train_5per']
    # subfolders = ['train_25per']
    for subfolder_split in subfolders: 
        if subfolder_split in ['train_100per', 'train_50per', 'train_25per', 'train_10per', 'train_5per']:
            continue
        subfolder = subfolder_split
        print(f"Now Processing subfolder {subfolder}")
        subfolder_path = os.path.join(dir_sub, subfolder)
        # training_modes = ['gen_pseudo_labels', 'SupCon', 'train_linear_SupCon_1p']
        for training_mode in training_modes:                                               
            # if training_mode in ['self_supervised', 'train_linear_1p']:
            #     continue
            # device = torch.device(args.device)
            device = torch.device("cuda:0")
            experiment_description = f'Step{step}_{subfolder_split}'
            match = re.search(r'\d+', subfolder_split)
            number = int(match.group()) if match else None #How percentage should consider
            data_type = args.selected_dataset
            method = 'ROBOT-WORM'
            run_description = args.run_description
            print(f'Now trainning mode {training_mode},step length {step}, number size {number}, subfolder {subfolder}')
            logs_save_dir = args.logs_save_dir
            os.makedirs(logs_save_dir, exist_ok=True)

            exec(f'from config_files.{data_type}_Configs import Config as Configs')
            configs = Configs()
            configs.features_len = step
            SEED = args.seed
            torch.manual_seed(SEED)
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.benchmark = False
            np.random.seed(SEED)

            experiment_log_dir = os.path.join(logs_save_dir, experiment_description, run_description,
                                              training_mode + f"_seed_{SEED}")
    #
            os.makedirs(experiment_log_dir, exist_ok=True)

            counter = 0
            src_counter = 0

            # Logging
            log_file_name = os.path.join(experiment_log_dir, f"logs_{datetime.now().strftime('%d_%m_%Y_%H_%M_%S')}.log")
            logger = _logger(log_file_name)
            logger.debug("=" * 45)
            logger.debug(f'Dataset: {data_type}')
            logger.debug(f'Mode:    {training_mode}')
            logger.debug("=" * 45)
            print(subfolder_path)
            train_dl, valid_dl, test_dl = data_generator(subfolder_path, configs, training_mode, number)
            logger.debug("Data loaded ...")



            model = TCN_base_Model(configs).to(device)
            if train_model_Name == "SimCLR":
                temporal_contr_model = simclr(configs, device).to(device)
            if train_model_Name == "cpc":
                temporal_contr_model = cpc(configs, device).to(device)
            if train_model_Name == "TC":
                temporal_contr_model = TC(configs, device).to(device)

            if "fine_tune" in training_mode or "ft_" in training_mode:
                # load saved model of this experiment
                if 'SupCon' not in training_mode:
                    load_from = os.path.join(
                        os.path.join(logs_save_dir, experiment_description, run_description, f"self_supervised_seed_{SEED}",
                                     "saved_models"))
                else:
                    load_from = os.path.join(
                        os.path.join(logs_save_dir, experiment_description, run_description, f"SupCon_seed_{SEED}", "saved_models"))
                chkpoint = torch.load(os.path.join(load_from, "ckp_last.pt"), map_location=device)
                pretrained_dict = chkpoint["model_state_dict"]
                model_dict = model.state_dict()
                del_list = ['logits']
                pretrained_dict_copy = pretrained_dict.copy()
                for i in pretrained_dict_copy.keys():
                    for j in del_list:
                        if j in i:
                            del pretrained_dict[i]
                model_dict.update(pretrained_dict)
                model.load_state_dict(model_dict)

            if training_mode == "gen_pseudo_labels":
                ft_perc = "1p"
                load_from = os.path.join(
                    os.path.join(logs_save_dir, experiment_description, run_description, f"ft_{ft_perc}_seed_{SEED}",
                                 "saved_models"))
                chkpoint = torch.load(os.path.join(load_from, "ckp_last.pt"), map_location=device)
                pretrained_dict = chkpoint["model_state_dict"]
                model.load_state_dict(pretrained_dict)
                print(subfolder_path)
                gen_pseudo_labels(model, train_dl, device, subfolder_path)

            if "train_linear" in training_mode or "tl" in training_mode:
                if 'SupCon' not in training_mode:
                    load_from = os.path.join(
                        os.path.join(logs_save_dir, experiment_description, run_description, f"self_supervised_seed_{SEED}",
                                     "saved_models"))
                else:
                    load_from = os.path.join(
                        os.path.join(logs_save_dir, experiment_description, run_description, f"SupCon_seed_{SEED}", "saved_models"))
                chkpoint = torch.load(os.path.join(load_from, "ckp_last.pt"), map_location=device)
                pretrained_dict = chkpoint["model_state_dict"]
                model_dict = model.state_dict()

                # 1. filter out unnecessary keys
                pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}

                # delete these parameters (Ex: the linear layer at the end)
                del_list = ['logits']
                pretrained_dict_copy = pretrained_dict.copy()
                for i in pretrained_dict_copy.keys():
                    for j in del_list:
                        if j in i:
                            del pretrained_dict[i]

                model_dict.update(pretrained_dict)
                model.load_state_dict(model_dict)
                set_requires_grad(model, pretrained_dict, requires_grad=False)  # Freeze everything except last layer.

            if training_mode == "random_init":
                model_dict = model.state_dict()

                # delete all the parameters except for logits
                del_list = ['logits']
                pretrained_dict_copy = model_dict.copy()
                for i in pretrained_dict_copy.keys():
                    for j in del_list:
                        if j in i:
                            del model_dict[i]
                set_requires_grad(model, model_dict, requires_grad=False)  # Freeze everything except last layer.

            if training_mode == "SupCon":
                load_from = os.path.join(
                    os.path.join(logs_save_dir, experiment_description, run_description, f"ft_1p_seed_{SEED}",
                                 "saved_models"))
                chkpoint = torch.load(os.path.join(load_from, "ckp_last.pt"), map_location=device)
                pretrained_dict = chkpoint["model_state_dict"]
                model.load_state_dict(pretrained_dict)

            model_optimizer = torch.optim.Adam(model.parameters(), lr=configs.lr, betas=(configs.beta1, configs.beta2),
                                               weight_decay=3e-4)

            temporal_contr_optimizer = torch.optim.Adam(temporal_contr_model.parameters(), lr=configs.lr,
                                                        betas=(configs.beta1, configs.beta2), weight_decay=3e-4)

            if training_mode == "self_supervised" or training_mode == "SupCon":  # to do it only once
                copy_Files(os.path.join(logs_save_dir, experiment_description, run_description), data_type)

            # Trainer
            if train_model_Name ==  "cpc":
                Trainer_cpc(model, temporal_contr_model, model_optimizer, temporal_contr_optimizer, train_dl, valid_dl, test_dl, device,
                    logger, configs, experiment_log_dir, training_mode)
            if train_model_Name == "SimCLR":
                Trainer_SimCLR(model, temporal_contr_model, model_optimizer, temporal_contr_optimizer, train_dl, valid_dl, test_dl, device,
                    logger, configs, experiment_log_dir, training_mode)
            if train_model_Name == "TC":
                Trainer(model, temporal_contr_model, model_optimizer, temporal_contr_optimizer, train_dl, valid_dl, test_dl, device,
                    logger, configs, experiment_log_dir, training_mode)
            if training_mode != "self_supervised" and training_mode != "SupCon" and training_mode != "SupCon_pseudo":
                # Testing
                if train_model_Name ==  "cpc":
                    outs = model_evaluate_cpc(model, temporal_contr_model, test_dl, device, training_mode)
                    total_loss, total_acc, pred_labels, true_labels = outs
                    _calc_metrics(pred_labels, true_labels, experiment_log_dir, args.home_path)
                if train_model_Name == "SimCLR":
                    outs = model_evaluate_SimCLR(model, temporal_contr_model, test_dl, device, training_mode)
                    total_loss, total_acc, pred_labels, true_labels = outs
                    _calc_metrics(pred_labels, true_labels, experiment_log_dir, args.home_path)
                if train_model_Name == "TC":
                    outs = model_evaluate(model, temporal_contr_model, test_dl, device, training_mode)
                    total_loss, total_acc, pred_labels, true_labels = outs
                    _calc_metrics(pred_labels, true_labels, experiment_log_dir, args.home_path)

            logger.debug(f"Training time is : {datetime.now() - start_time}")