import os

HOOD_PROJECT =  "/data1/pbb/ContourCraft"
HOOD_DATA = "/data1/pbb/ContourCraft/hood_data"

os.environ["HOOD_PROJECT"] = HOOD_PROJECT
os.environ["HOOD_DATA"] = HOOD_DATA


from utils.validation import apply_material_params
from utils.validation import load_runner_from_checkpoint
from utils.arguments import load_params
from utils.common import move2device
from utils.io import pickle_dump
from utils.defaults import DEFAULTS
from pathlib import Path


# Set material paramenters, see configs/cvpr.yaml for the training ranges for each parameter
material_dict = dict()
material_dict['density'] = 0.20022
material_dict['lame_mu'] = 23600.0
material_dict['lame_lambda'] = 44400
material_dict['bending_coeff'] = 3.962e-05


# ====================================================================================================

models_dir = Path(DEFAULTS.data_root) / 'trained_models'

# Choose the model and the configuration file

# config_name = 'cvpr_baselines/fine15'
# checkpoint_path = models_dir / 'fine15.pth'

# config_name = 'cvpr_baselines/fine48'
# checkpoint_path = models_dir / 'fine48.pth'

# config_name = 'cvpr'
# checkpoint_path = models_dir / 'cvpr_submission.pth'

# config_name = 'postcvpr'
# checkpoint_path = models_dir / 'postcvpr.pth'

config_name = 'contourcraft'
checkpoint_path = models_dir / 'contourcraft.pth'


# ====================================================================================================


# load the config from .yaml file and load .py modules specified there
modules, experiment_config = load_params(config_name)

# modify the config to use it in validation 
experiment_config = apply_material_params(experiment_config, material_dict)

# load Runner object and the .py module it is declared in
runner_module, runner = load_runner_from_checkpoint(checkpoint_path, modules, experiment_config)




# file with the pose sequence
from utils.validation import create_postcvpr_one_sequence_dataloader

# If True, the SMPL(-X) poses are slightly modified to avoid hand-body self-penetrations. The technique is adopted from the code of SNUG 
separate_arms = True

# path to the pose sequence file
sequence_path =  '/data1/pbb/PICA/assets/AMASS/CMU/01/01_01_stageii.npz'

# sequence_path ='/data1/pbb/PICA/exp/demonet2/A8/pose_sequence.pkl'
# name of the garment to simulate
garment_name = 'a81122'

# It can be a comma-separated list of individual garments
# garment_name = 'cindy_020::bottom_skirt, cindy_020::top_blouse'

garment_dict_file = 'garments_dict.pkl'


# gender of the body model, sould be the same as the one used to create the garment
gender = 'male'

# ====================================================================================================

# Choose the type of the pose sequence you want to use: 'cmu_npz_smpl', 'cmu_npz_smplx', 'hood_pkl'

# to use AMASS SMPL-X pose sequence
sequence_loader = 'cmu_npz_smplx'

# to use AMASS SMPL pose sequence
# sequence_loader = 'cmu_npz_smpl

# to use our (legacy) SMPL pose sequence
# sequence_loader = 'hood_pkl'


# ====================================================================================================


dataloader = create_postcvpr_one_sequence_dataloader(sequence_path, garment_name, 
                                            garment_dict_file, sequence_loader=sequence_loader, 
                                            obstacle_dict_file=None)


sequence = next(iter(dataloader))
sequence = move2device(sequence, 'cuda:0')
trajectories_dict = runner.valid_rollout(sequence,  bare=True, n_steps=-1)


# Save the sequence to disk
out_path = Path(DEFAULTS.data_root) / 'temp' / 'output.pkl'
print(f"Rollout saved into {out_path}")
pickle_dump(dict(trajectories_dict), out_path)


# from utils.show import write_video 
# from aitviewer.headless import HeadlessRenderer

# # Careful!: creating more that one renderer in a single session causes an error
# renderer = None


# out_path = Path(DEFAULTS.data_root) / 'temp' / 'output.pkl'
# out_video = Path(DEFAULTS.data_root) / 'temp' / 'output.mp4'
# write_video(out_path, out_video, renderer)