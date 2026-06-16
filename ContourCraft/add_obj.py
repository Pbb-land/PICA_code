import os
HOOD_PROJECT =  "/data1/pbb/PICA/ContourCraft"
HOOD_DATA = "/data1/pbb/PICA/ContourCraft/hood_data"

os.environ["HOOD_PROJECT"] = HOOD_PROJECT
os.environ["HOOD_DATA"] = HOOD_DATA
from utils.mesh_creation import GarmentCreator, add_pinned_verts
from utils.defaults import DEFAULTS




garment_obj_path = os.path.join(DEFAULTS.aux_data, 'garment_meshes', 'ccraft', 'cindy_020_combined.obj')
garment_obj_path = '/data1/pbb/PICA/exp/1123/A8/pcd/100000_ed.obj'
body_models_root = os.path.join(DEFAULTS.aux_data, 'body_models')

# Model type, either 'smpl' or 'smplx'
model_type = 'smplx'

# gender, either 'male`, `female` or `neutral`
gender = 'male'

# garments_dict_path = os.path.join(DEFAULTS.aux_data, 'garments_dict_smplx.pkl')
garments_dict_path = os.path.join(DEFAULTS.aux_data, 'garments_dict.pkl')

# Name of the garment to add
garment_name = 'a81123'

# Use approximate_center=True to create temlate faster. In the original paper code it was False
gc = GarmentCreator(garments_dict_path, body_models_root, model_type, gender, 
                    n_samples_lbs=0, verbose=True, coarse=True, approximate_center=True)
gc.add_garment(garment_obj_path, garment_name)