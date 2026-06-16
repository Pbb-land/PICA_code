import array
import os
import torch
import matplotlib.pyplot as plt
from PIL import Image
# Util function for loading meshes
from pytorch3d.io import load_objs_as_meshes, load_obj
import pickle
# Data structures and functions for rendering
from pytorch3d.structures import Meshes
from pytorch3d.vis.plotly_vis import AxisArgs, plot_batch_individually, plot_scene
from pytorch3d.vis.texture_vis import texturesuv_image_matplotlib
from pytorch3d.renderer import (
    look_at_view_transform,
    FoVPerspectiveCameras, 
    PointLights, 
    DirectionalLights, 
    Materials, 
    RasterizationSettings, 
    MeshRenderer, 
    MeshRasterizer,  
    SoftPhongShader,
    TexturesUV,
    TexturesVertex
)

# add path for demo utils functions 
import sys
import os
sys.path.append(os.path.abspath(''))

import cv2
import trimesh
import numpy as np
from tqdm import trange

def pickle_load(file):
    """
    Load a pickle file.
    """
    with open(file, 'rb') as f:
        loadout = pickle.load(f)

    return loadout


# Setup
if torch.cuda.is_available():
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
else:
    device = torch.device("cpu")


camera_path=None
camera_path = '/data1/pbb/PICA/Data/actorshq/Actor08/Sequence1/4x/calibration.csv'
if camera_path==None:
    R, T = look_at_view_transform(2, 0, 0)
    # breakpoint()
    T[:,1]-= 0.9
    cameras = FoVOrthographicCameras(device=device, R=R, T=T, znear=0.01)
    breakpoint()
else:
    from ..PICA.gaussian.provider import 
    K,RT,cam_extent = get_actorhq_camera(camera_path)
    breakpoint()
    i=127
    cams = np.load(camera_path, allow_pickle=True).item()
    rot = cams['R'][i]
    R=torch.tensor(rot).float().unsqueeze(0)
    # rot=torch.tensor(rot).float().unsqueeze(0)
    trans= cams['T'][i][:,0]
    T=torch.tensor(trans).float().unsqueeze(0)
    cameras = FoVOrthographicCameras(device=device, R=R, T=T, znear=0.01)


raster_settings = RasterizationSettings(
    image_size=512, 
    blur_radius=0.0, 
    faces_per_pixel=1, 
)

lights = PointLights(device=device, location=[[0.0, 0.0, 2.0]])

renderer = MeshRenderer(
    rasterizer=MeshRasterizer(
        cameras=cameras, 
        raster_settings=raster_settings
    ),
    shader=SoftPhongShader(
        device=device, 
        cameras=cameras,
        lights=lights
    )
)

materials = Materials(
    device=device,
    specular_color=[[0.0, 1.0, 0.0]],
    shininess=10.0
)



save_dir='./render_results'
os.makedirs(save_dir,exist_ok=True)
obj_filename = '/data1/pbb/PICA/ContourCraft/hood_data/temp/output.pkl'
traj_dict = pickle_load(obj_filename)
pos = traj_dict['pred']
body=traj_dict['obstacle']

# test_batch_input =torch.load('./test_batch.pt')
# body = test_batch_input[:,:10475,:]
# pos = test_batch_input[:,10475:,:]

cloth_faces = torch.from_numpy(traj_dict['cloth_faces']).to(device).unsqueeze(0)
body_faces = torch.from_numpy(traj_dict['obstacle_faces']).to(device).unsqueeze(0)

for i in trange(pos.shape[0]):

    body_verts = torch.tensor(body[i]).to(device).float().reshape(1,-1,3)
    verts = torch.tensor(pos[i]).to(device).float().reshape(1,-1,3)
    faces = cloth_faces
    color = torch.tensor([230., 216., 173.]).expand(len(pos[0]),3).to(device).float().reshape(1,-1,3)/255.
    body_color = torch.tensor([211., 211., 211.]).expand(len(body[0]),3).to(device).float().reshape(1,-1,3)/255.
    color=torch.cat([body_color,color],dim=1)
    # print("color:", color.shape)
    # print("tex ori:", torch.ones_like(verts).reshape(1,-1,3).shape)

  
    # v_list.append(body_verts)
    # v_list.append(verts)
    # f_list.append(body_faces)
    # f_list.append(faces)
    verts=torch.cat([body_verts,verts],dim=1)
    faces=torch.cat([body_faces,faces+body_verts.shape[1]],dim=1)

    mesh = Meshes(verts=verts, faces=faces, textures=TexturesVertex(color))


    images = renderer(mesh,cameras=cameras, lights=lights)


    images=torch.clamp(images*255.,min=0.,max=255.).cpu().numpy().astype(np.uint8)

    save_path = f'./render_results/{i:04d}.jpg'

    cv2.imwrite(save_path, images[0, ..., :3])
  

