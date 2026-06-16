import os
import cv2
import pickle
import glob
import json
from cv2 import transform
import tqdm
from tqdm import trange
import numpy as np
from scipy.spatial.transform import Slerp, Rotation
from PIL import Image
import trimesh

import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F
import torch.nn as nn


from utils.graphics_utils import getWorld2View2, getProjectionMatrix, getProjectionMatrix_refine
from utils.mesh_utils import batch_rodrigues
from utils.actorhq_camera import *
from pytorch3d.transforms import *

def fov2focal(fov, pixels):
    import math
    return pixels / (2 * math.tan(fov / 2))

def focal2fov(focal, pixels):
    import math
    return 2*math.atan(pixels/(2*focal))

def get_bound_corners(bounds):
    min_x, min_y, min_z = bounds[0]
    max_x, max_y, max_z = bounds[1]
    corners_3d = np.array([
        [min_x, min_y, min_z],
        [min_x, min_y, max_z],
        [min_x, max_y, min_z],
        [min_x, max_y, max_z],
        [max_x, min_y, min_z],
        [max_x, min_y, max_z],
        [max_x, max_y, min_z],
        [max_x, max_y, max_z],
    ])
    return corners_3d

def project(xyz, K, RT):
    """
    xyz: [N, 3]
    K: [3, 3]
    RT: [3, 4]
    """
    xyz = np.dot(xyz, RT[:3, :3].T) + RT[:3, 3:].T
    xyz = np.dot(xyz, K.T)
    xy = xyz[:, :2] / xyz[:, 2:]
    return xy

def get_bound_2d_mask(bounds, K, pose, H, W):
    corners_3d = get_bound_corners(bounds)
    corners_2d = project(corners_3d, K, pose)
    corners_2d = np.round(corners_2d).astype(int)
    mask = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(mask, [corners_2d[[0, 1, 3, 2, 0]]], 1)
    cv2.fillPoly(mask, [corners_2d[[4, 5, 7, 6, 4]]], 1) # 4,5,7,6,4
    cv2.fillPoly(mask, [corners_2d[[0, 1, 5, 4, 0]]], 1)
    cv2.fillPoly(mask, [corners_2d[[2, 3, 7, 6, 2]]], 1)
    cv2.fillPoly(mask, [corners_2d[[0, 2, 6, 4, 0]]], 1)
    cv2.fillPoly(mask, [corners_2d[[1, 3, 7, 5, 1]]], 1)
    return mask

def getNerfppNorm(RTs):
    def get_center_and_diag(cam_centers):
        cam_centers = np.hstack(cam_centers)
        avg_cam_center = np.mean(cam_centers, axis=1, keepdims=True)
        center = avg_cam_center
        dist = np.linalg.norm(cam_centers - center, axis=0, keepdims=True)
        diagonal = np.max(dist)
        return center.flatten(), diagonal

    cam_centers = []

    for RT in RTs:
        R=RT[:3,:3]
        T=RT[:3,3]
        # W2C = getWorld2View2(R, T)
        W2C=RT
        C2W = np.linalg.inv(W2C)
        cam_centers.append(C2W[:3, 3:4])

    center, diagonal = get_center_and_diag(cam_centers)
    # radius = diagonal * 1.1
    radius = 1.0
    translate = -center

    return {"translate": translate, "radius": radius}

class Camera(nn.Module):
    def __init__(self, image_width,image_height,R, T, K, FoVx, FoVy, 
                 trans=np.array([0.0, 0.0, 0.0]), scale=1.0, data_device = "cuda"
                 ):
        super(Camera, self).__init__()
     
   
        self.image_width = image_width
        self.image_height = image_height

        self.FoVx = FoVx
        self.FoVy = FoVy
        try:
            self.data_device = torch.device(data_device)
        except Exception as e:
            print(e)
            print(f"[Warning] Custom device {data_device} failed, fallback to default cuda device" )
            self.data_device = torch.device("cuda")
        
       

        self.zfar = 1000.0
        self.znear = 0.001

        self.trans = trans
        self.scale = scale
        # breakpoint()
        self.world_view_transform = torch.tensor(getWorld2View2(R, T, trans, scale)).transpose(0, 1).cuda() #w2c
        # self.projection_matrix = getProjectionMatrix(znear=self.znear, zfar=self.zfar, fovX=self.FoVx, fovY=self.FoVy).transpose(0,1).cpu()
        self.projection_matrix = getProjectionMatrix_refine(torch.Tensor(K).cuda(), self.image_height, self.image_width, self.znear, self.zfar).transpose(0, 1).cuda()
        self.full_proj_transform = (self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.unsqueeze(0))).squeeze(0).cuda()
        self.camera_center = self.world_view_transform.inverse()[3, :3].cuda()
        self.R = torch.tensor(np.transpose(R)).cuda().unsqueeze(0)
        self.T = torch.tensor(T).cuda().unsqueeze(0)
        self.K = torch.tensor(K).cuda().unsqueeze(0)
    
    def set_img(self,image6d,mask,bound_mask=[]):
        self.image6d = image6d.cuda() #[4,h,w]
        self.mask = mask.cuda()#[1,h,w]
        self.bound_mask=bound_mask
        self.image_width = self.image6d.shape[2]
        self.image_height = self.image6d.shape[1]

        if len(self.bound_mask)>0:
            self.x, self.y, self.w, self.h = bound_mask
            self.x= int(self.x)
            self.y= int(self.y)
            self.h= int(self.h)
            self.w= int(self.w)

    def load_on_gpu(self,device):
        self.image6d=self.image6d.to(device)
        self.world_view_transform=self.world_view_transform.to(device)
        self.projection_matrix=self.projection_matrix.to(device)
        self.full_proj_transform=self.full_proj_transform.to(device)
        self.camera_center=self.camera_center.to(device)

def convert_to_standard_smpl(given_params: dict, use_pca: bool = True, device: str = 'cpu'):
    """
    Convert ActorsHQ format to MPI
    give params contains ext_pose which is equvalent to the full pose (without PCA) In IR8 representation, the rotation is global: to convert the model R'@(Rv + T) + T' and the new global rotaion and translation are R'@R and R'@T + T' given_params: dict
    """
    assert 'poses' in given_params
    num_body_joints = 22 * 3

    global_orient = given_params['Rh']
    body_pose = given_params['poses'][:, 3:num_body_joints]
    jaw_pose = given_params['poses'][:, num_body_joints + 0 : num_body_joints + 3]
    leye_pose = given_params['poses'][:, num_body_joints + 3 : num_body_joints + 6]
    reye_pose = given_params['poses'][:, num_body_joints + 6 : num_body_joints + 9]
    if use_pca:
        left_hand_pose = given_params['poses'][:, num_body_joints + 9 : num_body_joints + 9 + 6]
        right_hand_pose = given_params['poses'][:, num_body_joints + 9 + 6 : num_body_joints + 15 + 6]
    else:
        left_hand_pose = given_params['poses'][:, 75:120]
        right_hand_pose = given_params['poses'][:, 120:165]
    return_dict = dict(
    body_pose=body_pose,
    betas=given_params['shapes'],
    global_orient=global_orient,
    transl=given_params['Th'],
    left_hand_pose=left_hand_pose,
    right_hand_pose=right_hand_pose,
    jaw_pose=jaw_pose,
    leye_pose=leye_pose,
    reye_pose=reye_pose,
    expression=given_params['expression'],
    )
    if isinstance(body_pose, np.ndarray):
        return_dict = {k: torch.from_numpy(v).to(device) for k, v in return_dict.items()}
    return return_dict






class SMPLX_para():
    def __init__(self, smpl_para_path):
        if smpl_para_path.endswith('.json'):
            para = json.load(open(smpl_para_path, 'r'))[0]
            # print(smpl_para_path)
            para["poses"]=torch.tensor(para["poses"]).type(torch.float32) #[1,87]
            para["shapes"]=torch.tensor(para["shapes"]).type(torch.float32) #[1,10]
    
            para['Rh']=torch.tensor(para['Rh']).float()#[1,3]
            para['Th']=torch.tensor(para['Th']).float()#[1,3]
            para['expression']=torch.tensor(para['expression']).float()

            para=convert_to_standard_smpl(para)
            # breakpoint()
            self.body_pose=para["body_pose"] #[1,63]
            self.betas=para["betas"] #[1,10]
            self.left_hand_pose=para["left_hand_pose"]
            self.right_hand_pose=para["right_hand_pose"]
            self.expression=para["expression"]
            self.global_orient=para['global_orient']#[1,3]
            self.transl=para['transl']#[1,3]
            self.reye_pose=para["reye_pose"]
            self.jaw_pose=para["jaw_pose"]
            self.leye_pose=para["leye_pose"]
        else:
            para=np.load(smpl_para_path,allow_pickle=True).item()
            para = dict(para)
            para = {k: torch.from_numpy(v.astype(np.float32)) for k, v in para.items()}
            self.body_pose=para["body_pose"] #[1,66]
           
            self.betas=para["betas"] #[1,10]
            self.left_hand_pose=para["left_hand_pose"]
            self.right_hand_pose=para["right_hand_pose"]
            self.expression=para["expression"]
            self.global_orient=para['global_orient']#[1,3]
            self.transl=para['transl']#[1,3]
            self.reye_pose=torch.zeros(1,3)
            self.jaw_pose=para["jaw_pose"]
            self.leye_pose=torch.zeros(1,3)


def get_actorhq_camera(camera_path,downscale=1):
    cameras=read_calibration_csv(camera_path)

    K = []
    RT = []

    lower_row = np.array([[0., 0., 0., 1.]])
    for i in range(len(cameras)):
        intrinsic_matrix = np.array(cameras[i].intrinsic_matrix())
        # if downscale>1:
        #     intrinsic_matrix[:2] = intrinsic_matrix[:2] /downscale
        K.append(intrinsic_matrix)
        
        RT.append(np.array(np.linalg.inv(cameras[i].extrinsic_matrix_cam2world())))
    
 
    cam_info=getNerfppNorm(RT)  
    
    return K, RT, cam_info 


def load_actorhq_data(type,cfg,hood_test=False,test_view1=-1,test_view2=-1):
    scale=cfg.data.scale
    start_frame=cfg.data.start_frame
    n_train=cfg.data.n_train
    if hood_test:
        n_test=cfg.data.n_hood_test
    else:    
        n_test=cfg.data.n_test

    downscale=cfg.data.downscale
    path=cfg.data.data_root
    bg=cfg.train.bg
    used_frame = np.loadtxt(path+f'/{scale}/used_frame.txt')
    ann_file=os.path.join(path+f'/{scale}/calibration.csv')
   
    K,RT,cam_extent=get_actorhq_camera(ann_file)
   
    cfg.cam_ratio=cam_extent["radius"]
    
    t_index=[]
    Camera_list=[]
    ntime=n_train#帧数


    
    # load SMPL-X para per-frame
    smpl_paras=[]
    smpl_dir = 'smplx_angs'
    print("load SMPL-X para per-frame")
    if type=='train':
        ntime = n_train
    else:
        ntime=n_test
    for j in trange(start_frame,start_frame+ntime):
        frame=used_frame[j].astype(np.int32)
        smpl_para_path=os.path.join(path+f'/{smpl_dir}/{frame:06d}.npy')
        smpl_para=SMPLX_para(smpl_para_path)
        smpl_paras.append(smpl_para)
    prev_smpl_paras=[]
    for j in range(2):
        if start_frame>=2:
            i=(start_frame-2)+j
            frame=used_frame[i].astype(np.int32)
            smpl_para_path=os.path.join(path+f'/{smpl_dir}/{frame:06d}.npy')

            smpl_para=SMPLX_para(smpl_para_path)
            prev_smpl_paras.append(smpl_para)
        else:
            i = start_frame
            frame=used_frame[i].astype(np.int32)
            smpl_para_path=os.path.join(path+f'/{smpl_dir}/{j:06d}.npy')
            smpl_para=SMPLX_para(smpl_para_path)
            prev_smpl_paras.append(smpl_para)

    if type=='train':
        view = cfg.train.train_view
            #process cameras per-view
        print("process cameras per-view")
        for cam_view in trange(len(RT)):
            img_path = os.path.join(path, f'{scale}/rgbs/Cam{(cam_view+1):03d}/Cam{(cam_view+1):03d}_rgb{0:06d}.jpg')
            image = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
            H,W=image.shape[:2]
            Rot=RT[cam_view][:3,:3]
            Rot=np.transpose(Rot)
            Trans=RT[cam_view][:3, 3]
            
            if downscale>1:
                new_dim=[W//downscale,H//downscale]
                intrinsic_matrix = K[cam_view].copy() 
                intrinsic_matrix[0]=intrinsic_matrix[0]*new_dim[0]/W
                intrinsic_matrix[1]=intrinsic_matrix[1]*new_dim[1]/H
                W,H = new_dim[0],new_dim[1]
                cfg.W,cfg.H = W,H
            else:      
                intrinsic_matrix = K[cam_view].copy()
            fx,fy=intrinsic_matrix[0,0],intrinsic_matrix[1,1]
            FoVx=focal2fov(fx,W)
            FoVy=focal2fov(fy,H)
            camera = Camera(W,H,Rot, Trans, intrinsic_matrix, FoVx, FoVy)
            Camera_list.append(camera)
    else:
        ntime=n_test
        view=[test_view1,test_view2]
        pose0 = RT[test_view1-1]
        pose1 = RT[test_view2-1]
        #print(pose0,pose1)
        rots = Rotation.from_matrix(np.stack([pose0[:3, :3], pose1[:3, :3]]))
        slerp = Slerp([0, 1], rots)
        
        test_poses = []
    
        for i in range(n_test):
            ratio = np.sin(((i / n_test) - 0.5) * np.pi) * 0.5 + 0.5
            pose = np.eye(4, dtype=np.float64)
            pose[:3, :3] = slerp(ratio).as_matrix()
            pose[:3, 3] = (1 - ratio) * pose0[:3, 3] + ratio * pose1[:3, 3]       
            test_poses.append(pose)
        
        for frame in trange(len(test_poses)):
            img_path = os.path.join(path, f'{scale}/rgbs/Cam{test_view1:03d}/Cam{test_view1:03d}_rgb{0:06d}.jpg')
            image = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
            H,W=image.shape[:2]
            Rot=test_poses[frame][:3,:3]
            Rot=np.transpose(Rot)
            Trans=test_poses[frame][:3, 3]
            
            if downscale>1:
                new_dim=[W//downscale,H//downscale]
                intrinsic_matrix = K[test_view1-1].copy() 
                intrinsic_matrix[0]=intrinsic_matrix[0]*new_dim[0]/W
                intrinsic_matrix[1]=intrinsic_matrix[1]*new_dim[1]/H
                W,H = new_dim[0],new_dim[1]
            else:      
                intrinsic_matrix = K[test_view1-1].copy()
            fx,fy=intrinsic_matrix[0,0],intrinsic_matrix[1,1]
            FoVx=focal2fov(fx,W)
            FoVy=focal2fov(fy,H)
            camera = Camera(W,H,Rot, Trans, intrinsic_matrix, FoVx, FoVy)
            Camera_list.append(camera)
        # test_poses = np.stack(test_poses, axis=0).astype(np.float64)
    
    img_list=[]

    if type== 'train':
        for c in range(len(view)):#i表示数据集中的第几个视角
            i=view[c]
            for step in range(start_frame,start_frame+ntime):
                t_index = step - start_frame
                j=used_frame[step].astype(np.int32)
                img_list.append((i,j,t_index))   
        return img_list,Camera_list,smpl_paras,prev_smpl_paras,None

    else:
        for t_index in range(0,ntime):          
            step= t_index+ start_frame
            j=used_frame[step].astype(np.int32)
            img_list.append((view[0],j,t_index))    
  
     
        
        return img_list,Camera_list,smpl_paras,prev_smpl_paras,None



    





def get_data_loader(data_type):
    return load_actorhq_data
   


def get_cam_loader(data_type):
    return get_actorhq_camera
   

def get_camera_ratio(cfg):
    data_type=cfg.data.data_type
    downscale=cfg.data.downscale
    load_cam_info=get_cam_loader(data_type)
    path=cfg.data.data_root

    scale = cfg.data.scale
    ann_file=os.path.join(path+f'/{scale}/calibration.csv')

    K,RT,cam_extent=get_actorhq_camera(ann_file)

    cfg.cam_ratio=cam_extent["radius"].tolist()
 

class GaussianDataset:
    def __init__(self,cfg, device, hood_test=False, type='train',test_view1=-1,test_view2=-1):
        super().__init__()
        
        self.cfg = cfg

        self.device = device
        self.type = type # train, valid, test



        self.training = self.type in ['train', 'all', 'trainval']

        self.bg=cfg.train.bg
        data_type=cfg.data.data_type
        load_data=get_data_loader(data_type)
        n_test=cfg.data.n_test
        start_frame=cfg.data.start_frame
        self.path=cfg.data.data_root
 
        self.downscale=cfg.data.downscale
        self.scale = cfg.data.scale


        
        if type=='train':
            # print('init',cfg.data.n_train)
            self.img_list,self.Camera_list,self.para,self.prev_para,self.D=load_data('train',cfg)
      

        else:      
            self.img_list,self.Camera_list,self.para,self.prev_para,self.D = load_data('test', cfg, hood_test,test_view1, test_view2)

        #get sequence
        pose_sequence_path = os.path.join(cfg.workspace,'pose_sequence.pkl')
        os.makedirs(cfg.workspace,exist_ok=True)
        import pickle
     
        pose_sequence={}
        betas = []
        transl =[]
        global_orient=[]
        body_pose=[]
        expressions=[]
        left_hand_pose=[]
        right_hand_pose=[]
        jaw_pose=[]
        
        for i in range(2): #load -2 -1帧，因为hood从第3帧开始预测
            para=self.prev_para[i]
            betas.append(para.betas.detach().clone())
            transl.append(para.transl.detach().clone())
            global_orient.append(para.global_orient.detach().clone())
            body_pose.append(para.body_pose.detach().clone())
            expressions.append(para.expression.detach().clone())
            left_hand_pose.append(para.left_hand_pose.detach().clone())
            right_hand_pose.append(para.right_hand_pose.detach().clone())
            jaw_pose.append(para.jaw_pose.detach().clone())
        for i in range(len(self.para)):
            para=self.para[i]
            betas.append(para.betas.detach().clone())
            transl.append(para.transl.detach().clone())
            global_orient.append(para.global_orient.detach().clone())
            body_pose.append(para.body_pose.detach().clone())
            expressions.append(para.expression.detach().clone())
            left_hand_pose.append(para.left_hand_pose.detach().clone())
            right_hand_pose.append(para.right_hand_pose.detach().clone())
            jaw_pose.append(para.jaw_pose.detach().clone())

        transl=torch.cat(transl,dim=0)
        global_orient=torch.cat(global_orient,dim=0)
        body_pose=torch.cat(body_pose,dim=0)
        betas=torch.cat(betas,dim=0)
        expressions=torch.cat(expressions,dim=0)
        left_hand_pose=torch.cat(left_hand_pose,dim=0)
        right_hand_pose=torch.cat(right_hand_pose,dim=0)
        jaw_pose=torch.cat(jaw_pose,dim=0)
        pose_sequence={
            'body_pose':body_pose, #[N,63]
            'betas':betas,#[N,10]
            'expressions':expressions,#[N,10]
            'global_orient':global_orient,#[N,3]
            'transl':transl, #[N,3]
            'left_hand_pose':left_hand_pose, #[N,45]
            'right_hand_pose':right_hand_pose,#[N,45]
            'jaw_pose':jaw_pose #[N,3]
        }
    
        with open(pose_sequence_path, 'wb') as f:
            pickle.dump(pose_sequence, f)
        

    def collate(self, index):
        B = len(index) # a list of length 1
   
        if self.type=='train':
            view, frame,t_index = self.img_list[index[0]]
            img_path = os.path.join(self.path, f'{self.scale}/rgbs/Cam{view:03d}/Cam{view:03d}_rgb{frame:06d}.jpg')
            if self.cfg.data.obj == 'a3':
                msk_path = os.path.join(self.path, f'{self.scale}/new_masks/Cam{view:03d}/Cam{view:03d}_mask{frame:06d}.png')
            else:
                msk_path = os.path.join(self.path, f'{self.scale}/masks/Cam{view:03d}/Cam{view:03d}_mask{frame:06d}.png')
            pname=os.path.join(self.path, f'{self.scale}/sam/{view:03d}_{frame:06d}.png')
            underpname= os.path.join(self.path, f'{self.scale}/sam_down/{view:03d}_{frame:06d}.png')

            bound_mask = np.loadtxt(os.path.join(self.path, f'{self.scale}/rects/Cam{view:03d}/{frame:06d}.txt'))
            mask=cv2.imread(msk_path)
            mask=mask[:,:,-1]
            mask = mask[:,:,None].repeat(3,axis=2)
            mask[mask!=0]=1
        
            parsing=cv2.imread(pname)
            gt_parsing = np.zeros_like(parsing)
            parsing=parsing[:,:,-1]
            parsing[parsing>0]=1.

            gt_parsing[:,:,0] = parsing

            if hasattr(self.cfg.data,'under_mesh') and self.cfg.data.under_mesh!='' and os.path.exists(underpname):
                underparsing=cv2.imread(underpname)
                underparsing=underparsing[:,:,-1]
                underparsing[underparsing>0]=1.
                gt_parsing[:,:,1] = underparsing

            gt_parsing[:,:,2] = mask[:,:,0]
            gt_parsing[:,:,2] = gt_parsing[:,:,2] - gt_parsing[:,:,1] - gt_parsing[:,:,0]

            if self.bg==1:
                background=np.ones_like(mask)*255
            else:
                background=np.zeros_like(mask)
            image = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)*mask+(1-mask)*background # [H, W, 3]
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = image.astype(np.float32) / 255 # [H, W, 3]    
            H,W=image.shape[:2]

            if self.downscale>1:
                new_dim=[W//self.downscale,H//self.downscale]      
                image=cv2.resize(image,(new_dim[0], new_dim[1]), interpolation=cv2.INTER_AREA)
                mask=cv2.resize(mask,(new_dim[0], new_dim[1]), interpolation=cv2.INTER_AREA)
                gt_parsing=cv2.resize(gt_parsing,(new_dim[0], new_dim[1]), interpolation=cv2.INTER_AREA)
                H, W = image.shape[:2]
                x,y,w,h = bound_mask
                new_x, new_y, new_w, new_h = x//self.downscale, y//self.downscale, w//self.downscale, h//self.downscale
                bound_mask = [new_x, new_y, new_w, new_h]
            
            image6d=torch.cat([torch.from_numpy(image.clip(0,1)),torch.from_numpy(gt_parsing)],dim=-1).permute(2,0,1).float()
            mask = torch.from_numpy(mask).permute(2,0,1)[:1,:,:]
            
            camera = self.Camera_list[view-1]
            camera.set_img(image6d,mask,bound_mask=bound_mask)


        else:
            view, frame,t_index = self.img_list[index[0]]
        
            camera = self.Camera_list[t_index]
       
        results = {
            'camera': [camera],
            't_index': t_index,
            'smpl_params': self.para ,  
  
        }
    
        return results

    def dataloader(self, shuffle = False):
        size = len(self.img_list)

        loader = DataLoader(list(range(size)), batch_size=1, collate_fn=self.collate, shuffle=shuffle, num_workers=0)
        # loader._data = self # an ugly fix... we need to access error_map & poses in trainer.
        loader.has_gt = (self.type=='train')
        return loader