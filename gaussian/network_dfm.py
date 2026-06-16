import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.functional import jacobian
import os
import shutil
import trimesh
import networkx
import glob

import numpy as np
from .network_util import initseq
from pytorch3d.ops import knn_points
from plyfile import PlyData, PlyElement
from simple_knn._C import distCUDA2

from pytorch3d.transforms import *
from pytorch3d import io as pt3dio
from pytorch3d.loss import chamfer_distance

from scipy.spatial import cKDTree
import networkx as nx

from scipy.spatial import cKDTree

from utils.sh_utils import RGB2SH

from utils.geometry import find_connected_faces, get_edge_list
from utils.system_utils import mkdir_p
from utils.general_utils import inverse_sigmoid, get_expon_lr_func, build_rotation
from utils.graphics_utils import *
from utils.general_utils import strip_symmetric, build_scaling_rotation, DCTBasis, DCTSpace

from utils.mesh_utils import *
from .Deformer import MLPTranslator, MLPTranslatorPose
from .mlp_delta_weight_lbs import LBSOffsetDecoder, BodyPoseRefiner,BodyPoseRefinerPose
from .color_net import Color_Net
from utils.general_utils import compute_Jacobian, GMRobustError

from utils.loss_utils import l2_loss, l1_loss
# from knn_cuda import KNN
from ContourCraft.utils.mesh_creation import *
from ContourCraft.utils.common import add_field_to_pyg_batch,relative_between_log,relative_between, triangles_to_edges,copy_pyg_batch
from ContourCraft.utils.cloth_and_material import  make_Dm_inv, get_face_connectivity_combined
from sklearn import neighbors
from tqdm import trange
from ContourCraft.runners.utils.collision import calc_direction
from ContourCraft.models.ccraft import create#, get_relative_pos
from ContourCraft.utils.arguments import load_params_custom,create_module

from torch_geometric.data import HeteroData

from .shadow_module import ShadowModule
from .net import Net


from utils.smplx_exavatar import SMPLX_ex

class Dataset:
    def __init__(self,sample):
        self.sample=sample
        self._len=1


    def __getitem__(self, item: int) -> HeteroData:
 
        return self.sample

    def __len__(self) -> int:
        return self._len

def gaussian_3d_coeff(xyzs, covs):
    # xyzs: [N, 3]
    # covs: [N, 6]
    x, y, z = xyzs[:, 0], xyzs[:, 1], xyzs[:, 2]
    a, b, c, d, e, f = covs[:, 0], covs[:, 1], covs[:, 2], covs[:, 3], covs[:, 4], covs[:, 5]

    # eps must be small enough !!!
    inv_det = 1 / (a * d * f + 2 * e * c * b - e**2 * a - c**2 * d - b**2 * f + 1e-24)
    inv_a = (d * f - e**2) * inv_det
    inv_b = (e * c - b * f) * inv_det
    inv_c = (e * b - c * d) * inv_det
    inv_d = (a * f - c**2) * inv_det
    inv_e = (b * c - e * a) * inv_det
    inv_f = (a * d - b**2) * inv_det

    power = -0.5 * (x**2 * inv_a + y**2 * inv_d + z**2 * inv_f) - x * y * inv_b - x * z * inv_c - y * z * inv_e

    power[power > 0] = -1e10 # abnormal values... make weights 0
        
    return torch.exp(power)

class GaussianModel:

    def setup_functions(self):
        def build_covariance_from_scaling_rotation(scaling, scaling_modifier, rotation, transform=None):
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            actual_covariance = L @ L.transpose(1, 2)
            if transform is not None:
                actual_covariance = transform @ actual_covariance
                actual_covariance = actual_covariance @ transform.transpose(1, 2)
            symm = strip_symmetric(actual_covariance)
            return symm
        
        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log

        self.covariance_activation = build_covariance_from_scaling_rotation

        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid

        self.rotation_activation = torch.nn.functional.normalize


    def __init__(self,  cfg, smpl_paras):
        self.active_sh_degree = 0
        self.step_num = 0
   
        self.max_sh_degree = cfg.sh_degree  
        self._xyz = torch.empty(0)
        self._features_dc = torch.empty(0)
        self._features_rest = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._opacity = torch.empty(0)
        self._weights = torch.empty(0)
        self._posedirs=torch.empty(0)
        self._shapedirs=torch.empty(0)
      
       

        self.optimizer = None
        self.Normaler=VertexNormals()
        self.spatial_lr_scale = 0
        self.re_compute_flag=0
        self.face_normaler = FaceNormals()

        self.body_model = SMPLX(model_path = 'assets/smplx/SMPLX_NEUTRAL.npz',device='cuda',use_pca = False, num_pca_comps = 45, flat_hand_mean = True, batch_size = 1)
        self.total_bones = 21
     
        self.body_verts_num = self.body_model.v_template.shape[0]

     
        self.bary_coord = torch.empty(0)
        self.normal_deplace = torch.empty(0)

        self.body_laplacian=None
        self.ed_laplacian=None
        self.closest_body_index=None
        self.closest_under_index= None
        self.closest_under_mask=None
        self.verts_closest_face = None
      
        if cfg.dfm_net.time_cond or cfg.dfm_net.time_noise:
            self.deformer=MLPTranslator(cfg, multires = 10)
            self.cloth_deformer = MLPTranslator(cfg, multires = 10)
            if cfg.dfm_net.time_cond:
                self.cond=((0.1*torch.randn(cfg.time_feature_lenth,cfg.data.n_train//5)).matmul(DCTSpace(cfg.data.n_train//5,cfg.data.n_train))).transpose(0,1).cuda()
                self.cond.requires_grad_()
            else:
                self.cond=torch.zeros(1).requires_grad_() 
        else:
            self.deformer = MLPTranslatorPose(cfg, multires = 10)
            self.cloth_deformer = MLPTranslatorPose(cfg, multires = 10)
            self.cond=torch.zeros(1).requires_grad_()
        self.cloth_cond = None

        self.deformer.cuda()
        self.cloth_deformer.cuda()

        self.color_net=Color_Net(cfg)
        self.color_net.cuda()

        if cfg.shadow_module.net=='mlp':
            self.shadow_module = ShadowModule(cfg.shadow_module)
        else:
            self.shadow_module = Net(cfg.shadow_module.layers)
        self.shadow_module.cuda()
     
        self.cloth_color_net = None
        if cfg.data.Body_model == 'SMPLX' or cfg.data.Body_model == 'SMPLX_ex':
            self.lweight_offset_decoder = LBSOffsetDecoder(total_bones=55)
        else:
            self.lweight_offset_decoder = LBSOffsetDecoder(total_bones=24)
        self.lweight_offset_decoder.cuda()
        self.pose_refiner = BodyPoseRefinerPose(total_bones=self.total_bones,)
        self.pose_refiner.cuda()


        self.setup_functions()
        self.training=True
        self.cfg=cfg
        
        self.over_v_mass = None
        self.over_rest_pos = None
        self.materials_coeff_input = None

        hood_cfg=self.cfg.hood.cfg_path
     
        hood_model_path=self.cfg.hood.model_path
        self.regular_ts = 1./30
        self.initial_ts = 1./3

        modules,experiment_config = load_params_custom(hood_cfg)
        self.hood_mcfg = experiment_config
    
        criterions_cfg=experiment_config['criterions']
        model_cfg=experiment_config['model']
       
        module_name = list(model_cfg.keys())[0]
        model_cfg = model_cfg[module_name]

        self.hood_model = create(model_cfg)
        state_dict=torch.load(hood_model_path)
        self.hood_model.load_state_dict(state_dict)

        self.criterion_dict_hood = {}
        for criterion_name, criterion_module in modules['criterions'].items():
            
            criterion = create_module(criterion_module, criterions_cfg,
                                    module_name=criterion_name)
            if hasattr(criterion, 'name'):
                criterion_name = criterion.name
            self.criterion_dict_hood[criterion_name] = criterion

    def capture(self):
        return (
            self.active_sh_degree,
            self.step_num,
            self._xyz,
            self._features_dc,
            self._features_rest,
            self._scaling,
            self._rotation,
            self._opacity,
            self._weights,
            self._posedirs,
            self._shapedirs,
            self._labels,
            self._labels3D,
            self._body_edges,
            self.body_model,
            self._ED_labels,
            self._ED_labels3D,
            self._ED_edges,
            self._ED_faces,
            self.under_EDfaces,
            self.hair_faces,
            self.body_verts_num,
            self.cloth_verts_num,
            self.garment_id,
            self.ed_connected_faces,
            self.closest_body_index,
            self.closest_under_index,
            self.closest_under_mask,
            self.bary_coord,
            self.normal_deplace,
            self.cond,
            self.deformer.state_dict(),
            self.cloth_deformer.state_dict(),
            self.color_net.state_dict(),
            self.shadow_module.state_dict(),
            self.lweight_offset_decoder.state_dict(),
            self.pose_refiner.state_dict(), 
            self.init_pos,
            self.body_pos,
            self.cloth_pos,
            self.optimizer.state_dict(),
            self.spatial_lr_scale,
            self.hood_model.state_dict(),
            self.materials_coeff_input,
            self.over_rest_pos,
            self.over_v_mass
            )
          
    def restore(self, model_args, training_args,iter=0):
        self.training_setup(training_args,iter = iter)
        (self.active_sh_degree, 
        self.step_num,
        self._xyz, 
        self._features_dc, 
        self._features_rest,
        self._scaling, 
        self._rotation, 
        self._opacity,
        self._weights,
        self._posedirs,
        self._shapedirs,
        self._labels,
        self._labels3D,
        self._body_edges,
        self.body_model,
        self._ED_labels,
        self._ED_labels3D,
        self._ED_edges,
        self._ED_faces,
        self.under_EDfaces,
        self.hair_faces,
        self.body_verts_num,
        self.cloth_verts_num,
        self.garment_id,
        self.ed_connected_faces,
        self.closest_body_index,
        self.closest_under_index,
        self.closest_under_mask,
        self.bary_coord,
        self.normal_deplace,
        self.cond,
        deformer_dict,
        cloth_deformer_dict,
        color_dict,
        shadow_dict,
        lweight_offset_decoder_dict,
        pose_refiner_dict, 
        self.init_pos,
        self.body_pos,
        self.cloth_pos,
        opt_dict, 
        self.spatial_lr_scale,
        hood_stat_dict,
        self.materials_coeff_input,
        self.over_rest_pos,
        self.over_v_mass
        ) = model_args

        self.hood_model.load_state_dict(hood_stat_dict)
        self.deformer.load_state_dict(deformer_dict)
        self.cloth_deformer.load_state_dict(cloth_deformer_dict)
        self.color_net.load_state_dict(color_dict)
        self.shadow_module.load_state_dict(shadow_dict)
        self.pose_refiner.load_state_dict(pose_refiner_dict)
        self.lweight_offset_decoder.load_state_dict(lweight_offset_decoder_dict)


   
        self.optimizer.load_state_dict(opt_dict)
        self.re_compute_flag=0
        
        self._body_faces = torch.from_numpy(self.body_model.faces.copy()).clone().detach().cuda()
        self.cloth_faces= self._ED_faces - self.body_verts_num
    
      

    @property
    def get_scaling(self):
        return self.scaling_activation(self._scaling)
    
    @property
    def get_rotation(self):
        return self.rotation_activation(self._rotation)
    
    @property
    def get_xyz(self):
        return self._xyz
    
    @property
    def body_rest_pos(self):
        return self._xyz[:self.body_verts_num]

    @property
    def cloth_rest_pos(self):
       
        if self.cfg.dfm_net.time_cond or self.cfg.dfm_net.time_noise:   
            v_dfmed_clothes =  self.cloth_deformer(self.get_xyz[self._ED_labels.bool()], self.cond, 3000000, batch_inds=[0])
        else:        
            v_dfmed_clothes = self.cloth_deformer(self.get_xyz[self._ED_labels.bool()], full_pose[:,3:], 3000000, batch_inds=[0])
        return v_dfmed_clothes


    def get_lbs_weight(self,iter=0):
        if iter <= self.cfg.train.weight_kick_in_iter:
            return self._weights
        else:
           
            #only cloth
            lbs_weights = self.lweight_offset_decoder(self.get_xyz[None,self._ED_labels.bool()].clone().detach())
            lbs_weights = lbs_weights.permute(0,2,1)
            cloth_bweights = torch.log(self._weights[self._ED_labels.bool()] + 1e-9) + lbs_weights[0]
            cloth_bweights = F.softmax(cloth_bweights, dim=-1)
            bweights = self._weights.clone()
            bweights[self._ED_labels.bool()] = cloth_bweights
            return bweights

    @property
    def get_faces(self):
        if self.hair_faces!=None:
            
            return torch.cat([torch.from_numpy(self.body_model.faces).cuda(), self._ED_faces, self.hair_faces], dim=0)
        else:
            return torch.cat([torch.from_numpy(self.body_model.faces).cuda(), self._ED_faces], dim=0)

    @property
    def get_edges(self):
        return torch.cat([self._body_edges,self._ED_edges],dim=0)


    @property
    def get_features(self):
        if self.cfg.Gaussian.color_net:
            return self._features_dc[:,0,:]
        features_dc = self._features_dc
        features_rest = self._features_rest

        return torch.cat((features_dc, features_rest), dim=1)
    
    @property
    def get_opacity(self):
        return self.opacity_activation(self._opacity)
    
    @property
    def get_bary(self):
        return F.normalize(self.bary_coord.clamp(0,1),p=1,dim=-1)
      

    @property
    def get_edlabels(self):
        return self._ED_labels

    @property
    def get_edlabels3d(self):
        return self._ED_labels3D

    @property
    def get_labels(self):
        return self._labels

    @property
    def get_labels3D(self):
        return self._labels3D

    def get_covariance(self, scales, scaling_modifier = 1, transform=None):
        return self.covariance_activation(scales, scaling_modifier, self._rotation,transform)

    def oneupSHdegree(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1


    def sample_pro_from_smplx(self, pts):
        
        K=3
        B, P, _ = pts.shape

        dist_sq, idx, _ = knn_points(pts, self.body_model.ori_v_template.expand(B, -1, -1).cuda(), K=K) # idx: [B,P,K]
        dist = torch.sqrt(dist_sq + 1e-9)
        w_distance = 1.0 / (dist + 1e-9)  # [B,P,K]
        w_distance = w_distance / w_distance.sum(dim=2, keepdim=True) # [B,P,K]
        w_distance = w_distance.unsqueeze(-1) # [B,P,K,1]


        lbs_w_expanded = self.body_model.weights.unsqueeze(0).expand(B, -1, -1) # [B,V,J]
        posedirs_expanded = self.body_model.posedirs.unsqueeze(0).expand(B, -1, -1, -1) # [B,V,3,486]
        if self.cfg.data.Body_model=='SMPL':
            shapedirs_expanded = self.body_model.shapedirs.unsqueeze(0).expand(B, -1, -1, -1) # [B,V,3,100]
        else:
            shapedirs_expanded = torch.cat([self.body_model.shapedirs, self.body_model.expr_dirs], dim=-1).unsqueeze(0).expand(B, -1, -1, -1) # [B,V,3,150]
        
        J = lbs_w_expanded.shape[2]
        posedir_num = posedirs_expanded.shape[-1]
        shapedir_num = shapedirs_expanded.shape[-1]



        PK = P * K
        idx_flat = idx.reshape(B, PK)  # [B,P*K]

 
        idx_flat_weight = idx_flat.unsqueeze(-1).expand(B, PK, J) # [B,P*K,J]
        idx_flat_posedir = idx_flat.unsqueeze(-1).unsqueeze(-1).expand(B, PK, 3, posedir_num) # [B,P*K,3,posedir_num]
        idx_flat_shapedir = idx_flat.unsqueeze(-1).unsqueeze(-1).expand(B, PK, 3, shapedir_num) # [B,P*K,3,shapedir_num]

        w_neighbors = torch.gather(lbs_w_expanded, 1, idx_flat_weight) # [B,P*K,J]
        posedirs_neighbors = torch.gather(posedirs_expanded, 1, idx_flat_posedir) # [B,P*K,3,posedir_num]
        shapedirs_neighbors = torch.gather(shapedirs_expanded, 1, idx_flat_shapedir) # [B,P*K,3,shapedir_num]
  
        w_neighbors = w_neighbors.reshape(B, P, K, J) # [B,P,K,J]
        posedirs_neighbors = posedirs_neighbors.reshape(B, P, K, 3, posedir_num) # [B,P,K,3,posedir_num]
        shapedirs_neighbors = shapedirs_neighbors.reshape(B, P, K, 3, shapedir_num) # [B,P,K,3,shapedir_num]


        # w_distance: [B,P,K,1]
        # w_neighbors: [B,P,K,J]
        w_pts = (w_neighbors * w_distance).sum(dim=2) # [B,P,J]
      
        posedirs_pts = (posedirs_neighbors * w_distance.unsqueeze(-1)).sum(dim=2) # [B,P,3,posedir_num]
       
        shapedirs_pts = (shapedirs_neighbors * w_distance.unsqueeze(-1)).sum(dim=2) # [B,P,3,shapedir_num]
       
        return w_pts[0],posedirs_pts[0],shapedirs_pts[0]


    def create_from_mesh(self,clothes_mesh_path, spatial_lr_scale : float):

        self.spatial_lr_scale = spatial_lr_scale
        

        if self.cfg.data.Body_model =='SMPLX' or self.cfg.data.Body_model =='SMPLX_ex':
            body_shapedirs = torch.cat([self.body_model.shapedirs, self.body_model.expr_dirs], dim=-1)
        else:
            body_shapedirs = self.body_model.shapedirs
        body_posedirs = self.body_model.posedirs
        body_lbs_weights = self.body_model.weights


        fused_point_cloud = self.body_model.v_template.float() # - self.body_model.get_template_normal().float() * 1e-5
        self.body_verts_num = fused_point_cloud.shape[0] 
        self._body_edges = self.body_model.get_edge_list().clone().detach().cuda() #[E,2]
        self._body_faces = torch.from_numpy(self.body_model.faces.copy()).clone().detach().cuda()

        garment_template, garment_faces,_ = pt3dio.load_obj(clothes_mesh_path)

        

        garment_faces = (garment_faces.verts_idx).cuda()
        face_id0_num = garment_faces.shape[0]
        garment_template =garment_template.cuda()
        pos_shift = calc_direction(garment_template.unsqueeze(0), fused_point_cloud.unsqueeze(0),torch.from_numpy(self.body_model.faces).unsqueeze(0).to(fused_point_cloud.device))[0]
        garment_template = garment_template - pos_shift
        self.cloth_verts_num = garment_template.shape[0]

        self.garment_id = torch.zeros(self.cloth_verts_num)

        self.under_EDfaces = None

        if hasattr(self.cfg.data,'under_mesh') and self.cfg.data.under_mesh!='':
            under_template, under_faces,_ = pt3dio.load_obj(self.cfg.data.under_mesh)
            under_faces = (under_faces.verts_idx).cuda()
            under_template =under_template.cuda()
            pos_shift = calc_direction(under_template.unsqueeze(0), fused_point_cloud.unsqueeze(0),torch.from_numpy(self.body_model.faces).unsqueeze(0).to(fused_point_cloud.device))[0]
            under_template = under_template - pos_shift * 0.3
            self.under_EDfaces = under_faces.detach().cuda()
            garment_template = torch.cat([garment_template,under_template],dim=0)
            garment_faces = torch.cat([garment_faces,under_faces+self.cloth_verts_num],dim=0)
            self.cloth_verts_num += under_template.shape[0]
            under_garment_id = torch.ones(under_template.shape[0])
            self.garment_id = torch.cat([self.garment_id,under_garment_id])


        if self.cfg.data.hair_mesh!='':
            hair_template, hair_faces,_ = pt3dio.load_obj(self.cfg.data.hair_mesh)
            hair_faces = (hair_faces.verts_idx).cuda()
            hair_template =hair_template.cuda()
            pos_shift = calc_direction(hair_template.unsqueeze(0), fused_point_cloud.unsqueeze(0),torch.from_numpy(self.body_model.faces).unsqueeze(0).to(fused_point_cloud.device))[0]
            hair_template = hair_template - pos_shift


        garment_lbs_weights, garment_posedirs, garment_shapedirs = self.sample_pro_from_smplx(garment_template.unsqueeze(0))

        if self.cfg.data.hair_mesh!='':
           hair_lbs_weights, hair_posedirs, hair_shapedirs = self.sample_pro_from_smplx(hair_template.unsqueeze(0))

        body_label=torch.zeros(fused_point_cloud.shape[0], device="cuda")
        body_label3D=torch.zeros((fused_point_cloud.shape[0],3), device="cuda")

        ED_edge = get_edge_list(garment_faces).detach().cuda() + fused_point_cloud.shape[0]
        ED_face = garment_faces + fused_point_cloud.shape[0]
        fused_point_cloud_cloth = garment_template 
        
        self._ED_edges = ED_edge.detach().cuda()#[E,2]
        self._ED_faces = ED_face.detach().cuda()#[F,3]
        
        if self.cfg.data.hair_mesh!='':
            self.hair_faces = hair_faces + fused_point_cloud.shape[0] + fused_point_cloud_cloth.shape[0]
        else:
            self.hair_faces = None

        self.cloth_faces = garment_faces.detach().cuda()
        ED_label = torch.ones(fused_point_cloud_cloth.shape[0], device="cuda")

     
        ED_label3D = torch.zeros((fused_point_cloud_cloth.shape[0],3), device="cuda")
        ED_label3D.scatter_(1, self.garment_id.cuda().long().unsqueeze(1), 1)
        


        if self.cfg.data.hair_mesh!='':
            hair_label=torch.zeros(hair_template.shape[0], device="cuda")
            hair_label3D=torch.zeros((hair_template.shape[0],3), device="cuda")
            self._ED_labels = torch.cat([body_label,ED_label,hair_label])
            self._ED_labels3D = torch.cat([body_label3D,ED_label3D,hair_label3D],dim=0)
        else:
            self._ED_labels = torch.cat([body_label,ED_label])
            self._ED_labels3D = torch.cat([body_label3D,ED_label3D],dim=0)
        
   
        self.ed_connected_faces = find_connected_faces(self._ED_faces)

       
       
        if self.cfg.data.hair_mesh!='':
            weights = torch.cat([body_lbs_weights,garment_lbs_weights,hair_lbs_weights],0)
            posedirs = torch.cat([body_posedirs,garment_posedirs,hair_posedirs],0)

            shapedirs = torch.cat([body_shapedirs,garment_shapedirs,hair_shapedirs],0)
        else:
            weights = torch.cat([body_lbs_weights,garment_lbs_weights],0)
            posedirs = torch.cat([body_posedirs,garment_posedirs],0)

            shapedirs = torch.cat([body_shapedirs,garment_shapedirs],0)

        #state
        n_frame = self.cfg.data.n_train

        self.body_pos=torch.zeros(n_frame+2,fused_point_cloud.shape[0],3).cuda()
        self.cloth_pos=torch.zeros(n_frame+2,fused_point_cloud_cloth.shape[0],3).cuda()

        if self.cfg.data.hair_mesh!='':
            fused_point_cloud=torch.cat([fused_point_cloud,fused_point_cloud_cloth,hair_template],dim=0)
        else:
            fused_point_cloud=torch.cat([fused_point_cloud,fused_point_cloud_cloth],dim=0)
        self.init_pos = fused_point_cloud.clone().detach()

 


        bary_samples = torch.tensor([[1./3,1./3,1./3],[2./3,1./6,1./6],[1./6,2./3,1./6],[1./6,1./6,2./3],\
                                     [5./6,1./12,1./12],[1./12,5./6,1./12],[1./12,1./12,5./6],\
                                     [2./5,1./5,2./5],[2./5,2./5,1./5],[1./5,2./5,2./5],\
                                     [1./4,3./8,3./8],[3./8,1./4,3./8],[3./8,3./8,1./4]]).to(self._ED_faces.device)
        # bary_samples = torch.tensor([[1./3,1./3,1./3],[1./9,4./9,4./9],[4./9,1./9,4./9],[4./9,4./9,1./9]]).to(self._ED_faces.device)
        body_bary = bary_samples.unsqueeze(0).repeat(self.body_model.faces.shape[0],1,1)
        clothes_bary = bary_samples.unsqueeze(0).repeat(self._ED_faces.shape[0],1,1) #[F_clothes,N,3]
        if self.cfg.data.hair_mesh!='':
            hair_bary = bary_samples.unsqueeze(0).repeat(self.hair_faces.shape[0],1,1)
            self.bary_coord= nn.Parameter(torch.cat([body_bary,clothes_bary,hair_bary],dim=0).requires_grad_(True))         
        else:
            self.bary_coord= nn.Parameter(torch.cat([body_bary,clothes_bary],dim=0).requires_grad_(True))
        self.normal_deplace = nn.Parameter(torch.zeros(self.bary_coord.shape[0],self.bary_coord.shape[1],1).to(self.bary_coord.device).requires_grad_(True)) #[F,N_b,1]
        face_id = torch.arange(self.get_faces.shape[0]).unsqueeze(-1).repeat(1,self.bary_coord.shape[1]).to(self.bary_coord.device) #[F,N]
        self.verts_closest_face=face_id.reshape(-1)

        body_d_num = body_bary.shape[0] * body_bary.shape[1]
        clothes_d_num = clothes_bary.shape[0] * clothes_bary.shape[1]

        clothes_id0_d_num = face_id0_num * clothes_bary.shape[1] # the number of gaussians for the clothes 0

 
        cloth_labels3D = torch.zeros((clothes_d_num,3)).cuda()
        cloth_labels3D[:clothes_id0_d_num,0]=1
        cloth_labels3D[clothes_id0_d_num:,1]=1

        #upper [1,0,0]
        #lower [0,1,0]
        #body  [0,0,1]
        body_label = torch.tensor([[0,0,1]]).cuda()
        if self.cfg.data.hair_mesh!='':
            hair_d_num = hair_bary.shape[0] * hair_bary.shape[1]
            self._labels = torch.cat([torch.zeros(body_d_num).cuda(),torch.ones(clothes_d_num).cuda(),torch.zeros(hair_d_num).cuda()])
            self._labels3D = torch.cat([body_label.repeat(body_d_num,1),cloth_labels3D,body_label.repeat(hair_d_num,1)])

        else:
            self._labels = torch.cat([torch.zeros(body_d_num).cuda(),torch.ones(clothes_d_num).cuda()])
            self._labels3D = torch.cat([body_label.repeat(body_d_num,1),cloth_labels3D])
        
        
       

        if hasattr(self.cfg.data,'under_mesh') and self.cfg.data.under_mesh!='':
            body_under_area = np.load(self.cfg.data.body_under_area)
            gs_per_face = body_bary.shape[1]
            gs_body_under_area=np.array([range(f*gs_per_face,f*gs_per_face+gs_per_face) for f in body_under_area]).reshape(-1)
            self._labels3D[gs_body_under_area,2] = 0.
            self._labels3D[gs_body_under_area,1] = 1.

        gaussian_pos, _, _, _ = get_xyz_from_bary(fused_point_cloud, self.get_faces, self.get_bary, self.normal_deplace)
      
        scales = torch.ones((gaussian_pos.shape[0], 2)).float().cuda() * 0.3
        
        opacities = inverse_sigmoid(0.99 * torch.ones((body_d_num, 1), dtype=torch.float, device="cuda"))
        opacities_cloth=inverse_sigmoid(0.6 * torch.ones((clothes_d_num, 1), dtype=torch.float, device="cuda"))  
        if self.cfg.data.hair_mesh!='':
            opacities_hair=inverse_sigmoid(0.4 * torch.ones((hair_d_num, 1), dtype=torch.float, device="cuda")) 
            opacities=torch.cat([opacities,opacities_cloth,opacities_hair],dim=0)
        else:
            opacities=torch.cat([opacities,opacities_cloth],dim=0)

        fused_color = RGB2SH(torch.zeros_like(gaussian_pos).float().cuda())
        if self.cfg.Gaussian.color_net:
            features = torch.zeros(fused_color.shape[0], self.cfg.Gaussian.color_feature_size,1).float().cuda()
        else:
            features = torch.zeros((fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2)).float().cuda()
            features[:, :3, 0 ] = fused_color
            features[:, 3:, 1:] = 0.0

   
        print("Number of points at initialisation : ", fused_point_cloud.shape[0])
        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._features_dc = nn.Parameter(features[:,:,0:1].transpose(1, 2).contiguous().requires_grad_(True)) #[N,1,3]
        self._features_rest = nn.Parameter(features[:,:,1:].transpose(1, 2).contiguous().requires_grad_(True)) #[N,(self.max_sh_degree + 1) ^ 2 -1,3]
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        
        self._opacity = nn.Parameter(opacities.requires_grad_(True))

      
        # self._edges=torch.cat([body_edge,clothes_edge],dim=-1).detach()
  


     
   

    
        # self._weights=nn.Parameter(weights.requires_grad_(True))
        # self._posedirs=nn.Parameter(posedirs.requires_grad_(True)) #[N,3,207]
        # self._shapedirs=nn.Parameter(shapedirs.requires_grad_(True))
        self._weights=weights
        self._posedirs= posedirs
        self._shapedirs=shapedirs
    
    
    def output_refine_smpl(self,pose):
        used_pose= pose[3:]
        # breakpoint()
        correct_Rs = self.pose_refiner(used_pose.unsqueeze(0))['Rs'][0]
        Rot_cube = axis_angle_to_matrix(used_pose.view(-1, 3)) #[23,3,3]

        rot_mats_no_root = torch.matmul(Rot_cube, correct_Rs) #[23,3, 3]
        correct_pose = matrix_to_axis_angle(rot_mats_no_root).reshape(-1)
        correct_pose =torch.cat([pose[:3],correct_pose]) #[72]
        return correct_pose
    
   
    def deform_template(self, smplx_param, t_index, global_step=0, use_dfm_net=True, is_train = False):
      
        loss_dict = dict()
        body_pose = smplx_param[t_index].body_pose.cuda()
    
        if global_step > self.cfg.train.pose_kick_in_iter and self.training:     
            used_pose = body_pose[0] #[63]
            correct_Rs = self.pose_refiner(used_pose)['Rs'][0] #[21,3,3]
            Rot_cube = axis_angle_to_matrix(used_pose.view(-1, 3)) #[21,3,3]
            rot_mats_no_root = torch.matmul(Rot_cube, correct_Rs) #[21, 3, 3]
            correct_pose = matrix_to_axis_angle(rot_mats_no_root).reshape(1,-1)
            body_pose = correct_pose
        
        device, dtype = smplx_param[t_index].betas.cuda().device, smplx_param[t_index].betas.dtype

        leye_pose=reye_pose=torch.zeros(1,3)


        if self.cfg.data.Body_model=='SMPLX':
            if self.body_model.use_pca:       
                left_hand_pose = torch.einsum(
                    'bi,ij->bj', [smplx_param[t_index].left_hand_pose.cuda(), self.body_model.left_hand_components.cuda()])
                right_hand_pose = torch.einsum(
                    'bi,ij->bj', [smplx_param[t_index].right_hand_pose.cuda(), self.body_model.right_hand_components.cuda()])
            else:
                left_hand_pose = smplx_param[t_index].left_hand_pose.cuda()
                right_hand_pose = smplx_param[t_index].right_hand_pose.cuda()
            if self.cfg.data.data_type =='zju' or self.cfg.data.data_type =='ash':
                full_pose = torch.cat([torch.zeros_like(smplx_param[t_index].global_orient).cuda().reshape(-1, 1, 3),
                body_pose.reshape(-1, 21, 3),
                smplx_param[t_index].jaw_pose.cuda().reshape(-1, 1, 3),
                leye_pose.cuda().reshape(-1, 1, 3),
                reye_pose.cuda().reshape(-1, 1, 3),
                torch.zeros_like(left_hand_pose.reshape(-1, 15, 3)),
                torch.zeros_like(right_hand_pose.reshape(-1, 15, 3))],
                dim=1).reshape(-1, 165)
            else:
                full_pose = torch.cat([smplx_param[t_index].global_orient.cuda().reshape(-1, 1, 3),
                                body_pose.reshape(-1, 21, 3),
                                torch.zeros_like(smplx_param[t_index].jaw_pose.cuda().reshape(-1, 1, 3)),
                                # smplx_param[t_index].jaw_pose.cuda().reshape(-1, 1, 3),
                                leye_pose.cuda().reshape(-1, 1, 3),
                                reye_pose.cuda().reshape(-1, 1, 3),
                                left_hand_pose.reshape(-1, 15, 3),
                                right_hand_pose.reshape(-1, 15, 3)],
                                dim=1).reshape(-1, 165)
            full_pose += self.body_model.pose_mean
        elif self.cfg.data.Body_model =='SMPLX_ex':
            full_pose = torch.cat([smplx_param[t_index].global_orient.cuda().reshape(-1, 1, 3),
                body_pose.reshape(-1, 21, 3),
                smplx_param[t_index].jaw_pose.cuda().reshape(-1, 1, 3),
            
                smplx_param[t_index].leye_pose.cuda().reshape(-1, 1, 3),
                smplx_param[t_index].reye_pose.cuda().reshape(-1, 1, 3),
                smplx_param[t_index].left_hand_pose.cuda().reshape(-1, 15, 3),
                smplx_param[t_index].right_hand_pose.cuda().reshape(-1, 15, 3)],
                dim=1).reshape(-1, 165)
            full_pose += self.body_model.pose_mean
        else:
            if self.cfg.data.data_type =='zju' or self.cfg.data.data_type =='ash':
                full_pose = torch.cat([torch.zeros_like(smplx_param[t_index].global_orient).cuda().reshape(-1, 1, 3),
                body_pose.reshape(-1, 23, 3)
                ],
                dim=1).reshape(-1, 72)
            else:
                full_pose = torch.cat([smplx_param[t_index].global_orient.cuda().reshape(-1, 1, 3),
                body_pose.reshape(-1, 23, 3)
                ],
                dim=1).reshape(-1, 72)


        if use_dfm_net and self.cfg.dfm_net.use_dfm_net and global_step >= self.cfg.dfm_net.kick_in_iter:
            if self.cfg.dfm_net.time_cond or self.cfg.dfm_net.time_noise:
                v_dfmed_body = self.deformer(self.get_xyz[:self.body_verts_num], self.cond, global_step,batch_inds=[t_index])
                v_dfmed_clothes =  self.cloth_deformer(self.get_xyz[self.body_verts_num:], self.cond, global_step,batch_inds=[t_index])
            else:
                v_dfmed_body = self.deformer(self.get_xyz[:self.body_verts_num], full_pose[:,3:], global_step,batch_inds=[t_index])
                
                v_dfmed_clothes = self.cloth_deformer(self.get_xyz[self.body_verts_num:], full_pose[:,3:], global_step,batch_inds=[t_index])
            v_dfmed =torch.cat([v_dfmed_body,v_dfmed_clothes],0)        
        else:
            v_dfmed= self.get_xyz


        if self.cfg.data.Body_model =='SMPLX' or self.cfg.data.Body_model =='SMPLX_ex':
            shape_components = torch.cat([smplx_param[t_index].betas.cuda(), smplx_param[t_index].expression.cuda()], dim=-1)

        else:
            shape_components = smplx_param[t_index].betas.cuda()
            
        v_shaped= v_dfmed +torch.einsum('bl,mkl->bmk', [shape_components, self._shapedirs])  #[1,20] [N,3,20] --> [1,N,3]
        
        if self.cfg.data.Body_model =='SMPLX_ex':
       
            rots,pose_feature=self.body_model.get_joints_rots(shape_components, full_pose,smplx_param[t_index].joint_offset,smplx_param[t_index].locator_offset)#torch.Size([1, 55, 4, 4]) torch.Size([1, 486])
        else:
            rots,pose_feature=self.body_model.get_joints_rots(shape_components, full_pose)#torch.Size([1, 55, 4, 4]) torch.Size([1, 486])
        

        
        # v_posed = v_shaped+torch.einsum('bl,mkl->bmk', [pose_feature, self._posedirs])     #torch.Size([1, 486]) torch.Size([24553, 3, 486])

        v_posed = v_shaped

        T = torch.matmul(self.get_lbs_weight(iter=global_step).unsqueeze(0), rots.view(1, -1, 16)).view(1, -1, 4, 4)
        homogen_coord = torch.ones([v_posed.shape[0], v_posed.shape[1], 1],
                                dtype=dtype, device=device)
        v_posed_homo = torch.cat([v_posed, homogen_coord], dim=2) # [1,N,4]

        v_homo = torch.matmul(T, torch.unsqueeze(v_posed_homo, dim=-1))
        v = v_homo[:, :, :3, 0]
  
        if self.cfg.data.data_type =='zju' or self.cfg.data.data_type =='ash':
            global_rot = smplx_param[t_index].global_orient.cuda()
            v=torch.matmul(v.float(), batch_rodrigues(global_rot).transpose(1,2))
        v=v.float() + smplx_param[t_index].transl.cuda()
        vertex=v[0]
        
        self.body_pos[t_index+2] = vertex[:self.body_verts_num].clone().detach()
        self.cloth_pos[t_index+2] = vertex[self._ED_labels.bool()].clone().detach()
        if t_index==0:
            self.body_pos[0] = vertex[:self.body_verts_num].clone().detach()
            self.cloth_pos[0] = vertex[self._ED_labels.bool()].clone().detach()
            self.body_pos[1] = vertex[:self.body_verts_num].clone().detach()
            self.cloth_pos[1] = vertex[self._ED_labels.bool()].clone().detach()


        if self.training:
            loss_dict['collision_penalty_loss'] = self.cfg.loss.collision_weight * (self.collision_loss(verts = vertex) + 0.2*self.collision_loss())
            loss_dict['regular_loss'] = self.cfg.loss.reg_weight * (l2_loss(v_dfmed[:self.body_verts_num], self.get_xyz[:self.body_verts_num])\
                 + 0.01 * l2_loss(v_dfmed[self.body_verts_num:], self.get_xyz[self.body_verts_num:]))
            if self.cfg.data.hair_mesh!='':
                loss_dict['regular_loss']+=  l2_loss(v_dfmed[self.body_verts_num+self.cloth_verts_num:], self.get_xyz[self.body_verts_num+self.cloth_verts_num:])
            if self.cfg.data.hair_mesh!='':
                loss_dict['dis_loss'] = self.cfg.loss.dis_weight * self.distance_loss(hair=True)
            else:
                loss_dict['dis_loss'] = self.cfg.loss.dis_weight * self.distance_loss()
            
            loss_dict['lap_loss'] = self.cfg.loss.mesh_laplacian_weight * (4 * (4*self.body_laplacian_loss(verts = v_dfmed)+ 4*self.ed_laplacian_loss(verts=vertex)) + self.laplacian_loss(body = True))
            loss_dict['norm_loss'] = self.cfg.loss.mesh_normal_weight * (4 * (4*self.body_normal_loss(verts=v_dfmed) + 4 * self.ed_normal_loss(verts=vertex)) + self.normal_loss(body=True))

        return vertex, loss_dict
    

    def batch_lbs(self, smplx_param_path=None):
       
 
        
        if smplx_param_path==None:
            smplx_param_path=os.path.join(self.cfg.workspace,'pose_sequence.pkl')
            
            with open(smplx_param_path, 'rb') as f:
                smpl_dict = pickle.load(f)
            body_pose = smpl_dict['body_pose'].cuda()
        
            N_frame = body_pose.shape[0]
            full_pose_feature = None
        else:
         
            beta_path=os.path.join(self.cfg.workspace,'pose_sequence.pkl')

            with open(smplx_param_path, 'rb') as f:
                smpl_dict = pickle.load(f)
            
            with open(beta_path, 'rb') as f:
                beta_dict = pickle.load(f)
            body_pose = smpl_dict['body_pose'].cuda()
            
            N_frame = body_pose.shape[0]
            smpl_dict['betas'] = (beta_dict['betas'][0:1]).expand(N_frame,10)
            if self.cfg.data.Body_model =='SMPLX':
                smpl_dict['expressions'] = (beta_dict['expressions'][2:3]).expand(N_frame,10)
            # smpl_dict['global_orient'] = (beta_dict['global_orient'][2:3]).expand(N_frame,3)
            # smpl_dict['transl'] = (beta_dict['transl'][2:3]).expand(N_frame,3)

            #tranform to ours system
            ori_R, ori_T = beta_dict['global_orient'][2:3],beta_dict['transl'][2:3] #[1,3] [1,3]
            ori_Rot = axis_angle_to_matrix(ori_R)
            smplR, smplT = smpl_dict['global_orient'],smpl_dict['transl'] #[N,3] [N,3]
            smplRot = axis_angle_to_matrix(smplR)
            Rot0 , T0 =smplRot[0:1], smplT[0:1]#[1,3,3] [1,3]
            new_T= torch.bmm(ori_Rot.expand(N_frame,3,3),torch.bmm(Rot0.transpose(2,1).expand(N_frame,3,3),(smplT - T0).unsqueeze(-1))).squeeze(-1) * 0.2 + ori_T
            new_Rot = torch.bmm(ori_Rot.expand(N_frame,3,3),torch.bmm(Rot0.transpose(2,1).expand(N_frame,3,3),smplRot))
            smpl_dict['global_orient'] = matrix_to_axis_angle(new_Rot)
            smpl_dict['transl'] = new_T
           

            N_frame_beta = beta_dict['body_pose'].cuda().shape[0]
            leye_pose = reye_pose=torch.zeros(N_frame_beta,3)
            if self.cfg.data.Body_model =='SMPLX':
                if self.cfg.data.data_type =='zju' or self.cfg.data.data_type =='ash':
                    left_hand_pose = torch.einsum('bi,ij->bj', [smplx_param[t_index].left_hand_pose.cuda(), self.body_model.left_hand_components.cuda()])
                    right_hand_pose = torch.einsum('bi,ij->bj', [smplx_param[t_index].right_hand_pose.cuda(), self.body_model.right_hand_components.cuda()])
                else:
                    
                    full_pose_beta = torch.cat([beta_dict['global_orient'].cuda().reshape(N_frame_beta, 1, 3),
                                beta_dict['body_pose'].cuda().reshape(N_frame_beta, 21, 3),
                                beta_dict['jaw_pose'].cuda().reshape(N_frame_beta, 1, 3),
                                # smpl_dict['jaw_pose'].cuda().reshape(N_frame_beta, 1, 3),
                                leye_pose.cuda().reshape(N_frame_beta, 1, 3),
                                reye_pose.cuda().reshape(N_frame_beta, 1, 3),
                                torch.zeros_like(beta_dict['left_hand_pose'].cuda().reshape(N_frame_beta, 15, 3)),
                                torch.zeros_like(beta_dict['right_hand_pose'].cuda().reshape(N_frame_beta, 15, 3))],
                                dim=1).reshape(N_frame_beta, 165)
                full_pose_beta += self.body_model.pose_mean
            else:
                full_pose_beta = torch.cat([beta_dict['global_orient'].cuda().reshape(N_frame_beta, 1, 3),
                                       beta_dict['body_pose'].cuda().reshape(N_frame_beta, 23, 3)],dim=1).reshape(N_frame_beta, 72)
            full_pose_feature = (full_pose_beta[2:3]).clone().detach().repeat(N_frame,1)
        

        if self.cfg.data.Body_model =='SMPLX':
            smpl_dict['expressions'] = (smpl_dict['expressions'][2:3]).expand(N_frame,10)
        device, dtype = smpl_dict['betas'].cuda().device, smpl_dict['betas'].dtype
        # left_hand_pose = torch.einsum(
        #     'bi,ij->bj', [smpl_dict.left_hand_pose, self.body_model.left_hand_components])
        # right_hand_pose = torch.einsum(
        #     'bi,ij->bj', [smpl_dict.right_hand_pose, self.body_model.right_hand_components])
        leye_pose = reye_pose=torch.zeros(N_frame,3)
        if self.cfg.data.Body_model =='SMPLX':
            if self.cfg.data.data_type =='zju' or self.cfg.data.data_type =='ash':
                left_hand_pose = torch.einsum('bi,ij->bj', [smpl_dict['left_hand_pose'].cuda(), self.body_model.left_hand_components.cuda()])
                right_hand_pose = torch.einsum('bi,ij->bj', [smpl_dict['right_hand_pose'].cuda(), self.body_model.right_hand_components.cuda()])
                full_pose = torch.cat([torch.zeros_like(smpl_dict['global_orient'].cuda().reshape(N_frame, 1, 3)).reshape(N_frame, 1, 3),
                                body_pose.reshape(N_frame, 21, 3),
                                smpl_dict['jaw_pose'].cuda().reshape(N_frame, 1, 3),
                                # smpl_dict['jaw_pose'].cuda().reshape(N_frame, 1, 3),
                                leye_pose.cuda().reshape(N_frame, 1, 3),
                                reye_pose.cuda().reshape(N_frame, 1, 3),
                                torch.zeros_like(left_hand_pose.cuda().reshape(N_frame, 15, 3)),
                                torch.zeros_like(right_hand_pose.cuda().reshape(N_frame, 15, 3))],
                                dim=1).reshape(N_frame, 165)
            else:
                full_pose = torch.cat([smpl_dict['global_orient'].cuda().reshape(N_frame, 1, 3),
                                body_pose.reshape(N_frame, 21, 3),
                                torch.zeros_like(smpl_dict['jaw_pose'].cuda().reshape(N_frame, 1, 3)),
                                # smpl_dict['jaw_pose'].cuda().reshape(N_frame, 1, 3),
                                leye_pose.cuda().reshape(N_frame, 1, 3),
                                reye_pose.cuda().reshape(N_frame, 1, 3),
                                smpl_dict['left_hand_pose'].cuda().reshape(N_frame, 15, 3),
                                smpl_dict['right_hand_pose'].cuda().reshape(N_frame, 15, 3)],
                                dim=1).reshape(N_frame, 165)
            full_pose += self.body_model.pose_mean
        else:
            full_pose = torch.cat([smpl_dict['global_orient'].cuda().reshape(N_frame, 1, 3),
                body_pose.reshape(N_frame, 23, 3)
                ],
                dim=1).reshape(N_frame, 72)
        if  full_pose_feature == None:
            full_pose_feature = (full_pose[2:3]).clone().detach().repeat(N_frame,1)

        

     

        if self.cfg.dfm_net.time_cond or self.cfg.dfm_net.time_noise:
            v_dfmed_body = self.deformer(self.get_xyz[:self.body_verts_num], self.cond, 30000000, batch_inds=[0])
            if self.hair_faces!=None:
                if not self.cfg.tryon_mode:
                    v_dfmed_hair = self.cloth_deformer(self.get_xyz[self.body_verts_num+self.cloth_verts_num:], self.cond, 30000000, batch_inds=[0])
                else:
                    v_dfmed_hair = self.hair_deformer(self.get_xyz[self.body_verts_num+self.cloth_verts_num:], self.cond, 30000000, batch_inds=[0]) #try on

            if self.cloth_cond !=None:
                v_dfmed_clothes =  self.cloth_deformer(self.get_xyz[self.body_verts_num:self.body_verts_num+self.cloth_verts_num], self.cloth_cond, 30000000, batch_inds=[0])
            else:
                v_dfmed_clothes =  self.cloth_deformer(self.get_xyz[self.body_verts_num:self.body_verts_num+self.cloth_verts_num], self.cond, 30000000, batch_inds=[0])
        else: 
            v_dfmed_body = self.deformer(self.get_xyz[:self.body_verts_num], full_pose[0:1,3:], 30000000,batch_inds=[0])
            v_dfmed_clothes = self.cloth_deformer(self.get_xyz[self.body_verts_num:], full_pose[0:1,3:], 30000000,batch_inds=[0])
        # if self.cfg.tryon_mode:
        #     pos_shift = calc_direction(v_dfmed_clothes.unsqueeze(0), v_dfmed_body.unsqueeze(0),torch.from_numpy(self.body_model.faces).unsqueeze(0).to(v_dfmed_body.device))[0]
        #     v_dfmed_clothes = v_dfmed_clothes - pos_shift

        if self.hair_faces!=None:
            v_dfmed =torch.cat([v_dfmed_body,v_dfmed_clothes,v_dfmed_hair],0)
        else:
            v_dfmed =torch.cat([v_dfmed_body,v_dfmed_clothes],0)

        if self.cfg.hood.drive_by_smplx:
            obstacle_verts = self.body_model.v_template.clone().to(self.get_xyz.device)
        else:
            obstacle_verts = v_dfmed_body
            smplx_verts=self.body_model.v_template.clone().to(self.get_xyz.device)
            if self.cfg.hood.replace_arm:
                area= np.load('assets/replaced_arm.npy')
                obstacle_verts[area]=smplx_verts[area]
            if self.cfg.hood.replace_leg:
                area= np.load('assets/replaced_leg.npy')
                obstacle_verts[area]=smplx_verts[area]


        if self.cfg.hood.obstacle_deplace!=0:
            area= np.load('assets/lower_area.npy')

            obstacle_verts[area] += self.body_model.get_vertex_normal(obstacle_verts)[area] * self.cfg.hood.obstacle_deplace
        if self.cfg.hood.drop_hand:
            # valid_index = np.load('assets/obstacle_body.npy')
            valid_index = np.load('assets/valid_index.npy')
            # valid_index = np.load('assets/valid_idx_under.npy')
            valid_mask=torch.zeros(obstacle_verts.shape[0])
            valid_mask[valid_index]=1
            valid_mask=valid_mask.bool()
            index_map = torch.full((len(valid_mask),), -1, dtype=torch.long)
            index_map[valid_mask] = torch.arange(valid_mask.sum().item())
            index_map=index_map#.to(face.device)
            faces = index_map[self.body_model.faces.copy()]
            self.obstacle_faces = faces[(faces >= 0).all(dim=-1),:]
        else:
            self.obstacle_faces = self.body_model.faces.copy()
        
         
        if self.cfg.data.Body_model =='SMPLX':
            shape_components = torch.cat([smpl_dict['betas'].cuda(), smpl_dict['expressions'].cuda()], dim=-1) #[B,20]
        else:
            shape_components = smpl_dict['betas'].cuda()
            if shape_components.shape[0] == 1:
                shape_components = shape_components.repeat(N_frame,1)
        v_shaped= v_dfmed +torch.einsum('bl,mkl->bmk', [shape_components, self._shapedirs])  #[B,20] [N,3,20] --> [B,N,3]
        obstacle_verts = obstacle_verts + torch.einsum('bl,mkl->bmk', [shape_components, self._shapedirs])[:,:self.body_verts_num,:]

        
      
   
        _,pose_feature=self.body_model.get_joints_rots(shape_components, full_pose_feature)
        rots,_=self.body_model.get_joints_rots(shape_components, full_pose)

            

        # v_posed = v_shaped+torch.einsum('bl,mkl->bmk', [pose_feature, self._posedirs])   
        # obstacle_verts = obstacle_verts+torch.einsum('bl,mkl->bmk', [pose_feature, self._posedirs])[:,:self.body_verts_num,:] 
        v_posed = v_shaped

        
        T = torch.matmul(self.get_lbs_weight(iter=150000).unsqueeze(0), rots.view(N_frame, -1, 16)).view(N_frame, -1, 4, 4)
        homogen_coord = torch.ones([v_posed.shape[0], v_posed.shape[1], 1],
                                dtype=dtype, device=device)
        v_posed_homo = torch.cat([v_posed, homogen_coord], dim=2) # [B,N,4]
        v_homo = torch.matmul(T, torch.unsqueeze(v_posed_homo, dim=-1))
        v = v_homo[:, :, :3, 0]
        if self.cfg.data.data_type =='zju' or self.cfg.data.data_type =='ash':
            global_rot = smpl_dict['global_orient'].cuda()
            v=torch.matmul(v.float(), batch_rodrigues(global_rot).transpose(1,2))
        v=v.float() + smpl_dict['transl'].unsqueeze(1).cuda()
        vertex=v

        homogen_coord_obstacle = torch.ones([obstacle_verts.shape[0], obstacle_verts.shape[1], 1],
                        dtype=dtype, device=device)
        obstacle_verts_homo = torch.cat([obstacle_verts, homogen_coord_obstacle], dim=2) # [B,N,4]
        v_obstacle = torch.matmul(T[:,:self.body_verts_num,:,:], torch.unsqueeze(obstacle_verts_homo, dim=-1))
        v_obstacle = v_obstacle[:, :, :3, 0]
        if self.cfg.data.data_type =='zju' or self.cfg.data.data_type =='ash':
            global_rot = smpl_dict['global_orient'].cuda()
            v_obstacle=torch.matmul(v_obstacle.float(), batch_rodrigues(global_rot).transpose(1,2))
        v_obstacle=v_obstacle.float() + smpl_dict['transl'].unsqueeze(1).cuda()
        if self.cfg.hood.drop_hand:
            v_obstacle= v_obstacle[:,valid_index]
        

        return vertex, v_obstacle

    def lbs_smplx(self, smplx_param, t_index, global_step, use_dfm_net=True): 
        vertex, loss_dict=self.deform_template(smplx_param, t_index, global_step, use_dfm_net, is_train = True)
        gaussian_pos, gaussian_rot, rot_matrix, gaussian_scale = get_xyz_from_bary(vertex, self.get_faces, self.get_bary, self.normal_deplace)

        gaussian_scale= torch.nn.functional.relu(self._scaling.clamp(0.2,3) * gaussian_scale) + 1e-8
        if self.cfg.loss.scaling_weight > 0:    
           loss_dict['scaling_loss'] = self.cfg.loss.scaling_weight*self.scaling_loss(gaussian_scale)
           
        
        return vertex.unsqueeze(0), gaussian_pos.unsqueeze(0), gaussian_rot.unsqueeze(0), rot_matrix.unsqueeze(0), gaussian_scale.unsqueeze(0), loss_dict

    

    #Loss term function 
    def distance_loss(self, only_body=True,hair = False):
        def exp_loss(pred,gt,beta=20):
            from math import e
            dist=torch.norm(pred-gt,dim=-1)
            return torch.mean(pow(e, beta*dist-1)) 
        loss_func = l2_loss
        if only_body:
            dis_loss= loss_func(self.get_xyz[:self.body_verts_num], self.init_pos[:self.body_verts_num])
        else:
            dis_loss= 0.1*loss_func(self.get_xyz[self._ED_labels.bool()], self.init_pos[self._ED_labels.bool()]) + loss_func(self.get_xyz[:self.body_verts_num], self.init_pos[:self.body_verts_num])
        if hair:
            dis_loss += 2*loss_func(self.get_xyz[self.body_verts_num+self.cloth_verts_num:], self.init_pos[self.body_verts_num+self.cloth_verts_num:])
        return dis_loss

    def body_laplacian_loss(self, verts=None):
        if self.body_laplacian==None:
            self.compute_body_laplacian()
        if verts==None:
            verts = self.get_xyz[:self.body_verts_num]
        else:
            verts = verts[:self.body_verts_num]
        loss = self.body_laplacian.mm(verts)
        loss = loss.norm(dim=1)**2
        return loss.mean()

    def ed_laplacian_loss(self, verts=None):
        if self.ed_laplacian==None:
            self.compute_ed_laplacian()
        if verts==None:
            verts = self.get_xyz[self._ED_labels.bool()]
        else:
            verts = verts[self._ED_labels.bool()]
        loss=self.ed_laplacian.mm(verts)
        loss = loss.norm(dim=1)**2
        return loss.mean()

    def laplacian_loss(self, verts=None,body=True):
        if body:
            return  self.body_laplacian_loss(verts=verts) +  self.ed_laplacian_loss(verts=verts)
        else:
            return self.ed_laplacian_loss(verts=verts)
    
    def body_normal_loss(self, verts=None):
        if verts ==None:
            body_verts=self.get_xyz[:self.body_verts_num]
        else:
            body_verts=verts[:self.body_verts_num]

        body_face_normal = self.face_normaler(body_verts.unsqueeze(0),torch.from_numpy(self.body_model.faces).cuda().unsqueeze(0)).squeeze(0) 
        loss = 1 - torch.cosine_similarity(body_face_normal[self.body_model.connected_faces[:, 0]], body_face_normal[self.body_model.connected_faces[:, 1]], dim=1)
        return (loss**2).mean()
    
    def ed_normal_loss(self, verts=None):
        if verts ==None:
            ED_verts = self.get_xyz[self._ED_labels.bool()]
        else:
            ED_verts = verts[self._ED_labels.bool()]

        ED_faces= self._ED_faces - self.body_verts_num
        # a = ED_verts[ED_faces][:, 0, :]
        # b = ED_verts[ED_faces][:, 1, :]
        # c = ED_verts[ED_faces][:, 2, :]
        # ED_face_normal = torch.nn.functional.normalize(torch.cross(b - a, c - a), p=2, dim=-1) 
        ED_face_normal=self.face_normaler(ED_verts.unsqueeze(0),ED_faces.unsqueeze(0)).squeeze(0)
        loss = 1 - torch.cosine_similarity(ED_face_normal[self.ed_connected_faces[:, 0]], ED_face_normal[self.ed_connected_faces[:, 1]], dim=1)
        return (loss**2).mean()

    def normal_loss(self, verts=None,body=True):
        if body:
            return  self.body_normal_loss(verts=verts) + self.ed_normal_loss(verts=verts) 
        else:
            return self.ed_normal_loss(verts=verts) 

    def compute_closest_body_index(self, body_verts, clothes_verts):
    
        body_points=body_verts.clone().detach().cpu().numpy()
        clothes_points=clothes_verts.clone().detach().cpu().numpy()
        kdtree = cKDTree(body_points)
        k = 1
        _, indices = kdtree.query(clothes_points, k=k)
        indices=torch.from_numpy(indices).cuda()
     
        self.closest_body_index=indices


    def compute_closest_under_index(self, under_verts, clothes_verts):
    
        under_points=under_verts.clone().detach().cpu().numpy()
        clothes_points=clothes_verts.clone().detach().cpu().numpy()
        kdtree = cKDTree(under_points)
        k = 1
        dist, indices = kdtree.query(clothes_points, k=k)
        mask = dist < 0.02
        indices = indices[mask]
        indices=torch.from_numpy(indices).cuda()

        self.closest_under_mask=mask
        self.closest_under_index=indices


    def collision_loss(self, eps = 1e-3 ,verts=None):
        
        if verts ==None:
            va =self.get_xyz[self._ED_labels.bool()][~self.garment_id.bool()] #only upper mesh
            body_verts = self.get_xyz[:self.body_verts_num]
        else:
            va =verts[self._ED_labels.bool()][~self.garment_id.bool()]
            body_verts =verts[:self.body_verts_num]
        #TODO: closest_body_index debug
        
        if self.closest_body_index == None or self.re_compute_flag % 100 == 0:
            self.compute_closest_body_index(self.get_xyz[:self.body_verts_num], self.get_xyz[self._ED_labels.bool()])
        self.re_compute_flag +=1
        # self.compute_closest_body_index(body_verts,va)

        vb = body_verts[self.closest_body_index[~self.garment_id.bool()]]
        
        body_normal = self.Normaler(body_verts.unsqueeze(0),self._body_faces.cuda().unsqueeze(0))[0]
        nb = body_normal[self.closest_body_index[~self.garment_id.bool()]]
        distance = torch.sum(nb*(va - vb), dim=-1) 
        interpenetration = torch.maximum(eps - distance, torch.FloatTensor([0]).to(distance.device))
        
        interpenetration = interpenetration.pow(2)
        loss = interpenetration.mean()

        #avoid too large distance between cloth and body: 0605
        mask = (distance < 50 * eps)
        dis_loss = torch.maximum(distance[mask] - eps, torch.FloatTensor([0]).to(distance.device))
        dis_loss = dis_loss.pow(2)
        loss += 0.2 * dis_loss.mean()

        if hasattr(self.cfg.data, 'under_mesh') and self.cfg.data.under_mesh!= '':  #uper mesh and under mesh
            if self.closest_under_index == None or (self.re_compute_flag-1) % 100 == 0:
                self.compute_closest_under_index(self.get_xyz[self._ED_labels.bool()][self.garment_id.bool()], self.get_xyz[self._ED_labels.bool()][~self.garment_id.bool()])
            if self.closest_under_mask.sum()>0:
                if verts ==None:
                    under_mesh_verts = self.get_xyz[self._ED_labels.bool()][self.garment_id.bool()]
                    up_garment_verts = self.get_xyz[self._ED_labels.bool()][~self.garment_id.bool()]
                else:
                    under_mesh_verts = verts[self._ED_labels.bool()][self.garment_id.bool()]
                    up_garment_verts = verts[self._ED_labels.bool()][~self.garment_id.bool()]
                
                under_normal= self.Normaler(under_mesh_verts.unsqueeze(0),self.under_EDfaces.unsqueeze(0))[0]
                under_va = up_garment_verts[self.closest_under_mask]
                # pt3dio.save_ply('./up_garment_verts.ply',up_garment_verts)
                # pt3dio.save_ply('./va.ply',va)

                under_vb = under_mesh_verts[self.closest_under_index]
                # pt3dio.save_ply('./vb.ply',vb)
                under_nb = under_normal[self.closest_under_index]

                under_distance = torch.sum(under_nb*(under_va - under_vb), dim=-1) 
                under_interpenetration = torch.maximum(eps - under_distance, torch.FloatTensor([0]).to(under_distance.device))

                under_interpenetration = under_interpenetration.pow(2)
                under_loss = under_interpenetration.sum(-1)
                
                loss += under_loss

               
                under_dis_loss = torch.maximum(under_distance - eps, torch.FloatTensor([0]).to(under_distance.device))
                under_dis_loss = under_dis_loss.pow(2)
                loss += 0.2 * under_dis_loss.mean()

            #betweeen under and body
            if verts ==None: 
                under_body_va =self.get_xyz[self._ED_labels.bool()][self.garment_id.bool()] #only upper mesh
            else:
                under_body_va =verts[self._ED_labels.bool()][self.garment_id.bool()]
        
            
            under_body_vb = body_verts[self.closest_body_index[self.garment_id.bool()]]
            
        
            under_body_nb = body_normal[self.closest_body_index[self.garment_id.bool()]]
            under_body_distance = torch.sum(under_body_nb*(under_body_va - under_body_vb), dim=-1) 
            under_body_interpenetration = torch.maximum(0.3*eps - under_body_distance, torch.FloatTensor([0]).to(under_body_distance.device))

            under_body_interpenetration = under_body_interpenetration.pow(2)
            under_body_loss = under_body_interpenetration.sum(-1)
            loss += under_body_loss

            under_body_mask = (under_body_distance < 50 * eps)
            under_body_dis_loss = torch.maximum(under_body_distance[under_body_mask] - eps, torch.FloatTensor([0]).to(under_body_distance.device))
            under_body_dis_loss = under_body_dis_loss.pow(2)
            loss += 0.2 * under_body_dis_loss.mean()

        return loss
            
    
    def compute_body_laplacian(self):
        edges_packed = self._body_edges.clone().detach()      
        body_verts = self.get_xyz[:self.body_verts_num]
        V = body_verts.shape[0]

        e0, e1 = edges_packed.unbind(1)

        idx01 = torch.stack([e0, e1], dim=1)  # (sum(E_n), 2)
        idx10 = torch.stack([e1, e0], dim=1)  # (sum(E_n), 2)
        idx = torch.cat([idx01, idx10], dim=0).t()  # (2, 2*sum(E_n))
       
        # First, we construct the adjacency matrix,
        # i.e. A[i, j] = 1 if (i,j) is an edge, or
        # A[e0, e1] = 1 &  A[e1, e0] = 1
        ones = torch.ones(idx.shape[1], dtype=torch.float32, device=self._xyz.device)
        A = torch.sparse.FloatTensor(idx, ones, (V, V))
        
        # the sum of i-th row of A gives the degree of the i-th vertex
        deg = torch.sparse.sum(A, dim=1).to_dense()

        # We construct the Laplacian matrix by adding the non diagonal values
        # i.e. L[i, j] = 1 ./ deg(i) if (i, j) is an edge
        deg0 = deg[e0]
        deg0 = torch.where(deg0 > 0.0, 1.0 / deg0, deg0)
        deg1 = deg[e1]
        deg1 = torch.where(deg1 > 0.0, 1.0 / deg1, deg1)
        val = torch.cat([deg0, deg1])
        L = torch.sparse.FloatTensor(idx, val, (V, V))

        # Then we add the diagonal values L[i, i] = -1.
        idx = torch.arange(V, device=self._xyz.device)
        idx = torch.stack([idx, idx], dim=0)
        ones = torch.ones(idx.shape[1], dtype=torch.float32, device=self._xyz.device)
        L -= torch.sparse.FloatTensor(idx, ones, (V, V))
        self.body_laplacian = L

    def compute_ed_laplacian(self):

        edges_packed = self._ED_edges.clone().detach() - self.body_verts_num     
       
        ed_verts = self.get_xyz[self._ED_labels.bool()]
        V = ed_verts.shape[0]

        e0, e1 = edges_packed.unbind(1)

        idx01 = torch.stack([e0, e1], dim=1)  # (sum(E_n), 2)
        idx10 = torch.stack([e1, e0], dim=1)  # (sum(E_n), 2)
        idx = torch.cat([idx01, idx10], dim=0).t()  # (2, 2*sum(E_n))
       
        # First, we construct the adjacency matrix,
        # i.e. A[i, j] = 1 if (i,j) is an edge, or
        # A[e0, e1] = 1 &  A[e1, e0] = 1
        ones = torch.ones(idx.shape[1], dtype=torch.float32, device=self._xyz.device)

        A = torch.sparse.FloatTensor(idx, ones, (V, V))
        
        # the sum of i-th row of A gives the degree of the i-th vertex
        deg = torch.sparse.sum(A, dim=1).to_dense()

        # We construct the Laplacian matrix by adding the non diagonal values
        # i.e. L[i, j] = 1 ./ deg(i) if (i, j) is an edge
        deg0 = deg[e0]
        deg0 = torch.where(deg0 > 0.0, 1.0 / deg0, deg0)
        deg1 = deg[e1]
        deg1 = torch.where(deg1 > 0.0, 1.0 / deg1, deg1)
        val = torch.cat([deg0, deg1])
        L = torch.sparse.FloatTensor(idx, val, (V, V))

        # Then we add the diagonal values L[i, i] = -1.
        idx = torch.arange(V, device=self._xyz.device)
        idx = torch.stack([idx, idx], dim=0)
        ones = torch.ones(idx.shape[1], dtype=torch.float32, device=self._xyz.device)
        L -= torch.sparse.FloatTensor(idx, ones, (V, V))
        self.ed_laplacian = L

   
    def scaling_loss(self,gs_scale,const_ratio=3.0):
        # scaling=self.get_scaling

        # scaling=self._scaling #[N,3]
        # return torch.mean(torch.relu(scaling))
        max_scale,_=torch.max(gs_scale,dim=-1,keepdim=True)
        min_scale,_=torch.min(gs_scale,dim=-1,keepdim=True)
        min_scale_detach = (min_scale + 1e-6).clone().detach()
        ratio = max_scale/min_scale_detach
        const = torch.ones_like(ratio) * const_ratio
  
        return torch.mean(torch.max(ratio-const,torch.zeros_like(ratio))[0])

    def opac_sparse_loss(self,sigma = 1e-8):
     
        opacity = self.get_opacity
        # breakpoint()
        loss = (torch.log(opacity+sigma) + torch.log(1-opacity+sigma)).mean()
        return loss

    #training and optimizer setup
    def training_setup(self, training_args, iter = 0):

        l = [
            {'params': [self._xyz], 'lr': training_args.position_lr_init * self.cfg.cam_ratio, "name": "xyz"},
            {'params': [self._features_dc], 'lr': training_args.feature_lr, "name": "f_dc"},
            {'params': [self._features_rest], 'lr': training_args.feature_lr / 20.0, "name": "f_rest"},
            {'params': [self._opacity], 'lr': training_args.opacity_lr, "name": "opacity"},
            {'params': [self._scaling], 'lr': training_args.scaling_lr, "name": "scaling"},
            {'params':[self.bary_coord], 'lr': training_args.bary_coord_lr, "name": "bary_coord"},
            {'params':[self.normal_deplace], 'lr': training_args.normal_deplace_lr, "name": "normal_deplace"},     
            {'params': self.lweight_offset_decoder.parameters(), 'lr': training_args.lbs_offset_lr, "name": "lweight_offset_decoder"},
            {'params': self.deformer.parameters(), 'lr': training_args.dfm_net_lr, "name": "dfm_net"},
            {'params': self.cond, 'lr': training_args.cond_lr, "name": "dfm_net_cond"},
            {'params': self.cloth_deformer.parameters(), 'lr': training_args.dfm_net_lr, "name": "cloth_dfm_net"},
            {'params': self.pose_refiner.parameters(), 'lr': training_args.pose_refine_lr, "name": "pose_refiner"},
            {'params': self.color_net.parameters(), 'lr': training_args.color_net_lr, "name": "color_net"},
            {'params': self.shadow_module.parameters(), 'lr': training_args.shadow_lr,'name': 'shadow'},
     


        ]
  
        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
        self.xyz_scheduler_args = get_expon_lr_func(lr_init=training_args.position_lr_init*self.cfg.cam_ratio,
                                                    lr_final=training_args.position_lr_final*self.cfg.cam_ratio,
                                                    lr_delay_mult=training_args.position_lr_delay_mult,
                                                    max_steps=int(self.cfg.max_iters))

        # self.fdc_scheduler_args = get_expon_lr_func(lr_init=training_args.feature_lr,
        #                                     lr_final=training_args.feature_lr*0.1,
        #                                     lr_delay_mult=training_args.position_lr_delay_mult,
        #                                     max_steps=self.cfg.max_iters)
                                            
        # self.opac_scheduler_args = get_expon_lr_func(lr_init=training_args.opacity_lr,
        #                                     lr_final=training_args.opacity_lr*0.1,
        #                                     lr_delay_mult=training_args.position_lr_delay_mult,
        #                                     max_steps=self.cfg.max_iters)
                                            
        # self.scale_scheduler_args = get_expon_lr_func(lr_init=training_args.scaling_lr,
        #                                     lr_final=training_args.scaling_lr*0.1,
        #                                     lr_delay_mult=training_args.position_lr_delay_mult,
        #                                     max_steps=self.cfg.max_iters)
                                            
        # self.rot_scheduler_args = get_expon_lr_func(lr_init=training_args.rotation_lr,
        #                                     lr_final=training_args.rotation_lr*0.1,
        #                                     lr_delay_mult=training_args.position_lr_delay_mult,
        #                                     max_steps=self.cfg.max_iters)
                                            
        # self.weight_scheduler_args = get_expon_lr_func(lr_init=training_args.weights_lr,
        #                     lr_final=training_args.pose_lr*0.1,
        #                     lr_delay_mult=training_args.position_lr_delay_mult,
        #                     max_steps=self.cfg.max_iters)

        self.dfmnet_scheduler_args = get_expon_lr_func(lr_init=training_args.dfm_net_lr,
                                    lr_final=training_args.dfm_net_lr*0.1,
                                    lr_delay_mult=training_args.position_lr_delay_mult,
                                    max_steps=int(self.cfg.max_iters))

        # self.rotnet_scheduler_args = get_expon_lr_func(lr_init=training_args.rot_net_lr,
        #                     lr_final=training_args.rot_net_lr*0.01,
        #                     lr_delay_mult=training_args.position_lr_delay_mult,
        #                     max_steps=self.cfg.max_iters)

        self.colornet_scheduler_args = get_expon_lr_func(lr_init=training_args.color_net_lr,
                            lr_final=training_args.color_net_lr*0.1,
                            lr_delay_mult=training_args.position_lr_delay_mult,
                            max_steps=int(self.cfg.max_iters))
        self.shadow_scheduler_args = get_expon_lr_func(lr_init=training_args.shadow_lr,
                    lr_final=training_args.shadow_lr*0.1,
                    lr_delay_mult=training_args.position_lr_delay_mult,
                    max_steps=int(self.cfg.max_iters))

    def update_learning_rate(self, iteration):
        ''' Learning rate scheduling per step '''
        for param_group in self.optimizer.param_groups:
            if param_group["name"] in ["xyz"]:
               
                lr = self.xyz_scheduler_args(iteration)
                param_group['lr'] = lr
            
            if param_group["name"] in ["f_dc"]:
                param_group['lr'] = self.cfg.feature_lr

            if param_group["name"] in ["f_rest"]:
            
                param_group['lr'] = self.cfg.feature_lr /20.0

            if param_group["name"] in ["opacity"]:
           
                param_group['lr'] = self.cfg.opacity_lr

            if param_group["name"] in ["scaling"]:
        
                param_group['lr'] = self.cfg.scaling_lr
            # if param_group["name"] in ["rotation"]:
            #     lr = self.rot_scheduler_args(iteration)
                # param_group['lr'] = lr          

            if param_group["name"] in ["dfm_net"]:
          
                lr = self.dfmnet_scheduler_args(iteration - self.cfg.dfm_net.kick_in_iter)
                param_group['lr'] = lr 
            if param_group["name"] in ["cloth_dfm_net"]:
            
                lr = self.dfmnet_scheduler_args(iteration - self.cfg.dfm_net.kick_in_iter)
            
                param_group['lr'] = lr 

            if param_group["name"] in ["color_net"]:
                # if iteration > self.cfg.Gaussian.kick_in_iter:
                #     lr = self.colornet_scheduler_args(iteration-self.cfg.Gaussian.kick_in_iter) 
                #     param_group['lr'] = lr 
                # else:          
                #     param_group['lr'] = self.cfg.color_net_lr
                lr = self.colornet_scheduler_args(iteration) 
                param_group['lr'] = lr 


            if param_group["name"] in ["shadow"]:
                # if iteration > self.cfg.Gaussian.kick_in_iter:
                #     lr = self.colornet_scheduler_args(iteration-self.cfg.Gaussian.kick_in_iter) 
                #     param_group['lr'] = lr 
                # else:          
                #     param_group['lr'] = self.cfg.color_net_lr
                lr = self.shadow_scheduler_args(iteration) 
                param_group['lr'] = lr 
            # if param_group["name"] in ["rot_net"]:
                
            #     lr = self.rotnet_scheduler_args(iteration -self.cfg.dfm_net.kick_in_iter)
             
            #     param_group['lr'] = lr 

            # if param_group["name"] in ["weights"]:
              
            #     lr = self.weight_scheduler_args(iteration-self.cfg.train.weight_kick_in_iter)
        
            #     param_group['lr'] = lr 

            if param_group["name"] in ["pose_refiner"]:
                if iteration<self.cfg.train.pose_kick_in_iter:
                    lr =0
                else:
                    lr = self.cfg.pose_refine_lr
                param_group['lr'] = lr   

            if param_group["name"] in ["lweight_offset_decoder"]:
                if iteration<self.cfg.train.weight_kick_in_iter:
                    lr =0
                else:
                    lr = self.cfg.lbs_offset_lr
                param_group['lr'] = lr    

   
        return 1

    def construct_list_of_attributes(self):
        l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        # All channels except the 3 DC
        for i in range(self._features_dc.shape[1]*self._features_dc.shape[2]):
            l.append('f_dc_{}'.format(i))
        for i in range(self._features_rest.shape[1]*self._features_rest.shape[2]):
            l.append('f_rest_{}'.format(i))
        l.append('opacity')
        for i in range(self._scaling.shape[1]):
            l.append('scale_{}'.format(i))
        # for i in range(self._rotation.shape[1]):
        #     l.append('rot_{}'.format(i))
        return l

    def save_ply(self, path, part=None):
        mkdir_p(os.path.dirname(path))

        xyz,_,_ ,_= get_xyz_from_bary(self.get_xyz,self.get_faces,self.get_bary, self.normal_deplace)
 
        xyz=xyz.detach().cpu().numpy()
      

        f_dc = self._features_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        f_rest = self._features_rest.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        opacities = self._opacity.detach().cpu().numpy()
        scale = self._scaling.detach().cpu().numpy()
        
        if part=='clothes':
            xyz=xyz[self._labels.bool().cpu()]
            f_dc=f_dc[self._labels.bool().cpu()]
            f_rest=f_rest[self._labels.bool().cpu()]
            opacities=opacities[self._labels.bool().cpu()]

            scale=scale[self._labels.bool().cpu()]
        elif part=='body':
            xyz=xyz[~self._labels.bool().cpu()]
            f_dc=f_dc[~self._labels.bool().cpu()]
            f_rest=f_rest[~self._labels.bool().cpu()]
            opacities=opacities[~self._labels.bool().cpu()]
     
            scale=scale[~self._labels.bool().cpu()]
        normals = np.zeros_like(xyz)
        dtype_full = [(attribute, 'f4') for attribute in self.construct_list_of_attributes()]

        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        attributes = np.concatenate((xyz, normals, f_dc, f_rest, opacities, scale), axis=1)
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el]).write(path)

    def save_ed_obj(self, filename):
        mkdir_p(os.path.dirname(filename))

        verts = self.get_xyz[self._ED_labels.bool()]
        faces = self._ED_faces - self.body_verts_num
      
        if type(verts) != torch.Tensor:
            verts = torch.FloatTensor(verts)
        if type(faces) != torch.Tensor:
            faces = torch.LongTensor(faces)

        verts = verts.cpu().detach()
        faces = faces.cpu().detach()

        pt3dio.save_obj(filename, verts, faces)
    
    def save_body_obj(self, filename):
        mkdir_p(os.path.dirname(filename))
    
        verts = self.get_xyz[~self._ED_labels.bool()]
        faces = self.body_model.faces
        if type(verts) != torch.Tensor:
            verts = torch.FloatTensor(verts)
        if type(faces) != torch.Tensor:
            faces = torch.LongTensor(faces)
        if self.hair_faces!=None:
            faces = torch.cat([faces.cpu(),(self.hair_faces - self.cloth_verts_num).cpu()])
            faces = torch.LongTensor(faces)
        verts = verts.cpu().detach()
        faces = faces.cpu().detach()

        pt3dio.save_obj(filename, verts, faces)
        
    def save_posed_ply(self, smplx_param, t_index, global_step, path,part=None):
        mkdir_p(os.path.dirname(path))
        v,gaussian_pos, gaussian_rot, rot_matrix, gaussian_scale, loss_dict = self.lbs_smplx(smplx_param, t_index, global_step, use_dfm_net=True)
 
        xyz = gaussian_pos[-1].detach().cpu().numpy()
        
        f_dc = self._features_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        f_rest = self._features_rest.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        opacities = self._opacity.detach().cpu().numpy()
        scale = self._scaling.detach().cpu().numpy()
        
        if part=='clothes':
            xyz=xyz[self._labels.bool().cpu()]
            f_dc=f_dc[self._labels.bool().cpu()]
            f_rest=f_rest[self._labels.bool().cpu()]
            opacities=opacities[self._labels.bool().cpu()]

            scale=scale[self._labels.bool().cpu()]
        elif part=='body':
            xyz=xyz[~self._labels.bool().cpu()]
            f_dc=f_dc[~self._labels.bool().cpu()]
            f_rest=f_rest[~self._labels.bool().cpu()]
            opacities=opacities[~self._labels.bool().cpu()]
     
            scale=scale[~self._labels.bool().cpu()]
        normals = np.zeros_like(xyz)
        dtype_full = [(attribute, 'f4') for attribute in self.construct_list_of_attributes()]

        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        attributes = np.concatenate((xyz, normals, f_dc, f_rest, opacities, scale), axis=1)
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el]).write(path)

    def save_posed_ed_obj(self, smplx_param, t_index, global_step,filename):
        mkdir_p(os.path.dirname(filename))

        v,gaussian_pos, gaussian_rot, rot_matrix, gaussian_scale, loss_dict = self.lbs_smplx(smplx_param, t_index, global_step, use_dfm_net=True)
        verts = v[-1,self._ED_labels.bool()]
        faces = self._ED_faces - self.body_verts_num
     
        if type(verts) != torch.Tensor:
            verts = torch.FloatTensor(verts)
        if type(faces) != torch.Tensor:
            faces = torch.LongTensor(faces)

        verts = verts.cpu().detach()
        faces = faces.cpu().detach()

        pt3dio.save_obj(filename, verts, faces)
    
    def save_posed_body_obj(self, smplx_param, t_index, global_step,filename):
        mkdir_p(os.path.dirname(filename))
        v,gaussian_pos, gaussian_rot, rot_matrix, gaussian_scale, loss_dict = self.lbs_smplx(smplx_param, t_index, global_step, use_dfm_net=True)
        verts = v[-1,~self._ED_labels.bool()]
        faces = self.body_model.faces
        if type(verts) != torch.Tensor:
            verts = torch.FloatTensor(verts)
        if type(faces) != torch.Tensor:
            faces = torch.LongTensor(faces)
        if self.hair_faces!=None:
            faces = torch.cat([faces.cpu(), (self.hair_faces - self.cloth_verts_num).cpu()])
            faces = torch.LongTensor(faces)
        verts = verts.cpu().detach()
        faces = faces.cpu().detach()

        pt3dio.save_obj(filename, verts, faces)

    def load_ply(self, path):
        plydata = PlyData.read(path)

        xyz = np.stack((np.asarray(plydata.elements[0]["x"]),
                        np.asarray(plydata.elements[0]["y"]),
                        np.asarray(plydata.elements[0]["z"])),  axis=1)
        opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]

        features_dc = np.zeros((xyz.shape[0], 3, 1))
        features_dc[:, 0, 0] = np.asarray(plydata.elements[0]["f_dc_0"])
        features_dc[:, 1, 0] = np.asarray(plydata.elements[0]["f_dc_1"])
        features_dc[:, 2, 0] = np.asarray(plydata.elements[0]["f_dc_2"])

        extra_f_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_rest_")]
        extra_f_names = sorted(extra_f_names, key = lambda x: int(x.split('_')[-1]))
        if self.cfg.Gaussian.color_net:
            features_extra = np.zeros((xyz.shape[0],3, len(extra_f_names)))
        else:
            # assert len(extra_f_names)==3*(self.max_sh_degree + 1) ** 2 - 3
            features_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
            for idx, attr_name in enumerate(extra_f_names):
                features_extra[:, idx] = np.asarray(plydata.elements[0][attr_name])
            # Reshape (P,F*SH_coeffs) to (P, F, SH_coeffs except DC)
            features_extra = features_extra.reshape((features_extra.shape[0], 3, (self.max_sh_degree + 1) ** 2 - 1))

        scale_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("scale_")]
        scale_names = sorted(scale_names, key = lambda x: int(x.split('_')[-1]))
        scales = np.zeros((xyz.shape[0], len(scale_names)))
        for idx, attr_name in enumerate(scale_names):
            scales[:, idx] = np.asarray(plydata.elements[0][attr_name])

        rot_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("rot")]
        rot_names = sorted(rot_names, key = lambda x: int(x.split('_')[-1]))
        rots = np.zeros((xyz.shape[0], len(rot_names)))
        for idx, attr_name in enumerate(rot_names):
            rots[:, idx] = np.asarray(plydata.elements[0][attr_name])

        self._xyz = nn.Parameter(torch.tensor(xyz, dtype=torch.float, device="cuda").requires_grad_(True))
        self._features_dc = nn.Parameter(torch.tensor(features_dc, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(torch.tensor(features_extra, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._opacity = nn.Parameter(torch.tensor(opacities, dtype=torch.float, device="cuda").requires_grad_(True))
        self._scaling = nn.Parameter(torch.tensor(scales, dtype=torch.float, device="cuda").requires_grad_(True))
        self._rotation = nn.Parameter(torch.tensor(rots, dtype=torch.float, device="cuda").requires_grad_(True))

        self.active_sh_degree = self.max_sh_degree

    def save_pos_dict(self,path):
        
        pos_dict={
            'body_pos': self.body_pos.clone().detach().cpu(),
            'cloth_pos':self.cloth_pos.clone().detach().cpu(),
        }
        pickle_dump(pos_dict, path)

    def update_mass(self):
        self.Dm_inv = make_Dm_inv(self.cloth_rest_pos.clone().detach(), self.cloth_faces.clone().detach())
        vertices= self.cloth_rest_pos.clone().detach().cpu().numpy()
        faces = self.cloth_faces.clone().detach().cpu().numpy()
        v0 = vertices[faces[:, 0]]
        v1 = vertices[faces[:, 1]]
        v2 = vertices[faces[:, 2]]

        u = v2 - v0
        v = v1 - v0

        if u.shape[-1] == 2:
            out = np.abs(np.cross(u, v)) / 2.0
        else:
            out = np.linalg.norm(np.cross(u, v), axis=-1) / 2.0
        self.f_area = torch.FloatTensor(out).cuda().unsqueeze(-1) 
        triangle_masses =   out

        vertex_masses = np.zeros(vertices.shape[0])
        np.add.at(vertex_masses, faces[:, 0], triangle_masses / 3)
        np.add.at(vertex_masses, faces[:, 1], triangle_masses / 3)
        np.add.at(vertex_masses, faces[:, 2], triangle_masses / 3)

        self.v_area = torch.FloatTensor(vertex_masses).cuda().unsqueeze(-1)
        self.v_mass = self.v_area * self.density
        

    def hood_setup(self, tryon_pinned=None, smplx_param_path=None):

        
        self.density =  0.20022 #set initial density
  
        self.update_mass() #compute f_area v_mass and Dm_inv
   

        #calculate coares edges and vertex level
        n_levels = self.cfg.hood.n_coarse_levels
        
        # center = np.random.choice(center_nodes)
        # center = center_nodes[0]
        coarse_edges_dict, center_list = add_coarse_edges(self.cloth_faces.cpu(), n_levels,approximate_center=True)
        
        center = np.random.choice(center_list)
        coarse_edges_dict = coarse_edges_dict[center]


        self.cloth_edge_coarse = coarse_edges_dict

        N = self._xyz[self._ED_labels.bool()].shape[0]
        vertex_level = np.zeros((N, 1)).astype(np.int64)
        for i in range(n_levels):
            edges_coarse = coarse_edges_dict[i].astype(np.int64)
            nodes_unique = np.unique(edges_coarse.reshape(-1))
            vertex_level[nodes_unique] = i + 1
        self.vertex_level = torch.tensor(vertex_level).long()

        self.cloth_vertex_type = torch.zeros(self._xyz[self._ED_labels.bool()].shape[0],1)

        # add pinned
        if tryon_pinned!=None:
            pinned = np.load(tryon_pinned)
            self.cloth_vertex_type[pinned] = 3
        elif self.cfg.hood.pinned_path!='':
            pinned = np.load(self.cfg.hood.pinned_path)
            self.cloth_vertex_type[pinned] = 3
        else:
            pass
        if self.cfg.hood.under_pinned_path!='':
            pinned = np.load(self.cfg.hood.under_pinned_path)
            self.cloth_vertex_type[pinned] = 3
        
        self.cloth_vertex_type =self.cloth_vertex_type.long()

        #genderate lbs verts pos
        batch_verts, obstacle_verts = self.batch_lbs(smplx_param_path=smplx_param_path)
        self.body_verts = batch_verts[:,:self.body_verts_num,:]
      
        self.test_body_pos = obstacle_verts
        self.test_cloth_pos = batch_verts[:,self.body_verts_num:self.body_verts_num+self.cloth_verts_num,:]

        torch.save(self.test_body_pos, os.path.join(self.cfg.workspace, 'test_body_pos.pt'))
        torch.save(self.test_cloth_pos, os.path.join(self.cfg.workspace, 'test_cloth_pos.pt'))
        torch.save(self.obstacle_faces, os.path.join(self.cfg.workspace, 'obstacle_faces.pt'))

        
        if self.hair_faces!=None:
            self.hair_pos = batch_verts[:,self.body_verts_num+self.cloth_verts_num:,:]

        

        
        import torch_geometric as pyg
        dl_class = pyg.loader.DataLoader
        sample = HeteroData()
        sample = self.get_whole_sample()
        dataset=Dataset(sample)
        dataloader = dl_class(dataset, batch_size=1)
        self.sample_batch = next(iter(dataloader))
        self.pure_sample = None
    
      
       
   
        if self.materials_coeff_input != None:
            print('use optimized para',self.materials_coeff_input)
        
      
      
    def criterion_pass(self, sample_step, criterion_dict):
        # sample_step.cloth_obj = self.cloth_obj
        loss_dict = dict()
        gradient_dict = dict()
        loss_weight_dict = dict()
        metrics_dict = dict()
        for criterion_name, criterion in criterion_dict.items():
            ld = criterion(sample_step)
            for k, v in ld.items():
                if 'loss' in k:
                    loss_dict[f"{criterion_name}_{k}"] = v
                elif 'gradient' in k:
                    gradient_dict[f"{criterion_name}_{k}"] = v
                elif 'weight' in k:
                    loss_weight_dict[f"{criterion_name}_{k}"] = v
                else:
                    metrics_dict[f"{criterion_name}_{k}"] = v
        return loss_dict, loss_weight_dict, gradient_dict, metrics_dict

    def train_hood_para(self):
        from torch.optim.lr_scheduler import ExponentialLR
        from ContourCraft.runners.utils.impulses import CollisionSolver
        self.safecheck_solver = CollisionSolver(self.hood_mcfg.runner.ccraft.safecheck)

  
        if self.materials_coeff_input == None:
            self.materials_coeff_input = nn.Parameter(torch.tensor([0.2845,0.4551,0.6475]).repeat(self.cloth_verts_num,1).cuda())
        if self.over_rest_pos == None: 
            self.over_rest_pos =  nn.Parameter(self.cloth_rest_pos.clone())



        self.over_v_mass =  nn.Parameter(self.v_mass.clone())

        para_group = [
            {'params': [self.over_v_mass],'lr': 1e-4, "name": "over_rest_pos"},
            {'params': [self.over_rest_pos],'lr': 1e-4, "name": "over_rest_pos"},
            {'params': [self.hood_model._learned_model.parameters()],'lr': 5e-4, "name": "gnn_model"},
            {'params': [self.materials_coeff_input], 'lr': 1e-4, "name": "materials_coeff_input"},
        ]
      
        self.para_optimizer = torch.optim.Adam([self.materials_coeff_input], lr=1e-4)
        self.para_scheduler = ExponentialLR(self.para_optimizer, gamma=0.9)
        max_epochs = 20
        for epoch in range(max_epochs):
            print(f'start_training epoch {epoch}')
            for t_index in trange(self.cfg.data.n_train):
          
             

                override_input ={
                    'material_input':self.materials_coeff_input,
                    'over_rest_pos': self.over_rest_pos,
                    'over_v_mass' : self.over_v_mass
                }

                sample_step= self.get_sample_for(t_index).clone().detach()
              
                sample_step = self.safecheck_solver.mark_penetrating_faces_obstacle(sample_step)
                
                sample_step = self.hood_model(sample_step, is_training=True, override_input=override_input)
                loss_dict_hood, loss_weight_dict_hood, gradient_dict, loss_metrics_dict = self.criterion_pass(sample_step, self.criterion_dict_hood)
                

                
                rec_loss=l2_loss(sample_step['cloth'].pred_pos, self.cloth_pos[t_index+2]) 
                
                loss_dict_hood['l2_loss'] = rec_loss * 100000

                loss = sum(loss_dict_hood.values())
          
                
                self.para_optimizer.zero_grad()    
                                  
                loss.backward()
          
                self.para_optimizer.step()
            

            os.makedirs(os.path.join(self.cfg.workspace, 'checkpoints_hood'), exist_ok=True)
            file_path=os.path.join(self.cfg.workspace,f"checkpoints_hood/{self.cfg.max_iters + self.cfg.data.n_train * (epoch+1)}.pth")
            torch.save((self.capture(), self.cfg.max_iters + self.cfg.data.n_train * (epoch+1)), file_path)
            old_path =   os.path.join(self.cfg.workspace,f"checkpoints_hood/{self.cfg.max_iters + self.cfg.data.n_train * (epoch)}.pth")
            if os.path.exists(old_path):
                os.remove(old_path)
           
            self.para_scheduler.step()
       


    def get_whole_sample(self):

        sample = HeteroData()
        cloth_state={}

        cloth_state['prev_pos'] = self.test_cloth_pos[:-2].permute(1,0,2)
        cloth_state['pos'] = self.test_cloth_pos[1:-1].permute(1,0,2)
        cloth_state['target_pos'] = self.test_cloth_pos[2:].permute(1,0,2)
        cloth_state['vertex_type'] = self.cloth_vertex_type.cuda().long()

        cloth_state['rest_pos'] = self.cloth_rest_pos

        cloth_state['faces_batch'] = self.cloth_faces.T.cuda()
        cloth_state['vertex_level'] = self.vertex_level.cuda().long() 
        cloth_state['garment_id'] = self.garment_id.cuda().long().unsqueeze(-1)

        cloth_state['iter'] = torch.tensor([0]).cuda()

        cloth_state['lame_mu'] = torch.ones(1).cuda()* self.cfg.hood.lame_mu
        cloth_state['lame_lambda'] = torch.ones(1).cuda()* self.cfg.hood.lame_lambda
        cloth_state['bending_coeff'] = torch.ones(1).cuda()* self.cfg.hood.bending_coeff
        cloth_state['lame_mu_input'] = relative_between_log(self.cfg.hood.lame_mu_min, self.cfg.hood.lame_mu_max,
                                                 cloth_state['lame_mu'])
        cloth_state['lame_lambda_input'] = relative_between(self.cfg.hood.lame_lambda_min, self.cfg.hood.lame_lambda_max,
                                                 cloth_state['lame_lambda'])
        cloth_state['bending_coeff_input'] = relative_between_log(self.cfg.hood.bending_coeff_min,
                                                       self.cfg.hood.bending_coeff_max, cloth_state['bending_coeff'])
        cloth_state['v_mass'] = self.v_mass                                               
        cloth_state['velocity'] =  cloth_state['pos'] - cloth_state['prev_pos'] 
        cloth_state['f_area'] = self.f_area
        cloth_state['f_connectivity'], cloth_state['f_connectivity_edges'] = get_face_connectivity_combined(self.cloth_faces)
        cloth_state['Dm_inv'] = self.Dm_inv
        

        cloth_state['timestep'] = torch.tensor([[self.regular_ts]]).cuda() #[1,1]
        cloth_state['is_init'] = torch.tensor([[0.]]).cuda() #[1,1]


        
        
        for k, v in cloth_state.items():
            setattr(sample['cloth'], k, v)


        body_state = {}

  
        body_state['faces_batch'] = self.obstacle_faces.cuda().T
        body_state['prev_pos'] = self.test_body_pos[:-2].permute(1,0,2)
        body_state['pos'] = self.test_body_pos[1:-1].permute(1,0,2)
        body_state['target_pos'] = self.test_body_pos[2:].permute(1,0,2)
        body_state['vertex_type'] =  torch.ones(self.test_body_pos.shape[1],1).cuda().long()
        body_state['vertex_level'] = torch.zeros(self.test_body_pos.shape[1],1).cuda().long()
    
      
        body_state['velocity'] = body_state['pos'] - body_state['prev_pos']
        body_state['next_velocity'] = body_state['target_pos'] - body_state['pos']
        
        
        for k, v in body_state.items():
            setattr(sample['obstacle'], k, v)

     
        sample['cloth', 'mesh_edge', 'cloth'].edge_index  = triangles_to_edges(self.cloth_faces.unsqueeze(0))
        for i in range(self.cfg.hood.n_coarse_levels):
            key = f'coarse_edge{i}'
            edges_coarse = self.cloth_edge_coarse[i].astype(np.int64)
            edges_coarse = np.concatenate([edges_coarse, edges_coarse[:, [1, 0]]], axis=0)
            coarse_edges = torch.tensor(edges_coarse.T).cuda()
            sample['cloth', key, 'cloth'].edge_index = coarse_edges

        # sample.num_graphs = 1
        return sample

    def get_sample_for(self, t_index,test=False):
        
        sample_batch = copy_pyg_batch(self.sample_batch.clone().detach())
 
    
        cloth_state={}
        if test:
            used_body_pos = self.test_body_pos
            used_cloth_pos = self.test_cloth_pos
            
        else:
            # used_body_pos = self.body_pos

            used_body_pos = self.test_body_pos #pbb1206debug: use test_body_pos to train

            used_cloth_pos = self.cloth_pos
            cloth_state['vertex_type'] = torch.zeros_like(self.cloth_vertex_type).cuda().long()

        
        cloth_state['prev_pos'] = used_cloth_pos[t_index]     
        cloth_state['pos'] = used_cloth_pos[t_index+1]
        if t_index ==1:
            cloth_state['prev_pos'] = cloth_state['pos']
        cloth_state['target_pos'] = used_cloth_pos[t_index+2]
        # cloth_state['rest_pos'] = self.cloth_rest_pos

        
        cloth_state['velocity'] = used_cloth_pos[t_index+1] - used_cloth_pos[t_index] 
        cloth_state['v_mass'] = self.v_mass
        cloth_state['f_area'] = self.f_area
        cloth_state['Dm_inv'] = self.Dm_inv
       
        cloth_state['timestep'] = torch.tensor([[self.regular_ts]]).cuda()
        cloth_state['is_init'] = torch.tensor([[0.]]).cuda()
 
        penetrating_mask = torch.zeros_like(cloth_state['pos'][:,:1]).bool()
  
        cloth_state['penetrating_mask'] = penetrating_mask

        for k, v in cloth_state.items():
            setattr(sample_batch['cloth'], k, v)


        body_state = {}
        body_state['pos'] = used_body_pos[t_index+1]
        
        body_state['prev_pos'] = used_body_pos[t_index]
        if t_index ==1:
            body_state['prev_pos'] = body_state['pos']
        body_state['target_pos'] = used_body_pos[t_index+2]
        body_state['velocity'] = used_body_pos[t_index+1] - used_body_pos[t_index] 
        body_state['next_velocity'] = used_body_pos[t_index+2] - used_body_pos[t_index+1]



    

        for k, v in body_state.items():
            setattr(sample_batch['obstacle'], k, v)



        # self.sample_batch.num_graphs = 1

        return sample_batch
    

    def forward(self,smplx_params,t_index, global_step):
        
        if self.step_num==0:   
            return self.lbs_smplx(smplx_params,t_index,global_step)
        else:
           

            positions=[]

            for i in range(self.step_num):
                state=self.get_sample_for(t_index,test=True).clone().detach()
              
                if self.materials_coeff_input != None:
            
                    
                    override_input ={
                    'material_input':self.materials_coeff_input,
                    'over_rest_pos':self.over_rest_pos,
                    'over_v_mass' : self.over_v_mass
                    }
               
                   
                    state = self.hood_model(state, is_training=False,override_input=override_input)
                else:
                
                    sample_step = state
                    # with torch.no_grad():
                    sample_step = self.hood_model(sample_step, is_training=False)
                    state = sample_step
                if self.hair_faces!=None:
                    positions.append(torch.cat([self.body_verts[t_index+2], state['cloth'].pred_pos,self.hair_pos[t_index+2]]))
                else:
                    positions.append(torch.cat([self.body_verts[t_index+2], state['cloth'].pred_pos]))
                self.test_cloth_pos[t_index+2] = state['cloth'].pred_pos.clone().detach()
                # self.test_body_pos[t_index+2] = state['obstacle'].target_pos.detach()


            gaussian_poss,gaussian_rots,rot_matrixs,gaussian_scales=[],[],[],[]
            for pos in positions:

                gaussian_pos, gaussian_rot, rot_matrix, gaussian_scale = get_xyz_from_bary(pos, self.get_faces, self.get_bary, self.normal_deplace)
                gaussian_scale= torch.nn.functional.relu(self._scaling.clamp(0.2,3) * gaussian_scale) + 1e-8

                gaussian_poss.append(gaussian_pos)
                gaussian_rots.append(gaussian_rot)
                rot_matrixs.append(rot_matrix)
                gaussian_scales.append(gaussian_scale)
            
            positions =torch.stack(positions,dim=0) #[B,n,3]
            gaussian_poss =torch.stack(gaussian_poss,dim=0)
            gaussian_rots =torch.stack(gaussian_rots,dim=0)
            rot_matrixs =torch.stack(rot_matrixs,dim=0)
            gaussian_scales =torch.stack(gaussian_scales,dim=0)
     
           
           
            loss_dict={}
            return positions,gaussian_poss, gaussian_rots, rot_matrixs, gaussian_scales, loss_dict

    def save_traj_dict(self,path):
        trajectories_dicts={}
        trajectories_dicts['pred'] = self.test_cloth_pos[2:].clone().detach().cpu()
        trajectories_dicts['obstacle'] = self.test_body_pos[2:].clone().detach().cpu()
      
        trajectories_dicts['cloth_faces'] = self.cloth_faces.cpu().numpy()
        if self.cfg.hood.drop_hand:
            trajectories_dicts['obstacle_faces'] = self.obstacle_faces.cpu().numpy()
        else:
            trajectories_dicts['obstacle_faces'] = self.body_model.faces
        pickle_dump(trajectories_dicts, path)