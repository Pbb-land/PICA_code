#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
import torch
import math
from diff_surfel_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from gaussian.network_dfm import GaussianModel
from utils.sh_utils import eval_sh
from utils.graphics_utils import get_rigid_loss
# from .nvdi_renderer import MeshRenderer
from utils.point_utils import depth_to_normal
import torch.nn.functional as F
from pytorch3d.structures import Meshes
import torch.nn as nn

def pad_to_multiple_of_k(tensor,k=16):
 
    _, h, w = tensor.size()

   
    pad_h = (k - h % k) % k
    pad_w = (k - w % k) % k

  
    padding = (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2)

 
    padded_tensor = F.pad(tensor, padding)

    return padded_tensor,padding


def unpad_tensor(padded_tensor, original_height,original_width,padding):
   
    _, padded_h, padded_w = padded_tensor.size()


    start_h = padding[2]
    end_h = start_h + original_height
    start_w = padding[0]
    end_w = start_w + original_width

  
    original_tensor = padded_tensor[:, start_h:end_h, start_w:end_w]

    return original_tensor

def rot_trans_pts(geometry, rot, trans):
    return torch.bmm(geometry, rot.permute(0, 2, 1)) + trans.unsqueeze(1)

def render(viewpoint_camera,smplx_params,t_index,pc : GaussianModel, pipe, bg_color : torch.Tensor, global_step=300000, scaling_modifier = 1.0, override_color = None, only_render_cloth=False):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
 
    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros((pc.get_features.shape[0], 3), dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform.cuda(),
        projmatrix=viewpoint_camera.full_proj_transform.cuda(),
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center.cuda(),
        prefiltered=False,
        debug=pipe.debug
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

   
    mesh_poss, means3Ds, rotations, rot_matrixs, scales, loss_dict = pc.forward(smplx_params,t_index,global_step)
    
    
    rendered_images,rendered_masks,rendered_parsings = [], [], []
  

    for means3D, rotation, rot_matrix, scale in zip(means3Ds, rotations, rot_matrixs, scales):
        means2D = screenspace_points
        opacity = pc.get_opacity

        min_scale,_ = torch.min(scale,dim=-1,keepdim=True)
        bound_scale =3*min_scale.expand_as(scale)
        scale = torch.clamp(scale,max=bound_scale)
        
        cov3D_precomp = None
        pipe.compute_cov3D_python = False

        
        clothes_labels = pc.get_labels
        body_labels=1-clothes_labels
       
        labels=clothes_labels
        labels3D = pc.get_labels3D
      
        
        

        # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
        # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
        pipe.convert_SHs_python=True
        shs = None
        colors_precomp = None
        if pc.cfg.Gaussian.color_net:
            dir_pp = (means3D - viewpoint_camera.camera_center.repeat(pc.get_features.shape[0], 1).cuda())
            dir_pp_normalized = dir_pp/dir_pp.norm(dim=1, keepdim=True)
             
            roted_dir_pp=torch.bmm(rot_matrix.transpose(1,2), dir_pp_normalized.unsqueeze(-1)).squeeze(-1)
            colors_precomp = pc.color_net(pc.get_features, roted_dir_pp, smplx_params, t_index,global_step)
        else:
   
            shs = pc.get_features
      
        

        if only_render_cloth:
            if shs ==None:
                clothes_shs=None
                clothes_colors_precomp=colors_precomp[clothes_labels.bool()]
            else:
                clothes_shs=shs[clothes_labels.bool()]
                clothes_colors_precomp=None
            if cov3D_precomp == None:
                cloth_rotation = rotation[clothes_labels.bool()]
                cloth_scale = scale[clothes_labels.bool()]
                cloth_cov3D_precomp = None
            else:
                cloth_cov3D_precomp= cov3D_precomp[clothes_labels.bool()]
                cloth_rotation=None
                cloth_scale=None         
            rendered_image,radii,rendered_depth, rendered_mask,rendered_parsing  = rasterizer(
                means3D = means3D[clothes_labels.bool()],
                means2D = means2D[clothes_labels.bool()],
                shs = clothes_shs,
                colors_precomp = clothes_colors_precomp,
                opacities = opacity[clothes_labels.bool()],
                scales = cloth_scale,
                rotations =cloth_rotation,
                cloth_labels = labels3D[clothes_labels.bool()],
                cov3D_precomp = cloth_cov3D_precomp)
    
        else:

            rendered_image,radii, allmap = rasterizer(
                means3D = means3D,
                means2D = means2D,
                shs = shs,
                colors_precomp = colors_precomp,
                opacities = opacity,
                scales = scale,
                rotations = rotation,
                cloth_labels = labels3D,
                cov3D_precomp = cov3D_precomp)
            render_alpha = allmap[1:2]
            rendered_parsing = allmap[7:10]
            

            # get normal map
            # transform normal from view space to world space
            render_normal_map = allmap[2:5].clone()
            render_normal = (allmap[2:5].permute(1,2,0) @ (viewpoint_camera.world_view_transform[:3,:3].T.cuda())).permute(2,0,1)
           
            # get median depth map
            render_depth_median = allmap[5:6]
            render_depth_median = torch.nan_to_num(render_depth_median, 0, 0)

            # get expected depth map
            render_depth_expected = allmap[0:1]
            render_depth_expected = (render_depth_expected / render_alpha)
            render_depth_expected = torch.nan_to_num(render_depth_expected, 0, 0)
            
            # get depth distortion map
            render_dist = allmap[6:7]

            # psedo surface attributes
            # surf depth is either median or expected by setting depth_ratio to 1 or 0
            # for bounded scene, use median depth, i.e., depth_ratio = 1; 
           
            # for unbounded scene, use expected depth, i.e., depth_ration = 0, to reduce disk anliasing.
            surf_depth = render_depth_median
            
            # assume the depth points form the 'surface' and generate psudo surface normal for regularizations.
            surf_normal = depth_to_normal(viewpoint_camera, surf_depth) #[H,W,3]
            # surf_normal_map = (surf_normal.clone() @ viewpoint_camera.world_view_transform[:3,:3].cuda()).permute(2,0,1)

       
            
            surf_normal = surf_normal.permute(2,0,1)
           
            # remember to multiply with accum_alpha since render_normal is unnormalized.
            surf_normal = surf_normal * (render_alpha).clone().detach()
            if global_step>pc.cfg.shadow_module.kick_in_iter:
        
                used_normal_map = render_normal_map
            
                C, H, W = used_normal_map.shape      #[3,H,W]
         
                used_normal_map=((used_normal_map + 1.0) / 2.0) * (render_alpha).clone().detach()
       
                if pc.cfg.shadow_module.net=='mlp':
         
                    shadings = pc.shadow_module(used_normal_map.permute(1,2,0).reshape(-1, H * W, 3))  # B x N x 1
                    shadings = shadings.reshape(H, W, 1)
                    shadings = shadings.permute(2,0,1)
                else:
                    padded_normal,padding = pad_to_multiple_of_k(used_normal_map)
                    shadings = pc.shadow_module(padded_normal.unsqueeze(0)).squeeze(0)
                    shadings= unpad_tensor(shadings,H,W,padding)

           
                final_image = (rendered_image + 0.5*shadings * render_alpha.clone().detach()).clamp(0, 1)
        
                

                rendered_images.append(final_image)
            else:
                shadings = torch.zeros_like(rendered_image)
                rendered_images.append(rendered_image)
            rendered_masks.append(render_alpha)
            rendered_parsings.append(rendered_parsing)
    rendered_images =torch.stack(rendered_images,dim=0)
    rendered_masks =torch.stack(rendered_masks,dim=0)
    rendered_parsings =torch.stack(rendered_parsings,dim=0)
        
   
    return {"render": rendered_images,
            "shadings": shadings,
            'albedo': rendered_image,
            "mask": rendered_masks,
            "parsing": rendered_parsings,
            "loss_dict": loss_dict,
            "viewspace_points": screenspace_points,
            "visibility_filter" : radii > 0,
            "radii": radii,
            'rend_normal': render_normal,
            'rend_dist': render_dist,
            'surf_depth': surf_depth,
            'surf_normal': surf_normal,
            'used_normal_map': render_normal_map}


