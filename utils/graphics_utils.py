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
from pytorch3d.transforms import * 

import einops
import torch
import math
import numpy as np
from typing import NamedTuple
from utils.loss_utils import l1_loss
import pickle

class BasicPointCloud(NamedTuple):
    points : np.array
    colors : np.array
    normals : np.array

def geom_transform_points(points, transf_matrix):
    P, _ = points.shape
    ones = torch.ones(P, 1, dtype=points.dtype, device=points.device)
    points_hom = torch.cat([points, ones], dim=1)
    points_out = torch.matmul(points_hom, transf_matrix.unsqueeze(0))

    denom = points_out[..., 3:] + 0.0000001
    return (points_out[..., :3] / denom).squeeze(dim=0)

def getWorld2View(R, t):#w2c
    Rt = np.zeros((4, 4))
    Rt[:3, :3] = R.transpose()
    Rt[:3, 3] = t
    Rt[3, 3] = 1.0
    return np.float32(Rt)

def getWorld2View2(R, t, translate=np.array([.0, .0, .0]), scale=1.0): #w2c
    Rt = np.zeros((4, 4))
    Rt[:3, :3] = R.transpose()
    Rt[:3, 3] = t
    Rt[3, 3] = 1.0

    C2W = np.linalg.inv(Rt)
    cam_center = C2W[:3, 3]
    cam_center = (cam_center + translate) * scale
    C2W[:3, 3] = cam_center
 
    Rt = np.linalg.inv(C2W)
    
    return np.float32(Rt)

def getProjectionMatrix(znear, zfar, fovX, fovY):
    tanHalfFovY = math.tan((fovY / 2))
    tanHalfFovX = math.tan((fovX / 2))

    top = tanHalfFovY * znear
    bottom = -top
    right = tanHalfFovX * znear
    left = -right

    P = torch.zeros(4, 4)

    z_sign = 1.0

    P[0, 0] = 2.0 * znear / (right - left)
    P[1, 1] = 2.0 * znear / (top - bottom)
    P[0, 2] = (right + left) / (right - left)
    P[1, 2] = (top + bottom) / (top - bottom)
    P[3, 2] = z_sign
    P[2, 2] = z_sign * zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    return P

def getProjectionMatrix_refine(K: torch.Tensor, H, W, znear=0.001, zfar=1000):
    fx = K[0, 0]
    fy = K[1, 1]
    cx = K[0, 2]
    cy = K[1, 2]
    s = K[0, 1]
    P = torch.zeros(4, 4, dtype=K.dtype, device=K.device)
    z_sign = 1.0

    P[0, 0] = 2 * fx / W
    P[0, 1] = 2 * s / W
    P[0, 2] = -1 + 2 * (cx / W)

    P[1, 1] = 2 * fy / H
    P[1, 2] = -1 + 2 * (cy / H)

    P[2, 2] = z_sign * (zfar + znear) / (zfar - znear)
    P[2, 3] = -1 * z_sign * 2 * zfar * znear / (zfar - znear) # z_sign * 2 * zfar * znear / (zfar - znear)
    P[3, 2] = z_sign

    return P

def fov2focal(fov, pixels):
    return pixels / (2 * math.tan(fov / 2))

def focal2fov(focal, pixels):
    return 2*math.atan(pixels/(2*focal))

def polar_decomposition(matrix):
   
    U, S, V = torch.svd(matrix)
    Q = torch.bmm(U, V.transpose(1,2))
    
    return Q

def get_face_normal():
    pass

def get_xyz_from_bary(verts, faces, bary, deplace, eps=1e-8):
    #verts[N,3]
    #faces[faces,3]
    #bary[faces,N_b,3]
    #return verts[N+faces*N_b,3]

    def dot(v, u):
        return (v * u).sum(dim=-1, keepdim=True)
        
    def proj(v, u):
        """
        projection of vector v onto subspace spanned by u

        vector u is assumed to be already normalized
        """
        coef = dot(v, u)
        return coef * u

    if bary == None:
        return verts
    triangles = verts[faces] #[faces,3,3]

    a=verts[faces[:,0]] #[F,3]
    b=verts[faces[:,1]]
    c=verts[faces[:,2]]
    edge0 = b - a
    edge1 = c - b
    edge2 = a - c
    normals= torch.linalg.cross(edge0, edge1) + torch.linalg.cross(edge1, edge2) + torch.linalg.cross(edge2, edge0) #[F,3]
    v0 = normals / (torch.linalg.vector_norm(normals, dim=-1, keepdim=True) + eps)
    means = torch.mean(triangles, dim=1)
    v1 = a - means
    v1_norm = torch.linalg.vector_norm(v1, dim=-1, keepdim=True) + eps
    v1 = v1 / v1_norm
    v2_init = b - means
    v2 = v2_init - proj(v2_init, v0) - proj(v2_init, v1)  # Gram-Schmidt
    v2 = v2 / (torch.linalg.vector_norm(v2, dim=-1, keepdim=True) + eps)

    s1 = v1_norm / 2.
    s2 = dot(v2_init, v2) / 2.
    s0 = eps * torch.ones_like(s1)

    # scales = torch.concat((s0, s1, s2), dim=1).unsqueeze(dim=1)
    # gaussian_scale = scales.broadcast_to((*bary.shape[:2], 3)).flatten(start_dim=0, end_dim=1)


    scales = torch.concat((s1, s2), dim=1).unsqueeze(dim=1) #[2d gaussian]
    gaussian_scale = scales.broadcast_to((*bary.shape[:2], 2)).flatten(start_dim=0, end_dim=1)
    

    # rotation = torch.stack((v0, v1, v2), dim=1).unsqueeze(dim=1) #[F,1,3,3] #v0 v1 v2行向量的拼接
    rotation = torch.stack((v1, v2, v0), dim=1).unsqueeze(dim=1) #2d gaussian
    rotation = rotation.broadcast_to((*bary.shape[:2], 3, 3)).flatten(start_dim=0, end_dim=1) #[N_g,3,3]
    rotation = rotation.transpose(-2, -1) #行向量转为列向量
    rot_matrix = rotation.clone() #[N,3,3] 
    # rot_matrix
    gaussian_rot = matrix_to_quaternion(rotation)

  
    # breakpoint()
    triangle_scale = (s1+s2)/2 #[F,1]
    face_points = torch.bmm(bary,triangles) #+ (triangle_scale*normals).unsqueeze(1).repeat(1,deplace.shape[1],1) * deplace.clamp(-5,5) #[F,N_b,3]
    gaussian_pos = face_points.reshape(-1,3) #[N_g,3]

    # gaussian_scale /= math.sqrt(bary.shape[1])
    # gaussian_scale *= 3

    return gaussian_pos, gaussian_rot.detach(), rot_matrix.detach(), gaussian_scale.detach()

def get_dfmed_rotation(ori_pos,dfm_v,neighbors_index):
    ori_n=ori_pos[neighbors_index] - ori_pos.unsqueeze(1).repeat(1,neighbors_index.shape[1],1)
    dfm_n=dfm_v[neighbors_index] - dfm_v.unsqueeze(1).repeat(1,neighbors_index.shape[1],1)
    ori_n=ori_n.transpose(1,2)
    dfm_n=dfm_n.transpose(1,2)

    assert (neighbors_index.shape[1] >=3)
    if (neighbors_index.shape[1] == 3):
        dfm_matrix=torch.bmm(dfm_n,ori_n.inverse())
        rot_matrix=polar_decomposition(dfm_matrix)
    else:
        #solve J*A=B least squire problem
        B=torch.bmm(dfm_n,ori_n.transpose(1,2))
        A=torch.bmm(ori_n,ori_n.transpose(1,2))
        dfm_matrix = torch.bmm(B,A.inverse())
        rot_matrix=polar_decomposition(dfm_matrix)

    return rot_matrix


def get_face_rotation(verts,faces,eps=1e-8):
    def dot(v, u):
        return (v * u).sum(dim=-1, keepdim=True)
    def proj(v, u):
        """
        projection of vector v onto subspace spanned by u

        vector u is assumed to be already normalized
        """
        coef = dot(v, u)
        return coef * u
    triangles = verts[faces] #[faces,3,3]
    a=verts[faces[:,0]] #[F,3]
    b=verts[faces[:,1]]
    c=verts[faces[:,2]]
    edge0 = b - a
    edge1 = c - b
    edge2 = a - c
    normals= torch.linalg.cross(edge0, edge1) + torch.linalg.cross(edge1, edge2) + torch.linalg.cross(edge2, edge0) #[F,3]
    v0 = normals / (torch.linalg.vector_norm(normals, dim=-1, keepdim=True) + eps)
    means = torch.mean(triangles, dim=1)
    v1 = triangles[:, 1] - means
    v1_norm = torch.linalg.vector_norm(v1, dim=-1, keepdim=True) + eps
    v1 = v1 / v1_norm
    v2_init = triangles[:, 2] - means
    v2 = v2_init - proj(v2_init, v0) - proj(v2_init, v1)  # Gram-Schmidt
    v2 = v2 / (torch.linalg.vector_norm(v2, dim=-1, keepdim=True) + eps)
    rotation = torch.stack((v0, v1, v2), dim=1) #[F,3,3]
    rotation = rotation.transpose(-2, -1)
    return rotation

def get_dfmed_rotation_face(ori_pos,dfm_v,faces):
    ori_basis = get_face_rotation(ori_pos,faces)
    dfm_basis = get_face_rotation(dfm_v,faces)
    # breakpoint()
    faces_rotations =torch.bmm(dfm_basis, ori_basis.transpose(1,2))
    return faces_rotations

def make_einops_str(ndims, insert_k=None):
    linds = ['l', 'm', 'n', 'o', 'p']

    if insert_k is None:
        symbols = linds[:ndims]
    else:
        symbols = linds[:insert_k]
        symbols.append('k')
        symbols += linds[insert_k:ndims]

    out_str = ' '.join(symbols)
    return out_str

def make_repeat_str(tensor, dim):
    ndims = len(tensor.shape)

    out_str = []
    out_str.append(make_einops_str(ndims))
    out_str.append('->')
    out_str.append(make_einops_str(ndims, insert_k=dim))

    out_str = ' '.join(out_str)

    return out_str

def gather(data: torch.Tensor, index: torch.LongTensor, dim_gather: int, dim_data: int, dim_index: int):
    input_repeat_str = make_repeat_str(data, dim_data)
    index_repeat_str = make_repeat_str(index, dim_index + 1)

    data_repeat = einops.repeat(data, input_repeat_str, k=index.shape[dim_index])
    index_repeat = einops.repeat(index, index_repeat_str, k=data.shape[dim_data])

    out = torch.gather(data_repeat, dim_gather, index_repeat)

    return out


def unsorted_segment_sum(data, index, dim_sum: int, dim_input: int, dim_index: int, n_verts=None):
    input_repeat_str = make_repeat_str(data, dim_input)
    index_repeat_str = make_repeat_str(index, dim_index + 1)

    data_repeat = einops.repeat(data, input_repeat_str, k=index.shape[dim_index])
    index_repeat = einops.repeat(index, index_repeat_str, k=data.shape[dim_input])

    B = data.shape[:dim_sum]
    n_verts = n_verts or index.max().item() + 1

    out = torch.zeros(*B, n_verts, index.shape[dim_index], data.shape[dim_input]).to(data.device)
    out = out.scatter_add(dim_sum, index_repeat, data_repeat)
    out = out.sum(dim=-2)

    return out

def get_verts_rotation(ori_pos,dfm_v,faces):
   
    f = faces

    ori_triangles = gather(ori_pos, f, 1, 2, 2)
    dfm_triangles = gather(dfm_v, f, 1, 2, 2)

    v0, v1, v2 = torch.unbind(ori_triangles, dim=-2)
    e0 = v1 - v0
    e1 = v2 - v1
    e2 = v0 - v2
    face_normals = torch.linalg.cross(e0, e1) + torch.linalg.cross(e1, e2) + torch.linalg.cross(e2, e0)  # F x 3
    basis_0 = torch.nn.functional.normalize((v0 - (v0+v1+v2)/3), p=2, dim=-1) 
    basis_1 = torch.nn.functional.normalize(face_normals, p=2, dim=-1) 
    basis_2 = torch.nn.functional.normalize(torch.cross(basis_0, basis_1), p=2, dim=-1) 
    faces_basis_ori=torch.cat([basis_0.unsqueeze(-1),basis_1.unsqueeze(-1),basis_2.unsqueeze(-1)],dim=-1)

    v0, v1, v2 = torch.unbind(dfm_triangles, dim=-2)
    e0 = v1 - v0
    e1 = v2 - v1
    e2 = v0 - v2
    face_normals = torch.linalg.cross(e0, e1) + torch.linalg.cross(e1, e2) + torch.linalg.cross(e2, e0)  # F x 3
    basis_0 = torch.nn.functional.normalize((v0 - (v0+v1+v2)/3), p=2, dim=-1) 
    basis_1 = torch.nn.functional.normalize(face_normals, p=2, dim=-1) 
    basis_2 = torch.nn.functional.normalize(torch.cross(basis_0, basis_1), p=2, dim=-1) 
    faces_basis_dfm=torch.cat([basis_0.unsqueeze(-1),basis_1.unsqueeze(-1),basis_2.unsqueeze(-1)],dim=-1)
    breakpoint()
    faces_rotations =matrix_to_quaternion(torch.bmm(faces_basis_dfm[0], faces_basis_ori[0].transpose(1,2))).unsqueeze(0)

    verts_rotation = unsorted_segment_sum(faces_rotations, f, 1, 2, 2)

    return faces_rotations,verts_rotation
    # return unsorted_segment_sum(faces_rotations, faces, 1, 2, 2)

def get_rigid_loss(cur_pos,temp_pos,rot_matrix,neighbors):

    edge=temp_pos[neighbors] - temp_pos.unsqueeze(1).repeat(1,neighbors.shape[1],1)
    cur_edge=cur_pos[neighbors] - cur_pos.unsqueeze(1).repeat(1,neighbors.shape[1],1) #[N,K,3]
    edge=edge.transpose(1,2)#[N,3,k]
    cur_edge=cur_edge.transpose(1,2)#[N,3,k]
    loss=l1_loss(torch.bmm(rot_matrix,edge),cur_edge)
    return loss

def rot_reg_loss(q):
    #q[B,4]
    I = torch.tensor([1,0,0,0],device=q.device).unsqueeze(0).expand_as(q)
    return l1_loss(I,q)

def replace_pose_in_pickle(shape_pickle_path,pose_pickle_path,save_path):
    
    with open(shape_pickle_path, 'rb') as f:
        shape_pickle = pickle.load(f)
    with open(pose_pickle_path, 'rb') as f:
        pose_pickle = pickle.load(f)
    breakpoint()
    # pose_pickle['betas'] = shape_pickle['betas']
    shape_pickle['body_pose']=pose_pickle['body_pose']
    global_orient = shape_pickle['global_orient'][0:1].repeat(shape_pickle['body_pose'].shape[0],0)
    transl = shape_pickle['transl'][0:1].repeat(shape_pickle['body_pose'].shape[0],0)
    shape_pickle['global_orient'] = global_orient
    shape_pickle['transl'] = transl
    with open(save_path, 'wb') as f:
        pickle.dump(shape_pickle, f)


if __name__=='__main__':
    # face=torch.tensor([[0,1,2]])
    # v=torch.tensor([[1,0,0],[0,1,0],[0,0,1]]).float()
    # sample = torch.tensor([[[1./3,1./3,1./3],[1./9,4./9,4./9],[4./9,1./9,4./9],[4./9,4./9,1./9]]])
    # densify_v=get_xyz_from_bary(v,face,sample)

    # print(densify_v,densify_v.shape)
    replace_pose_in_pickle('/data3/pbb/gaussian_avatar0111/exp/20240117/f3c_cloth_flatten2/pose_sequence.pkl','/data3/pbb/gaussian_avatar0111/exp/compare_exp/zju377/pose_sequence.pkl',\
                           '/data3/pbb/gaussian_avatar0111/assets/novel_pose/f3c_377.pkl')

