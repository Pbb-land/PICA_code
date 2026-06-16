import trimesh
# import openmesh as om
from plyfile import PlyData, PlyElement
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import os

from typing import Optional, Dict, Union

import os.path as osp
import pickle
import einops

from utils.geometry import find_connected_faces
# from geometry import find_connected_faces
import pymeshlab as pml
from smplx.lbs import (
    lbs, vertices2landmarks, find_dynamic_lmk_idx_and_bcoords, blend_shapes)

from smplx.vertex_ids import vertex_ids as VERTEX_IDS
from smplx.utils import (
    Struct, to_np, to_tensor, Tensor, Array,
    SMPLOutput,
    SMPLHOutput,
    SMPLXOutput,
    MANOOutput,
    FLAMEOutput,
    find_joint_kin_chain)
from smplx.vertex_joint_selector import VertexJointSelector


def poisson_mesh_reconstruction(points, normals=None):
    # points/normals: [N, 3] np.ndarray

    import open3d as o3d

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    # outlier removal
    pcd, ind = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=10)

    # normals
    if normals is None:
        pcd.estimate_normals()
    else:
        pcd.normals = o3d.utility.Vector3dVector(normals[ind])

    # visualize
    o3d.visualization.draw_geometries([pcd], point_show_normal=False)

    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=9
    )
    vertices_to_remove = densities < np.quantile(densities, 0.1)
    mesh.remove_vertices_by_mask(vertices_to_remove)

    # visualize
    o3d.visualization.draw_geometries([mesh])

    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)

    print(
        f"[INFO] poisson mesh reconstruction: {points.shape} --> {vertices.shape} / {triangles.shape}"
    )

    return vertices, triangles


def decimate_mesh(
    verts, faces, target, backend="pymeshlab", remesh=False, optimalplacement=True
):
    # optimalplacement: default is True, but for flat mesh must turn False to prevent spike artifect.

    _ori_vert_shape = verts.shape
    _ori_face_shape = faces.shape

    if backend == "pyfqmr":
        import pyfqmr

        solver = pyfqmr.Simplify()
        solver.setMesh(verts, faces)
        solver.simplify_mesh(target_count=target, preserve_border=False, verbose=False)
        verts, faces, normals = solver.getMesh()
    else:
        m = pml.Mesh(verts, faces)
        ms = pml.MeshSet()
        ms.add_mesh(m, "mesh")  # will copy!

        # filters
        # ms.meshing_decimation_clustering(threshold=pml.Percentage(1))
        ms.meshing_decimation_quadric_edge_collapse(
            targetfacenum=int(target), optimalplacement=optimalplacement
        )

        if remesh:
            # ms.apply_coord_taubin_smoothing()
            ms.meshing_isotropic_explicit_remeshing(
                iterations=3, targetlen=pml.Percentage(1)
            )

        # extract mesh
        m = ms.current_mesh()
        verts = m.vertex_matrix()
        faces = m.face_matrix()

    print(
        f"[INFO] mesh decimation: {_ori_vert_shape} --> {verts.shape}, {_ori_face_shape} --> {faces.shape}"
    )

    return verts, faces


def clean_mesh(
    verts,
    faces,
    v_pct=1,
    min_f=64,
    min_d=20,
    repair=True,
    remesh=True,
    remesh_size=0.01,
):
    # verts: [N, 3]
    # faces: [N, 3]

    _ori_vert_shape = verts.shape
    _ori_face_shape = faces.shape

    m = pml.Mesh(verts, faces)
    ms = pml.MeshSet()
    ms.add_mesh(m, "mesh")  # will copy!

    # filters
    ms.meshing_remove_unreferenced_vertices()  # verts not refed by any faces

    if v_pct > 0:
        ms.meshing_merge_close_vertices(
            threshold=pml.Percentage(v_pct)
        )  # 1/10000 of bounding box diagonal

    ms.meshing_remove_duplicate_faces()  # faces defined by the same verts
    ms.meshing_remove_null_faces()  # faces with area == 0

    if min_d > 0:
        ms.meshing_remove_connected_component_by_diameter(
            mincomponentdiag=pml.Percentage(min_d)
        )

    if min_f > 0:
        ms.meshing_remove_connected_component_by_face_number(mincomponentsize=min_f)

    if repair:
        # ms.meshing_remove_t_vertices(method=0, threshold=40, repeat=True)
        ms.meshing_repair_non_manifold_edges(method=0)
        ms.meshing_repair_non_manifold_vertices(vertdispratio=0)

    if remesh:
        # ms.apply_coord_taubin_smoothing()
        ms.meshing_isotropic_explicit_remeshing(
            iterations=3, targetlen=pml.AbsoluteValue(remesh_size)
        )

    # extract mesh
    m = ms.current_mesh()
    verts = m.vertex_matrix()
    faces = m.face_matrix()

    print(
        f"[INFO] mesh cleaning: {_ori_vert_shape} --> {verts.shape}, {_ori_face_shape} --> {faces.shape}"
    )

    return verts, faces


def obj2ply(obj_path,ply_path):
    mesh=trimesh.load(obj_path)
    xyz=mesh.vertices
    rgb=np.zeros_like(xyz)
    storePly(ply_path,xyz, rgb)

def storePly(path, xyz, rgb):
    # Define the dtype for the structured array
    dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
            ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
            ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]
    
    normals = np.zeros_like(xyz)

    elements = np.empty(xyz.shape[0], dtype=dtype)
    attributes = np.concatenate((xyz, normals, rgb), axis=1)
    elements[:] = list(map(tuple, attributes))

    # Create the PlyData object and write to file
    vertex_element = PlyElement.describe(elements, 'vertex')
    ply_data = PlyData([vertex_element])
    ply_data.write(path)

def batch_rodrigues(rot_vecs, epsilon=1e-8, dtype=torch.float32):
  batch_size = rot_vecs.shape[0]
  device = rot_vecs.device

  angle = torch.norm(rot_vecs + 1e-8, dim=1, keepdim=True)
  rot_dir = rot_vecs / angle

  cos = torch.unsqueeze(torch.cos(angle), dim=1)
  sin = torch.unsqueeze(torch.sin(angle), dim=1)

  # Bx1 arrays
  rx, ry, rz = torch.split(rot_dir, 1, dim=1)
  K = torch.zeros((batch_size, 3, 3), dtype=dtype, device=device)

  zeros = torch.zeros((batch_size, 1), dtype=dtype, device=device)
  K = torch.cat([zeros, -rz, ry, rz, zeros, -rx, -ry, rx, zeros], dim=1) \
      .view((batch_size, 3, 3))

  ident = torch.eye(3, dtype=dtype, device=device).unsqueeze(dim=0)
  rot_mat = ident + sin * K + (1 - cos) * torch.bmm(K, K)
  return rot_mat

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

def transform_mat(R: Tensor, t: Tensor) -> Tensor:
    ''' Creates a batch of transformation matrices
        Args:
            - R: Bx3x3 array of a batch of rotation matrices
            - t: Bx3x1 array of a batch of translation vectors
        Returns:
            - T: Bx4x4 Transformation matrix
    '''
    # No padding left or right, only add an extra row
    return torch.cat([F.pad(R, [0, 0, 0, 1]),
                      F.pad(t, [0, 0, 0, 1], value=1)], dim=2)


def batch_rigid_transform(
    rot_mats: Tensor,
    joints: Tensor,
    parents: Tensor,
    dtype=torch.float32
) -> Tensor:
    """
    Applies a batch of rigid transformations to the joints

    Parameters
    ----------
    rot_mats : torch.tensor BxNx3x3
        Tensor of rotation matrices
    joints : torch.tensor BxNx3
        Locations of joints
    parents : torch.tensor BxN
        The kinematic tree of each object
    dtype : torch.dtype, optional:
        The data type of the created tensors, the default is torch.float32

    Returns
    -------
    posed_joints : torch.tensor BxNx3
        The locations of the joints after applying the pose rotations
    rel_transforms : torch.tensor BxNx4x4
        The relative (with respect to the root joint) rigid transformations
        for all the joints
    """

    joints = torch.unsqueeze(joints, dim=-1)

    rel_joints = joints.clone()
    rel_joints[:, 1:] -= joints[:, parents[1:]]

    transforms_mat = transform_mat(
        rot_mats.reshape(-1, 3, 3),
        rel_joints.reshape(-1, 3, 1)).reshape(-1, joints.shape[1], 4, 4)

    transform_chain = [transforms_mat[:, 0]]
    for i in range(1, parents.shape[0]):
        # Subtract the joint location at the rest pose
        # No need for rotation, since it's identity when at rest
        curr_res = torch.matmul(transform_chain[parents[i]],
                                transforms_mat[:, i])
        transform_chain.append(curr_res)

    transforms = torch.stack(transform_chain, dim=1)

    # The last column of the transformations contains the posed joints
    posed_joints = transforms[:, :, :3, 3]

    joints_homogen = F.pad(joints, [0, 0, 0, 1])

    rel_transforms = transforms - F.pad(
        torch.matmul(transforms, joints_homogen), [3, 0, 0, 0, 0, 0, 0, 0])

    return posed_joints, rel_transforms


class VertexNormals(nn.Module):
    def __init__(self, normalize=True):
        super().__init__()
        self.normalize = normalize

    def forward(self, vertices, faces):
        v = vertices
        f = faces

        triangles = gather(v, f, 1, 2, 2)

        # Compute face normals
        v0, v1, v2 = torch.unbind(triangles, dim=-2)
        e0 = v1 - v0
        e1 = v2 - v1
        e2 = v0 - v2
        face_normals = torch.linalg.cross(e0, e1) + torch.linalg.cross(e1, e2) + torch.linalg.cross(e2, e0)  # F x 3
        
        vn = unsorted_segment_sum(face_normals, f, 1, 2, 2)

        vn = nn.functional.normalize(vn, dim=-1)
        return vn

class FaceNormals(nn.Module):
    """
    torch Module that computes face normals for a batch of meshes
    """

    def __init__(self, normalize=True):
        """
        :param normalize: Whether to normalize the face normals
        """

        super().__init__()
        self.normalize = normalize

    def forward(self, vertices, faces):
        """

        :param vertices: FloatTensor of shape (batch_size, num_vertices, 3)
        :param faces: LongTensor of shape (batch_size, num_faces, 3)
        :return: face_normals: FloatTensor of shape (batch_size, num_faces, 3)
        """
        v = vertices
        f = faces

        if v.shape[0] > 1 and f.shape[0] == 1:
            f = f.repeat(v.shape[0], 1, 1)

        v_repeat = einops.repeat(v, 'b m n -> b m k n', k=f.shape[-1])
        f_repeat = einops.repeat(f, 'b m n -> b m n k', k=v.shape[-1])
        triangles = torch.gather(v_repeat, 1, f_repeat)

        # Compute face normals
        v0, v1, v2 = torch.unbind(triangles, dim=-2)
        e1 = v0 - v1
        e2 = v2 - v1
        face_normals = torch.linalg.cross(e2, e1)

        if self.normalize:
            face_normals = F.normalize(face_normals, dim=-1)

        return face_normals



class SMPLModel(nn.Module):
  def __init__(self, device=None, model_path='/data3/pbb/gaussian_avatar/assets/smpl/SMPL_NEUTRAL.pkl',clothed_area='assets/clothes_area.npy'):
    
    super(SMPLModel, self).__init__()
    with open(model_path, 'rb') as f:
      # params = pickle.load(f)
      params = pickle.load(f, encoding='latin1')
    self.J_regressor = torch.from_numpy(
      np.array(params['J_regressor'].todense())
    ).type(torch.float32)
    self.weights = torch.from_numpy(params['weights']).type(torch.float32)
    self.posedirs = torch.from_numpy(params['posedirs']).type(torch.float32)

    self.v_template = torch.from_numpy(params['v_template']).type(torch.float32)
    # breakpoint()
    self.shapedirs = torch.from_numpy(np.array(params['shapedirs'])).type(torch.float32)
    
    self.shapedirs = self.shapedirs[:,:,:10]
   
    self.kintree_table = params['kintree_table']
    parents = to_tensor(to_np(params['kintree_table'][0])).long()
    parents[0] = -1
    self.register_buffer('parents', parents)
    self.faces = params['f'].astype(np.int64)
    self.device = device if device is not None else torch.device('cpu')
    self.connected_faces = find_connected_faces(torch.from_numpy(self.faces))
    
    self.ori_faces = self.faces.copy()
    self.ori_connected_faces = find_connected_faces(torch.from_numpy(self.ori_faces))
    self.ori_edge = self.get_edge_list()
    self.clothes_area=np.load('assets/clothes_area.npy').tolist()
    self.verts=self.v_template.clone()
    for name in ['J_regressor', 'weights', 'posedirs', 'v_template', 'shapedirs']:
      _tensor = getattr(self, name)
      setattr(self, name, _tensor.to(device))

    self.modified=False
    self.ori_v_template=self.v_template.clone()

    self.ori_shapedirs=self.shapedirs.clone()
    self.ori_posedirs=self.posedirs.clone()
    self.ori_weights=self.weights.clone()

 

  @staticmethod
  def rodrigues(r):
    """
    Rodrigues' rotation formula that turns axis-angle tensor into rotation
    matrix in a batch-ed manner.

    Parameter:
    ----------
    r: Axis-angle rotation tensor of shape [batch_size, 1, 3].

    Return:
    -------
    Rotation matrix of shape [batch_size, 3, 3].

    """
    #r = r.to(self.device)
    eps = r.clone().normal_(std=1e-8)
    theta = torch.norm(r + eps, dim=(1, 2), keepdim=True)  # dim cannot be tuple
    theta_dim = theta.shape[0]
    r_hat = r / theta
    cos = torch.cos(theta)
    z_stick = torch.zeros(theta_dim, dtype=torch.float32).to(r.device)
    m = torch.stack(
      (z_stick, -r_hat[:, 0, 2], r_hat[:, 0, 1], r_hat[:, 0, 2], z_stick,
       -r_hat[:, 0, 0], -r_hat[:, 0, 1], r_hat[:, 0, 0], z_stick), dim=1)
    m = torch.reshape(m, (-1, 3, 3))
    i_cube = (torch.eye(3, dtype=torch.float32).unsqueeze(dim=0) \
             + torch.zeros((theta_dim, 3, 3), dtype=torch.float32)).to(r.device)
    A = r_hat.permute(0, 2, 1)
    dot = torch.matmul(A, r_hat)
    R = cos * i_cube + (1 - cos) * dot + torch.sin(theta) * m
    return R

  @staticmethod
  def with_zeros(x):
    """
    Append a [0, 0, 0, 1] tensor to a [3, 4] tensor.

    Parameter:
    ---------
    x: Tensor to be appended.

    Return:
    ------
    Tensor after appending of shape [4,4]

    """
    ones = torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=torch.float32).to(x.device)
    ret = torch.cat((x, ones), dim=0)
    return ret

  @staticmethod
  def pack(x):
    """
    Append zero tensors of shape [4, 3] to a batch of [4, 1] shape tensor.

    Parameter:
    ----------
    x: A tensor of shape [batch_size, 4, 1]

    Return:
    ------
    A tensor of shape [batch_size, 4, 4] after appending.

    """
    zeros43 = torch.zeros((x.shape[0], 4, 3), dtype=torch.float32).to(x.device)
    ret = torch.cat((zeros43, x), dim=2)
    return ret

  def write_obj(self, verts, file_name):
    with open(file_name, 'w') as fp:
      for v in verts:
        fp.write('v %f %f %f\n' % (v[0], v[1], v[2]))

      for f in self.faces + 1:
        fp.write('f %d %d %d\n' % (f[0], f[1], f[2]))

  def get_template_v(self,betas,trans=0):
    v_shaped = torch.tensordot(self.shapedirs, betas, dims=([2], [0])) + self.v_template
    return v_shaped

  def get_edge_list(self):
    faces=torch.from_numpy(self.faces.copy()).cuda().unsqueeze(0)
 
    edges_list = [faces[..., 0:2],
                  faces[..., 1:3],
                  torch.stack([faces[..., 2], faces[..., 0]], dim=-1)]
    edges = torch.cat(edges_list, dim=1)

    # those edges are sometimes duplicated (within the mesh) and sometimes
    # single (at the mesh boundary).
    # sort & pack edges as single tf.int64
    receivers = edges.min(dim=-1)[0]
    senders = edges.max(dim=-1)[0]


    packed_edges = torch.stack([senders, receivers], dim=-1)
    unique_edges = torch.unique(packed_edges, dim=1)

    sortvals = unique_edges[..., 0] * 10000 + unique_edges[..., 1]
    sort_idx = torch.sort(sortvals, dim=1).indices[0]
    unique_edges = unique_edges[:, sort_idx]
    # senders, receivers = torch.unbind(unique_edges, dim=-1)

  
    # all_senders = torch.cat([senders, receivers], dim=0)
    # all_receivers = torch.cat([receivers, senders], dim=0)

    # edges = torch.cat([all_senders.unsqueeze(0), all_receivers.unsqueeze(0)], dim=0)
    return unique_edges.squeeze(0)

  def get_template_normal(self,betas=None,trans=0):
    Normaler=VertexNormals()
    if betas!=None:
      v_shaped = torch.tensordot(self.shapedirs, betas, dims=([2], [0])) + self.v_template
    else:
      v_shaped=self.v_template
    v_normal=Normaler(v_shaped.unsqueeze(0),torch.from_numpy(self.faces.astype(np.int64)).cuda().unsqueeze(0))
   
    # mesh=om.TriMesh(v_shaped.cpu().numpy(),self.faces)
    # mesh.request_vertex_normals()
    # normals=torch.from_numpy(mesh.vertex_normals()).to(self.device)
    # normals=nn.functional.normalize(normals,dim=1)
    return v_normal[0]

  def get_vertex_normal(self,vertex,simple=False):
    Normaler=VertexNormals()
    if simple:
      v_normal= Normaler(vertex.unsqueeze(0),torch.from_numpy(self.ori_faces.astype(np.int64)).cuda().unsqueeze(0))
    else:
      v_normal= Normaler(vertex.unsqueeze(0),torch.from_numpy(self.faces.astype(np.int64)).cuda().unsqueeze(0))
    # mesh=om.TriMesh(v_shaped.cpu().numpy(),self.faces)
    # mesh.request_vertex_normals()
    # normals=torch.from_numpy(mesh.vertex_normals()).to(self.device)
    # normals=nn.functional.normalize(normals,dim=1)
    return v_normal[0]


  def update_connected_faces(self):
    self.connected_faces = find_connected_faces(torch.from_numpy(self.faces))


  def forward(self, betas, pose, trans, simplify=False):
    """
          Construct a compute graph that takes in parameters and outputs a tensor as
          model vertices. Face indices are also returned as a numpy ndarray.

          Prameters:
          ---------
          pose: Also known as 'theta', a [24,3] tensor indicating child joint rotation
          relative to parent joint. For root joint it's global orientation.
          Represented in a axis-angle format.

          betas: Parameter for model shape. A tensor of shape [10] as coefficients of
          PCA components. Only 10 components were released by SMPL author.

          trans: Global translation tensor of shape [3].

          Return:
          ------
          A tensor for vertices, and a numpy ndarray as face indices.

    """
    id_to_col = {self.kintree_table[1, i]: i
                 for i in range(self.kintree_table.shape[1])}
    parent = {
      i: id_to_col[self.kintree_table[0, i]]
      for i in range(1, self.kintree_table.shape[1])
    }
    v_shaped = torch.tensordot(self.shapedirs, betas, dims=([2], [0])) + self.v_template
    J = torch.matmul(self.J_regressor, v_shaped[:6890])
    R_cube_big = self.rodrigues(pose.view(-1, 1, 3))

    if simplify:
      v_posed = v_shaped
    else:
      R_cube = R_cube_big[1:]
      I_cube = (torch.eye(3, dtype=torch.float32).unsqueeze(dim=0) + \
        torch.zeros((R_cube.shape[0], 3, 3), dtype=torch.float32)).to(self.device)
      lrotmin = torch.reshape(R_cube - I_cube, (-1, 1)).squeeze()
      v_posed = v_shaped + torch.tensordot(self.posedirs, lrotmin, dims=([2], [0]))

    results = []
    results.append(
      self.with_zeros(torch.cat((R_cube_big[0], torch.reshape(J[0, :], (3, 1))), dim=1))
    )
    for i in range(1, self.kintree_table.shape[1]):
      results.append(
        torch.matmul(
          results[parent[i]],
          self.with_zeros(
            torch.cat(
              (R_cube_big[i], torch.reshape(J[i, :] - J[parent[i], :], (3, 1))),
              dim=1
            )
          )
        )
      )

    stacked = torch.stack(results, dim=0)
    results = stacked - \
      self.pack(
        torch.matmul(
          stacked,
          torch.reshape(
            torch.cat((J, torch.zeros((24, 1), dtype=torch.float32).to(self.device)), dim=1),
            (24, 4, 1)
          )
        )
      )
    T = torch.tensordot(self.weights, results, dims=([1], [0]))
    rest_shape_h = torch.cat(
      (v_posed, torch.ones((v_posed.shape[0], 1), dtype=torch.float32).to(self.device)), dim=1
    )
    v = torch.matmul(T, torch.reshape(rest_shape_h, (-1, 4, 1)))
    v = torch.reshape(v, (-1, 4))[:, :3]
    result = v + torch.reshape(trans, (1, 3))
    rots=results

    return result,rots
  

  def get_joints_rots(self, betas, pose, body_position=None,correct_Rs = None):
    
    batch_size = max(betas.shape[0], pose.shape[0])

    device, dtype = betas.device, betas.dtype

    # Add shape contribution


    if self.modified:
        v_shaped = self.ori_v_template + blend_shapes(betas, self.ori_shapedirs)
    else:
        shapedirs = self.shapedirs
        v_shaped = self.v_template + blend_shapes(betas, shapedirs)

    # Get the joints
    # NxJx3 array
    J =torch.einsum('bik,ji->bjk', [v_shaped, self.J_regressor])

    # 3. Add pose blend shapes
    # N x J x 3 x 3
    ident = torch.eye(3, dtype=dtype, device=device)
    
    rot_mats = batch_rodrigues(pose.view(-1, 3)).view(
        [batch_size, -1, 3, 3])

    pose_feature = (rot_mats[:, 1:, :, :] - ident).view([batch_size, -1])
    
   
    J_transformed, A = batch_rigid_transform(rot_mats, J, self.parents, dtype=dtype)

    return A, pose_feature

  def get_joints_rots_old(self, betas, pose, body_position=None,correct_Rs = None):
    """,
          Construct a compute graph that takes in parameters and outputs a tensor as
          model vertices. Face indices are also returned as a numpy ndarray.

          Prameters:
          ---------
          pose: Also known as 'theta', a [24,3] tensor indicating child joint rotation
          relative to parent joint. For root joint it's global orientation.
          Represented in a axis-angle format.

          betas: Parameter for model shape. A tensor of shape [10] as coefficients of
          PCA components. Only 10 components were released by SMPL author.

          trans: Global translation tensor of shape [3].

          Return:
          ------
          A tensor for vertices, and a numpy ndarray as face indices.
    """
    id_to_col = {self.kintree_table[1, i]: i
                 for i in range(self.kintree_table.shape[1])}
    parent = {
      i: id_to_col[self.kintree_table[0, i]]
      for i in range(1, self.kintree_table.shape[1])
    }
    if body_position==None:
      v_shaped = torch.tensordot(self.shapedirs, betas, dims=([2], [0])) + self.v_template
      J = torch.matmul(self.J_regressor, v_shaped[:6890])
    else:
      # breakpoint()
      J=torch.matmul(self.densify_J_regressor, body_position)
    R_cube_big = self.rodrigues(pose.view(-1, 1, 3)) #[24,3,3]

    if correct_Rs is not None:
      rot_mats_no_root = R_cube_big[1:]
      rot_mats_no_root = torch.matmul(rot_mats_no_root, correct_Rs) #[23,3, 3]
      R_cube_big = torch.cat([R_cube_big[0:1], rot_mats_no_root], dim=0)



    results = []
    results.append(
      self.with_zeros(torch.cat((R_cube_big[0], torch.reshape(J[0, :], (3, 1))), dim=1))
    )
    # results.append(
    #   self.with_zeros(torch.cat((torch.eye(3).to(self.device), torch.reshape(J[0, :], (3, 1))), dim=1))
    # )
    for i in range(1, self.kintree_table.shape[1]):
      results.append(
        torch.matmul(
          results[parent[i]],
          self.with_zeros(
            torch.cat(
              (R_cube_big[i], torch.reshape(J[i, :] - J[parent[i], :], (3, 1))),
              dim=1
            )
          )
        )
      )

    stacked = torch.stack(results, dim=0)
    results = stacked - \
      self.pack(
        torch.matmul(
          stacked,
          torch.reshape(
            torch.cat((J, torch.zeros((24, 1), dtype=torch.float32).to(self.device)), dim=1),
            (24, 4, 1)
          )
        )
      )


    return results,R_cube_big

  def densify(self,iter=1):
    if iter>0:
      self.densify_J_regressor=self.J_regressor.clone() #[24,N_pts]
      for times in range(iter):
        # new_faces=[]
        # for f in self.faces:

        #   v0,v1,v2=f[0],f[1],f[2]
          
        #   #get property of vn
        #   v_n=(self.v_template.shape[0])
        #   pos_vn=(self.v_template[v0]+self.v_template[v1]+self.v_template[v2])/3
        #   verts_vn=(self.verts[v0]+self.verts[v1]+self.verts[v2])/3
        #   weight_vn=(self.weights[v0]+self.weights[v1]+self.weights[v2])/3
        #   shapedirs_vn=(self.shapedirs[v0]+self.shapedirs[v1]+self.shapedirs[v2])/3
        #   posedirs_vn=(self.posedirs[v0]+self.posedirs[v1]+self.posedirs[v2])/3
          


        #   J_regressor_vn=(self.densify_J_regressor[:,v0]+self.densify_J_regressor[:,v1]+self.densify_J_regressor[:,v2])/3
        #   self.v_template =torch.cat((self.v_template,pos_vn.unsqueeze(0)),0)
        #   self.verts =torch.cat((self.verts,verts_vn.unsqueeze(0)),0)
        #   self.weights=torch.cat((self.weights,weight_vn.unsqueeze(0)),0)
        #   self.shapedirs=torch.cat((self.shapedirs,shapedirs_vn.unsqueeze(0)),0)
        #   self.posedirs = torch.cat((self.posedirs,posedirs_vn.unsqueeze(0)),0)
        #   self.densify_J_regressor=torch.cat((self.densify_J_regressor,J_regressor_vn.unsqueeze(1)),1)

        #   new_faces.append([v0,v1,v_n])
        #   new_faces.append([v1,v2,v_n])
        #   new_faces.append([v2,v0,v_n])
        #   if (v0 in self.clothes_area) or (v1 in self.clothes_area) or (v2 in self.clothes_area):
        #     self.clothes_area.append(v_n)
        body_faces=torch.from_numpy(self.faces).to(self.v_template.device)
        v0,v1,v2 = body_faces[:,0],body_faces[:,1],body_faces[:,2] #[F]
        v_n = torch.arange(self.v_template.shape[0],self.v_template.shape[0] + body_faces.shape[0]).long().to(self.v_template.device) #[F]
        pos_vn=(self.v_template[v0]+self.v_template[v1]+self.v_template[v2])/3 #[F,3]
        verts_vn=(self.verts[v0]+self.verts[v1]+self.verts[v2])/3
        weight_vn=(self.weights[v0]+self.weights[v1]+self.weights[v2])/3 #[F,24]
        shapedirs_vn=(self.shapedirs[v0]+self.shapedirs[v1]+self.shapedirs[v2])/3
        posedirs_vn=(self.posedirs[v0]+self.posedirs[v1]+self.posedirs[v2])/3
        J_regressor_vn=(self.densify_J_regressor[:,v0]+self.densify_J_regressor[:,v1]+self.densify_J_regressor[:,v2])/3

        self.v_template =torch.cat((self.v_template,pos_vn),dim=0)
        self.verts =torch.cat((self.verts,verts_vn),0)
        self.weights=torch.cat((self.weights,weight_vn),dim=0)
        self.shapedirs=torch.cat((self.shapedirs,shapedirs_vn),dim=0)
        self.posedirs = torch.cat((self.posedirs,posedirs_vn),dim=0)
        self.densify_J_regressor=torch.cat((self.densify_J_regressor,J_regressor_vn),1)


        new_faces1=torch.cat([v0.unsqueeze(-1),v1.unsqueeze(-1),v_n.unsqueeze(-1)],dim=-1) #[F,3]
        new_faces2=torch.cat([v1.unsqueeze(-1),v2.unsqueeze(-1),v_n.unsqueeze(-1)],dim=-1) #[F,3]
        new_faces3=torch.cat([v2.unsqueeze(-1),v0.unsqueeze(-1),v_n.unsqueeze(-1)],dim=-1) #[F,3]
        new_faces = torch.cat([new_faces1.unsqueeze(1),new_faces2.unsqueeze(1),new_faces3.unsqueeze(1)],dim=1) #[F,3,3]
        body_faces=new_faces.reshape(-1,3)
        self.faces=body_faces.cpu().numpy().astype(np.int64)
    
      self.connected_faces = find_connected_faces(torch.from_numpy(self.faces))
    # breakpoint()

class SMPL(nn.Module):

    NUM_JOINTS = 23
    NUM_BODY_JOINTS = 23
    SHAPE_SPACE_DIM = 300

    def __init__(
        self, model_path: str,
	kid_template_path: str = '',
        data_struct: Optional[Struct] = None,
        create_betas: bool = True,
        betas: Optional[Tensor] = None,
        num_betas: int = 10,
        create_global_orient: bool = True,
        global_orient: Optional[Tensor] = None,
        create_body_pose: bool = True,
        body_pose: Optional[Tensor] = None,
        create_transl: bool = True,
        transl: Optional[Tensor] = None,
        dtype=torch.float32,
        batch_size: int = 1,
        joint_mapper=None,
        gender: str = 'neutral',
        age: str = 'adult',
        vertex_ids: Dict[str, int] = None,
        v_template: Optional[Union[Tensor, Array]] = None,
        **kwargs
    ) -> None:
        ''' SMPL model constructor

            Parameters
            ----------
            model_path: str
                The path to the folder or to the file where the model
                parameters are stored
            data_struct: Strct
                A struct object. If given, then the parameters of the model are
                read from the object. Otherwise, the model tries to read the
                parameters from the given `model_path`. (default = None)
            create_global_orient: bool, optional
                Flag for creating a member variable for the global orientation
                of the body. (default = True)
            global_orient: torch.tensor, optional, Bx3
                The default value for the global orientation variable.
                (default = None)
            create_body_pose: bool, optional
                Flag for creating a member variable for the pose of the body.
                (default = True)
            body_pose: torch.tensor, optional, Bx(Body Joints * 3)
                The default value for the body pose variable.
                (default = None)
            num_betas: int, optional
                Number of shape components to use
                (default = 10).
            create_betas: bool, optional
                Flag for creating a member variable for the shape space
                (default = True).
            betas: torch.tensor, optional, Bx10
                The default value for the shape member variable.
                (default = None)
            create_transl: bool, optional
                Flag for creating a member variable for the translation
                of the body. (default = True)
            transl: torch.tensor, optional, Bx3
                The default value for the transl variable.
                (default = None)
            dtype: torch.dtype, optional
                The data type for the created variables
            batch_size: int, optional
                The batch size used for creating the member variables
            joint_mapper: object, optional
                An object that re-maps the joints. Useful if one wants to
                re-order the SMPL joints to some other convention (e.g. MSCOCO)
                (default = None)
            gender: str, optional
                Which gender to load
            vertex_ids: dict, optional
                A dictionary containing the indices of the extra vertices that
                will be selected
        '''

        self.gender = gender
        self.age = age
        self.modified = False
        if data_struct is None:
            if osp.isdir(model_path):
                model_fn = 'SMPL_{}.{ext}'.format(gender.upper(), ext='pkl')
                smpl_path = os.path.join(model_path, model_fn)
            else:
                smpl_path = model_path
            assert osp.exists(smpl_path), 'Path {} does not exist!'.format(
                smpl_path)

            with open(smpl_path, 'rb') as smpl_file:
                data_struct = Struct(**pickle.load(smpl_file,
                                                   encoding='latin1'))

        super(SMPL, self).__init__()
        self.batch_size = batch_size
        shapedirs = data_struct.shapedirs
        if (shapedirs.shape[-1] < self.SHAPE_SPACE_DIM):
            print(f'WARNING: You are using a {self.name()} model, with only'
                  ' 10 shape coefficients.')
            num_betas = min(num_betas, 10)
        else:
            num_betas = min(num_betas, self.SHAPE_SPACE_DIM)



        self._num_betas = num_betas
        shapedirs = shapedirs[:, :, :num_betas]
        # The shape components
        self.register_buffer(
            'shapedirs',
            to_tensor(to_np(shapedirs), dtype=dtype))

        if vertex_ids is None:
            # SMPL and SMPL-H share the same topology, so any extra joints can
            # be drawn from the same place
            vertex_ids = VERTEX_IDS['smplh']

        self.dtype = dtype

        self.joint_mapper = joint_mapper

        self.vertex_joint_selector = VertexJointSelector(
            vertex_ids=vertex_ids, **kwargs)

        self.faces = data_struct.f
        self.register_buffer('faces_tensor',
                             to_tensor(to_np(self.faces, dtype=np.int64),
                                       dtype=torch.long))

        if create_betas:
            if betas is None:
                default_betas = torch.zeros(
                    [batch_size, self.num_betas], dtype=dtype)
            else:
                if torch.is_tensor(betas):
                    default_betas = betas.clone().detach()
                else:
                    default_betas = torch.tensor(betas, dtype=dtype)

            self.register_parameter(
                'betas', nn.Parameter(default_betas, requires_grad=True))

        # The tensor that contains the global rotation of the model
        # It is separated from the pose of the joints in case we wish to
        # optimize only over one of them
        if create_global_orient:
            if global_orient is None:
                default_global_orient = torch.zeros(
                    [batch_size, 3], dtype=dtype)
            else:
                if torch.is_tensor(global_orient):
                    default_global_orient = global_orient.clone().detach()
                else:
                    default_global_orient = torch.tensor(
                        global_orient, dtype=dtype)

            global_orient = nn.Parameter(default_global_orient,
                                         requires_grad=True)
            self.register_parameter('global_orient', global_orient)

        if create_body_pose:
            if body_pose is None:
                default_body_pose = torch.zeros(
                    [batch_size, self.NUM_BODY_JOINTS * 3], dtype=dtype)
            else:
                if torch.is_tensor(body_pose):
                    default_body_pose = body_pose.clone().detach()
                else:
                    default_body_pose = torch.tensor(body_pose,
                                                     dtype=dtype)
            self.register_parameter(
                'body_pose',
                nn.Parameter(default_body_pose, requires_grad=True))

        if create_transl:
            if transl is None:
                default_transl = torch.zeros([batch_size, 3],
                                             dtype=dtype,
                                             requires_grad=True)
            else:
                default_transl = torch.tensor(transl, dtype=dtype)
            self.register_parameter(
                'transl', nn.Parameter(default_transl, requires_grad=True))

        if v_template is None:
            v_template = data_struct.v_template
        if not torch.is_tensor(v_template):
            v_template = to_tensor(to_np(v_template), dtype=dtype)
        # The vertices of the template model
        self.register_buffer('v_template', v_template)
      
        j_regressor = to_tensor(to_np(
            data_struct.J_regressor), dtype=dtype)
        self.register_buffer('J_regressor', j_regressor)

        # Pose blend shape basis: 6890 x 3 x 207, reshaped to 6890*3 x 207
        num_pose_basis = data_struct.posedirs.shape[-1]
        # 207 x 20670
        posedirs = np.reshape(data_struct.posedirs, [-1, num_pose_basis]).T
        self.register_buffer('posedirs',
                             to_tensor(to_np(posedirs), dtype=dtype))
        # breakpoint()
        self.posedirs=self.posedirs.reshape(-1,3,486)
        # indices of parents for each joints
   
        parents = to_tensor(to_np(data_struct.kintree_table[0])).long()
        parents[0] = -1
        self.register_buffer('parents', parents)

        weights = to_tensor(to_np(data_struct.weights), dtype=dtype)
        self.register_buffer('weights', weights)
        self.faces =self.faces.astype(np.int64)
        self.connected_faces=find_connected_faces(torch.from_numpy(self.faces))
        self.ori_v_template=self.v_template.clone()
        self.ori_faces=self.faces.copy()
        self.ori_shapedirs=self.shapedirs.clone()
        self.ori_posedirs=self.posedirs.clone()
        self.ori_weights=self.weights.clone()

    @property
    def num_betas(self):
        return self._num_betas

    @property
    def num_expression_coeffs(self):
        return 0

    def create_mean_pose(self, data_struct) -> Tensor:
        pass

    def name(self) -> str:
        return 'SMPL'

    @torch.no_grad()
    def reset_params(self, **params_dict) -> None:
        for param_name, param in self.named_parameters():
            if param_name in params_dict:
                param[:] = torch.tensor(params_dict[param_name])
            else:
                param.fill_(0)

    def get_num_verts(self) -> int:
        return self.v_template.shape[0]

    def get_num_faces(self) -> int:
        return self.faces.shape[0]

    def extra_repr(self) -> str:
        msg = [
            f'Gender: {self.gender.upper()}',
            f'Number of joints: {self.J_regressor.shape[0]}',
            f'Betas: {self.num_betas}',
        ]
        return '\n'.join(msg)

    def forward_shape(
        self,
        betas: Optional[Tensor] = None,
    ) -> SMPLOutput:
        betas = betas if betas is not None else self.betas
        v_shaped = self.v_template + blend_shapes(betas, self.shapedirs)
        return SMPLOutput(vertices=v_shaped, betas=betas, v_shaped=v_shaped)

    def forward(
        self,
        betas: Optional[Tensor] = None,
        body_pose: Optional[Tensor] = None,
        global_orient: Optional[Tensor] = None,
        transl: Optional[Tensor] = None,
        return_verts=True,
        return_full_pose: bool = False,
        pose2rot: bool = True,
        **kwargs
    ) -> SMPLOutput:
        ''' Forward pass for the SMPL model

            Parameters
            ----------
            global_orient: torch.tensor, optional, shape Bx3
                If given, ignore the member variable and use it as the global
                rotation of the body. Useful if someone wishes to predicts this
                with an external model. (default=None)
            betas: torch.tensor, optional, shape BxN_b
                If given, ignore the member variable `betas` and use it
                instead. For example, it can used if shape parameters
                `betas` are predicted from some external model.
                (default=None)
            body_pose: torch.tensor, optional, shape Bx(J*3)
                If given, ignore the member variable `body_pose` and use it
                instead. For example, it can used if someone predicts the
                pose of the body joints are predicted from some external model.
                It should be a tensor that contains joint rotations in
                axis-angle format. (default=None)
            transl: torch.tensor, optional, shape Bx3
                If given, ignore the member variable `transl` and use it
                instead. For example, it can used if the translation
                `transl` is predicted from some external model.
                (default=None)
            return_verts: bool, optional
                Return the vertices. (default=True)
            return_full_pose: bool, optional
                Returns the full axis-angle pose vector (default=False)

            Returns
            -------
        '''
        # If no shape and pose parameters are passed along, then use the
        # ones from the module
        global_orient = (global_orient if global_orient is not None else
                         self.global_orient)
        body_pose = body_pose if body_pose is not None else self.body_pose
        betas = betas if betas is not None else self.betas

        apply_trans = transl is not None or hasattr(self, 'transl')
        if transl is None and hasattr(self, 'transl'):
            transl = self.transl

        full_pose = torch.cat([global_orient, body_pose], dim=1)

        batch_size = max(betas.shape[0], global_orient.shape[0],
                         body_pose.shape[0])

        if betas.shape[0] != batch_size:
            num_repeats = int(batch_size / betas.shape[0])
            betas = betas.expand(num_repeats, -1)

        vertices, joints = lbs(betas, full_pose, self.v_template,
                               self.shapedirs, self.posedirs,
                               self.J_regressor, self.parents,
                               self.lbs_weights, pose2rot=pose2rot,ori_v=self.ori_v)

        joints = self.vertex_joint_selector(vertices, joints)
        # Map the joints to the current dataset
        if self.joint_mapper is not None:
            joints = self.joint_mapper(joints)

        if apply_trans:
            joints += transl.unsqueeze(dim=1)
            vertices += transl.unsqueeze(dim=1)
        
        output = SMPLOutput(vertices=vertices if return_verts else None,
                            global_orient=global_orient,
                            body_pose=body_pose,
                            joints=joints,
                            betas=betas,
                            full_pose=full_pose if return_full_pose else None)

        return output


class SMPLH(SMPL):

    # The hand joints are replaced by MANO
    NUM_BODY_JOINTS = SMPL.NUM_JOINTS - 2
    NUM_HAND_JOINTS = 15
    NUM_JOINTS = NUM_BODY_JOINTS + 2 * NUM_HAND_JOINTS

    def __init__(
        self, model_path,
        kid_template_path: str = '',
        data_struct: Optional[Struct] = None,
        create_left_hand_pose: bool = True,
        left_hand_pose: Optional[Tensor] = None,
        create_right_hand_pose: bool = True,
        right_hand_pose: Optional[Tensor] = None,
        use_pca: bool = True,
        num_pca_comps: int = 6,
        flat_hand_mean: bool = False,
        batch_size: int = 1,
        gender: str = 'neutral',
        age: str = 'adult',
        dtype=torch.float32,
        vertex_ids=None,
        use_compressed: bool = True,
        ext: str = 'pkl',
        **kwargs
    ) -> None:
        ''' SMPLH model constructor

            Parameters
            ----------
            model_path: str
                The path to the folder or to the file where the model
                parameters are stored
            data_struct: Strct
                A struct object. If given, then the parameters of the model are
                read from the object. Otherwise, the model tries to read the
                parameters from the given `model_path`. (default = None)
            create_left_hand_pose: bool, optional
                Flag for creating a member variable for the pose of the left
                hand. (default = True)
            left_hand_pose: torch.tensor, optional, BxP
                The default value for the left hand pose member variable.
                (default = None)
            create_right_hand_pose: bool, optional
                Flag for creating a member variable for the pose of the right
                hand. (default = True)
            right_hand_pose: torch.tensor, optional, BxP
                The default value for the right hand pose member variable.
                (default = None)
            num_pca_comps: int, optional
                The number of PCA components to use for each hand.
                (default = 6)
            flat_hand_mean: bool, optional
                If False, then the pose of the hand is initialized to False.
            batch_size: int, optional
                The batch size used for creating the member variables
            gender: str, optional
                Which gender to load
            dtype: torch.dtype, optional
                The data type for the created variables
            vertex_ids: dict, optional
                A dictionary containing the indices of the extra vertices that
                will be selected
        '''

        self.num_pca_comps = num_pca_comps
        # If no data structure is passed, then load the data from the given
        # model folder
        if data_struct is None:
            # Load the model
            if osp.isdir(model_path):
                model_fn = 'SMPLH_{}.{ext}'.format(gender.upper(), ext=ext)
                smplh_path = os.path.join(model_path, model_fn)
            else:
                smplh_path = model_path
            assert osp.exists(smplh_path), 'Path {} does not exist!'.format(
                smplh_path)

            if ext == 'pkl':
                with open(smplh_path, 'rb') as smplh_file:
                    model_data = pickle.load(smplh_file, encoding='latin1')
            elif ext == 'npz':
                model_data = np.load(smplh_path, allow_pickle=True)
            else:
                raise ValueError('Unknown extension: {}'.format(ext))
            data_struct = Struct(**model_data)

        if vertex_ids is None:
            vertex_ids = VERTEX_IDS['smplh']

        super(SMPLH, self).__init__(
            model_path=model_path,
            kid_template_path=kid_template_path,
            data_struct=data_struct,
            batch_size=batch_size, vertex_ids=vertex_ids, gender=gender, age=age,
            use_compressed=use_compressed, dtype=dtype, ext=ext, **kwargs)

        self.use_pca = use_pca
        self.num_pca_comps = num_pca_comps
        self.flat_hand_mean = flat_hand_mean

        left_hand_components = data_struct.hands_componentsl[:num_pca_comps]
        right_hand_components = data_struct.hands_componentsr[:num_pca_comps]

        self.np_left_hand_components = left_hand_components
        self.np_right_hand_components = right_hand_components
        if self.use_pca:
            self.register_buffer(
                'left_hand_components',
                torch.tensor(left_hand_components, dtype=dtype))
            self.register_buffer(
                'right_hand_components',
                torch.tensor(right_hand_components, dtype=dtype))

        if self.flat_hand_mean:
            left_hand_mean = np.zeros_like(data_struct.hands_meanl)
        else:
            left_hand_mean = data_struct.hands_meanl

        if self.flat_hand_mean:
            right_hand_mean = np.zeros_like(data_struct.hands_meanr)
        else:
            right_hand_mean = data_struct.hands_meanr

        self.register_buffer('left_hand_mean',
                             to_tensor(left_hand_mean, dtype=self.dtype))
        self.register_buffer('right_hand_mean',
                             to_tensor(right_hand_mean, dtype=self.dtype))

        # Create the buffers for the pose of the left hand
        hand_pose_dim = num_pca_comps if use_pca else 3 * self.NUM_HAND_JOINTS
        if create_left_hand_pose:
            if left_hand_pose is None:
                default_lhand_pose = torch.zeros([batch_size, hand_pose_dim],
                                                 dtype=dtype)
            else:
                default_lhand_pose = torch.tensor(left_hand_pose, dtype=dtype)

            left_hand_pose_param = nn.Parameter(default_lhand_pose,
                                                requires_grad=True)
            self.register_parameter('left_hand_pose',
                                    left_hand_pose_param)

        if create_right_hand_pose:
            if right_hand_pose is None:
                default_rhand_pose = torch.zeros([batch_size, hand_pose_dim],
                                                 dtype=dtype)
            else:
                default_rhand_pose = torch.tensor(right_hand_pose, dtype=dtype)

            right_hand_pose_param = nn.Parameter(default_rhand_pose,
                                                 requires_grad=True)
            self.register_parameter('right_hand_pose',
                                    right_hand_pose_param)

        # Create the buffer for the mean pose.
        pose_mean_tensor = self.create_mean_pose(
            data_struct, flat_hand_mean=flat_hand_mean)
        if not torch.is_tensor(pose_mean_tensor):
            pose_mean_tensor = torch.tensor(pose_mean_tensor, dtype=dtype)
        self.register_buffer('pose_mean', pose_mean_tensor)

    def create_mean_pose(self, data_struct, flat_hand_mean=False):
        # Create the array for the mean pose. If flat_hand is false, then use
        # the mean that is given by the data, rather than the flat open hand
        global_orient_mean = torch.zeros([3], dtype=self.dtype)
        body_pose_mean = torch.zeros([self.NUM_BODY_JOINTS * 3],
                                     dtype=self.dtype)

        pose_mean = torch.cat([global_orient_mean, body_pose_mean,
                               self.left_hand_mean,
                               self.right_hand_mean], dim=0)
        return pose_mean

    def name(self) -> str:
        return 'SMPL+H'

    def extra_repr(self):
        msg = super(SMPLH, self).extra_repr()
        msg = [msg]
        if self.use_pca:
            msg.append(f'Number of PCA components: {self.num_pca_comps}')
        msg.append(f'Flat hand mean: {self.flat_hand_mean}')
        return '\n'.join(msg)

    def forward(
        self,
        betas: Optional[Tensor] = None,
        global_orient: Optional[Tensor] = None,
        body_pose: Optional[Tensor] = None,
        left_hand_pose: Optional[Tensor] = None,
        right_hand_pose: Optional[Tensor] = None,
        transl: Optional[Tensor] = None,
        return_verts: bool = True,
        return_full_pose: bool = False,
        pose2rot: bool = True,
        **kwargs
    ) -> SMPLHOutput:
        '''
        '''

        # If no shape and pose parameters are passed along, then use the
        # ones from the module
        global_orient = (global_orient if global_orient is not None else
                         self.global_orient)
        body_pose = body_pose if body_pose is not None else self.body_pose
        betas = betas if betas is not None else self.betas
        left_hand_pose = (left_hand_pose if left_hand_pose is not None else
                          self.left_hand_pose)
        right_hand_pose = (right_hand_pose if right_hand_pose is not None else
                           self.right_hand_pose)

        apply_trans = transl is not None or hasattr(self, 'transl')
        if transl is None:
            if hasattr(self, 'transl'):
                transl = self.transl

        if self.use_pca:
            left_hand_pose = torch.einsum(
                'bi,ij->bj', [left_hand_pose, self.left_hand_components])
            right_hand_pose = torch.einsum(
                'bi,ij->bj', [right_hand_pose, self.right_hand_components])

        full_pose = torch.cat([global_orient, body_pose,
                               left_hand_pose,
                               right_hand_pose], dim=1)
        full_pose += self.pose_mean

        vertices, joints = lbs(betas, full_pose, self.v_template,
                               self.shapedirs, self.posedirs,
                               self.J_regressor, self.parents,
                               self.lbs_weights, pose2rot=pose2rot)

        # Add any extra joints that might be needed
        joints = self.vertex_joint_selector(vertices, joints)
        if self.joint_mapper is not None:
            joints = self.joint_mapper(joints)

        if apply_trans:
            joints += transl.unsqueeze(dim=1)
            vertices += transl.unsqueeze(dim=1)

        output = SMPLHOutput(vertices=vertices if return_verts else None,
                             joints=joints,
                             betas=betas,
                             global_orient=global_orient,
                             body_pose=body_pose,
                             left_hand_pose=left_hand_pose,
                             right_hand_pose=right_hand_pose,
                             full_pose=full_pose if return_full_pose else None)

        return output


class SMPLX(SMPLH):
    '''
    SMPL-X (SMPL eXpressive) is a unified body model, with shape parameters
    trained jointly for the face, hands and body.
    SMPL-X uses standard vertex based linear blend skinning with learned
    corrective blend shapes, has N=10475 vertices and K=54 joints,
    which includes joints for the neck, jaw, eyeballs and fingers.
    '''

    NUM_BODY_JOINTS = 21
    NUM_HAND_JOINTS = 15
    NUM_FACE_JOINTS = 3
    NUM_JOINTS = NUM_BODY_JOINTS + 2 * NUM_HAND_JOINTS + NUM_FACE_JOINTS
    EXPRESSION_SPACE_DIM = 100
    NECK_IDX = 12

    def __init__(
        self, model_path: str,
	    kid_template_path: str = '',
        num_expression_coeffs: int = 10,
        create_expression: bool = True,
        expression: Optional[Tensor] = None,
        create_jaw_pose: bool = True,
        jaw_pose: Optional[Tensor] = None,
        create_leye_pose: bool = True,
        leye_pose: Optional[Tensor] = None,
        create_reye_pose=True,
        reye_pose: Optional[Tensor] = None,
        use_face_contour: bool = False,
        batch_size: int = 1,
        gender: str = 'neutral',
        age: str = 'adult',
        dtype=torch.float32,
        ext: str = 'npz',
        device = 'cuda',
        **kwargs
    ) -> None:
        ''' SMPLX model constructor

            Parameters
            ----------
            model_path: str
                The path to the folder or to the file where the model
                parameters are stored
            num_expression_coeffs: int, optional
                Number of expression components to use
                (default = 10).
            create_expression: bool, optional
                Flag for creating a member variable for the expression space
                (default = True).
            expression: torch.tensor, optional, Bx10
                The default value for the expression member variable.
                (default = None)
            create_jaw_pose: bool, optional
                Flag for creating a member variable for the jaw pose.
                (default = False)
            jaw_pose: torch.tensor, optional, Bx3
                The default value for the jaw pose variable.
                (default = None)
            create_leye_pose: bool, optional
                Flag for creating a member variable for the left eye pose.
                (default = False)
            leye_pose: torch.tensor, optional, Bx10
                The default value for the left eye pose variable.
                (default = None)
            create_reye_pose: bool, optional
                Flag for creating a member variable for the right eye pose.
                (default = False)
            reye_pose: torch.tensor, optional, Bx10
                The default value for the right eye pose variable.
                (default = None)
            use_face_contour: bool, optional
                Whether to compute the keypoints that form the facial contour
            batch_size: int, optional
                The batch size used for creating the member variables
            gender: str, optional
                Which gender to load
            dtype: torch.dtype
                The data type for the created variables
        '''

        # Load the model
        if osp.isdir(model_path):
            model_fn = 'SMPLX_{}.{ext}'.format(gender.upper(), ext=ext)
            smplx_path = os.path.join(model_path, model_fn)
        else:
            smplx_path = model_path
        assert osp.exists(smplx_path), 'Path {} does not exist!'.format(
            smplx_path)

        if ext == 'pkl':
            with open(smplx_path, 'rb') as smplx_file:
                model_data = pickle.load(smplx_file, encoding='latin1')
        elif ext == 'npz':
            model_data = np.load(smplx_path, allow_pickle=True)
        else:
            raise ValueError('Unknown extension: {}'.format(ext))

        data_struct = Struct(**model_data)

        super(SMPLX, self).__init__(
            model_path=model_path,
            kid_template_path=kid_template_path,
            data_struct=data_struct,
            dtype=dtype,
            batch_size=batch_size,
            vertex_ids=VERTEX_IDS['smplx'],
            gender=gender, age=age, ext=ext,
            **kwargs)

        lmk_faces_idx = data_struct.lmk_faces_idx
        self.register_buffer('lmk_faces_idx',
                             torch.tensor(lmk_faces_idx, dtype=torch.long))
        lmk_bary_coords = data_struct.lmk_bary_coords
        self.register_buffer('lmk_bary_coords',
                             torch.tensor(lmk_bary_coords, dtype=dtype))

        self.use_face_contour = use_face_contour
        if self.use_face_contour:
            dynamic_lmk_faces_idx = data_struct.dynamic_lmk_faces_idx
            dynamic_lmk_faces_idx = torch.tensor(
                dynamic_lmk_faces_idx,
                dtype=torch.long)
            self.register_buffer('dynamic_lmk_faces_idx',
                                 dynamic_lmk_faces_idx)

            dynamic_lmk_bary_coords = data_struct.dynamic_lmk_bary_coords
            dynamic_lmk_bary_coords = torch.tensor(
                dynamic_lmk_bary_coords, dtype=dtype)
            self.register_buffer('dynamic_lmk_bary_coords',
                                 dynamic_lmk_bary_coords)

            neck_kin_chain = find_joint_kin_chain(self.NECK_IDX, self.parents)
            self.register_buffer(
                'neck_kin_chain',
                torch.tensor(neck_kin_chain, dtype=torch.long))

        if create_jaw_pose:
            if jaw_pose is None:
                default_jaw_pose = torch.zeros([batch_size, 3], dtype=dtype)
            else:
                default_jaw_pose = torch.tensor(jaw_pose, dtype=dtype)
            jaw_pose_param = nn.Parameter(default_jaw_pose,
                                          requires_grad=True)
            self.register_parameter('jaw_pose', jaw_pose_param)

        if create_leye_pose:
            if leye_pose is None:
                default_leye_pose = torch.zeros([batch_size, 3], dtype=dtype)
            else:
                default_leye_pose = torch.tensor(leye_pose, dtype=dtype)
            leye_pose_param = nn.Parameter(default_leye_pose,
                                           requires_grad=True)
            self.register_parameter('leye_pose', leye_pose_param)

        if create_reye_pose:
            if reye_pose is None:
                default_reye_pose = torch.zeros([batch_size, 3], dtype=dtype)
            else:
                default_reye_pose = torch.tensor(reye_pose, dtype=dtype)
            reye_pose_param = nn.Parameter(default_reye_pose,
                                           requires_grad=True)
            self.register_parameter('reye_pose', reye_pose_param)

        shapedirs = data_struct.shapedirs
        if len(shapedirs.shape) < 3:
            shapedirs = shapedirs[:, :, None]
        if (shapedirs.shape[-1] < self.SHAPE_SPACE_DIM +
                self.EXPRESSION_SPACE_DIM):
            print(f'WARNING: You are using a {self.name()} model, with only'
                  ' 10 shape and 10 expression coefficients.')
            expr_start_idx = 10
            expr_end_idx = 20
            num_expression_coeffs = min(num_expression_coeffs, 10)
        else:
            expr_start_idx = self.SHAPE_SPACE_DIM
            expr_end_idx = self.SHAPE_SPACE_DIM + num_expression_coeffs
            num_expression_coeffs = min(
                num_expression_coeffs, self.EXPRESSION_SPACE_DIM)

        self._num_expression_coeffs = num_expression_coeffs

        expr_dirs = shapedirs[:, :, expr_start_idx:expr_end_idx]
        self.register_buffer(
            'expr_dirs', to_tensor(to_np(expr_dirs), dtype=dtype))

        if create_expression:
            if expression is None:
                default_expression = torch.zeros(
                    [batch_size, self.num_expression_coeffs], dtype=dtype)
            else:
                default_expression = torch.tensor(expression, dtype=dtype)
            expression_param = nn.Parameter(default_expression,
                                            requires_grad=True)
            self.register_parameter('expression', expression_param)
        self.device = device if device is not None else torch.device('cpu')
        for name in ['J_regressor', 'weights', 'posedirs', 'v_template', 'shapedirs','expr_dirs','pose_mean']:
            _tensor = getattr(self, name)
            setattr(self, name, _tensor.to(self.device))
  
        self.connected_faces = find_connected_faces(torch.from_numpy(self.faces))
        
        self.ori_faces = self.faces.copy()
        self.ori_connected_faces = find_connected_faces(torch.from_numpy(self.ori_faces))
        self.ori_edge = self.get_edge_list()
    def name(self) -> str:
        return 'SMPL-X'

    @property
    def num_expression_coeffs(self):
        return self._num_expression_coeffs

    def create_mean_pose(self, data_struct, flat_hand_mean=False):
        # Create the array for the mean pose. If flat_hand is false, then use
        # the mean that is given by the data, rather than the flat open hand
        global_orient_mean = torch.zeros([3], dtype=self.dtype)
        body_pose_mean = torch.zeros([self.NUM_BODY_JOINTS * 3],
                                     dtype=self.dtype)
        jaw_pose_mean = torch.zeros([3], dtype=self.dtype)
        leye_pose_mean = torch.zeros([3], dtype=self.dtype)
        reye_pose_mean = torch.zeros([3], dtype=self.dtype)

        pose_mean = np.concatenate([global_orient_mean, body_pose_mean,
                                    jaw_pose_mean,
                                    leye_pose_mean, reye_pose_mean,
                                    self.left_hand_mean, self.right_hand_mean],
                                   axis=0)

        return pose_mean

    def extra_repr(self):
        msg = super(SMPLX, self).extra_repr()
        msg = [
            msg,
            f'Number of Expression Coefficients: {self.num_expression_coeffs}'
        ]
        return '\n'.join(msg)

    def forward(
        self,
        betas: Optional[Tensor] = None,
        global_orient: Optional[Tensor] = None,
        body_pose: Optional[Tensor] = None,
        left_hand_pose: Optional[Tensor] = None,
        right_hand_pose: Optional[Tensor] = None,
        transl: Optional[Tensor] = None,
        expression: Optional[Tensor] = None,
        jaw_pose: Optional[Tensor] = None,
        leye_pose: Optional[Tensor] = None,
        reye_pose: Optional[Tensor] = None,
        return_verts: bool = True,
        return_full_pose: bool = False,
        pose2rot: bool = True,
        return_shaped: bool = True,
        **kwargs
    ) -> SMPLXOutput:
        '''
        Forward pass for the SMPLX model

            Parameters
            ----------
            global_orient: torch.tensor, optional, shape Bx3
                If given, ignore the member variable and use it as the global
                rotation of the body. Useful if someone wishes to predicts this
                with an external model. (default=None)
            betas: torch.tensor, optional, shape BxN_b
                If given, ignore the member variable `betas` and use it
                instead. For example, it can used if shape parameters
                `betas` are predicted from some external model.
                (default=None)
            expression: torch.tensor, optional, shape BxN_e
                If given, ignore the member variable `expression` and use it
                instead. For example, it can used if expression parameters
                `expression` are predicted from some external model.
            body_pose: torch.tensor, optional, shape Bx(J*3)
                If given, ignore the member variable `body_pose` and use it
                instead. For example, it can used if someone predicts the
                pose of the body joints are predicted from some external model.
                It should be a tensor that contains joint rotations in
                axis-angle format. (default=None)
            left_hand_pose: torch.tensor, optional, shape BxP
                If given, ignore the member variable `left_hand_pose` and
                use this instead. It should either contain PCA coefficients or
                joint rotations in axis-angle format.
            right_hand_pose: torch.tensor, optional, shape BxP
                If given, ignore the member variable `right_hand_pose` and
                use this instead. It should either contain PCA coefficients or
                joint rotations in axis-angle format.
            jaw_pose: torch.tensor, optional, shape Bx3
                If given, ignore the member variable `jaw_pose` and
                use this instead. It should either joint rotations in
                axis-angle format.
            transl: torch.tensor, optional, shape Bx3
                If given, ignore the member variable `transl` and use it
                instead. For example, it can used if the translation
                `transl` is predicted from some external model.
                (default=None)
            return_verts: bool, optional
                Return the vertices. (default=True)
            return_full_pose: bool, optional
                Returns the full axis-angle pose vector (default=False)

            Returns
            -------
                output: ModelOutput
                A named tuple of type `ModelOutput`
        '''

        # If no shape and pose parameters are passed along, then use the
        # ones from the module
       
        global_orient = (global_orient if global_orient is not None else
                         self.global_orient)
        body_pose = body_pose if body_pose is not None else self.body_pose
        betas = betas if betas is not None else self.betas

        left_hand_pose = (left_hand_pose if left_hand_pose is not None else
                          self.left_hand_pose)
        right_hand_pose = (right_hand_pose if right_hand_pose is not None else
                           self.right_hand_pose)
        jaw_pose = jaw_pose if jaw_pose is not None else self.jaw_pose
        leye_pose = leye_pose if leye_pose is not None else self.leye_pose
        reye_pose = reye_pose if reye_pose is not None else self.reye_pose
        expression = expression if expression is not None else self.expression

        apply_trans = transl is not None or hasattr(self, 'transl')
        if transl is None:
            if hasattr(self, 'transl'):
                transl = self.transl

        if self.use_pca:
        
            left_hand_pose = torch.einsum(
                'bi,ij->bj', [left_hand_pose, self.left_hand_components.to(left_hand_pose.device)])
            right_hand_pose = torch.einsum(
                'bi,ij->bj', [right_hand_pose, self.right_hand_components.to(left_hand_pose.device)])

        full_pose = torch.cat([global_orient.reshape(-1, 1, 3),
                               body_pose.reshape(-1, self.NUM_BODY_JOINTS, 3),
                               jaw_pose.reshape(-1, 1, 3),
                               leye_pose.reshape(-1, 1, 3),
                               reye_pose.reshape(-1, 1, 3),
                               left_hand_pose.reshape(-1, 15, 3),
                               right_hand_pose.reshape(-1, 15, 3)],
                              dim=1).reshape(-1, 165)

        # Add the mean pose of the model. Does not affect the body, only the
        # hands when flat_hand_mean == False
     
        full_pose=full_pose.to(self.pose_mean.device)
        full_pose += self.pose_mean

        batch_size = max(betas.shape[0], global_orient.shape[0],
                         body_pose.shape[0])
        # Concatenate the shape and expression coefficients
        scale = int(batch_size / betas.shape[0])
        if scale > 1:
            betas = betas.expand(scale, -1)
        shape_components = torch.cat([betas, expression], dim=-1)

        shapedirs = torch.cat([self.shapedirs, self.expr_dirs], dim=-1)

        vertices, joints = lbs(shape_components, full_pose, self.v_template,
                               shapedirs, self.posedirs.reshape(486,-1),
                               self.J_regressor, self.parents,
                               self.weights, pose2rot=pose2rot,
                               )

        lmk_faces_idx = self.lmk_faces_idx.unsqueeze(
            dim=0).expand(batch_size, -1).contiguous()
        lmk_bary_coords = self.lmk_bary_coords.unsqueeze(dim=0).repeat(
            self.batch_size, 1, 1)
        if self.use_face_contour:
            lmk_idx_and_bcoords = find_dynamic_lmk_idx_and_bcoords(
                vertices, full_pose, self.dynamic_lmk_faces_idx,
                self.dynamic_lmk_bary_coords,
                self.neck_kin_chain,
                pose2rot=True,
            )
            dyn_lmk_faces_idx, dyn_lmk_bary_coords = lmk_idx_and_bcoords

            lmk_faces_idx = torch.cat([lmk_faces_idx,
                                       dyn_lmk_faces_idx], 1)
            lmk_bary_coords = torch.cat(
                [lmk_bary_coords.expand(batch_size, -1, -1),
                 dyn_lmk_bary_coords], 1)

        landmarks = vertices2landmarks(vertices, self.faces_tensor.to(vertices.device),
                                       lmk_faces_idx.to(vertices.device),
                                       lmk_bary_coords.to(vertices.device))

        # Add any extra joints that might be needed
     
        joints = self.vertex_joint_selector(vertices, joints.to(vertices.device))
        # Add the landmarks to the joints
        joints = torch.cat([joints, landmarks], dim=1)
        # Map the joints to the current dataset

        if self.joint_mapper is not None:
            joints = self.joint_mapper(joints=joints, vertices=vertices)

        if apply_trans:
            joints += transl.unsqueeze(dim=1)
            vertices += transl.unsqueeze(dim=1)

        v_shaped = None
        if return_shaped:
            v_shaped = self.v_template + blend_shapes(betas, self.shapedirs)
        output = SMPLXOutput(vertices=vertices if return_verts else None,
                             joints=joints,
                             betas=betas,
                             expression=expression,
                             global_orient=global_orient,
                             body_pose=body_pose,
                             left_hand_pose=left_hand_pose,
                             right_hand_pose=right_hand_pose,
                             jaw_pose=jaw_pose,
                             v_shaped=v_shaped,
                             full_pose=full_pose if return_full_pose else None)
        return output
    
    def get_vertex_normal(self,vertex):
        Normaler=VertexNormals()

        v_normal= Normaler(vertex.unsqueeze(0),torch.from_numpy(self.faces.astype(np.int64)).cuda().unsqueeze(0))
        # mesh=om.TriMesh(v_shaped.cpu().numpy(),self.faces)
        # mesh.request_vertex_normals()
        # normals=torch.from_numpy(mesh.vertex_normals()).to(self.device)
        # normals=nn.functional.normalize(normals,dim=1)
        return v_normal[0]

    def get_template_normal(self,betas=None,trans=0):
        Normaler=VertexNormals()
        if betas!=None:
            v_shaped = torch.tensordot(self.shapedirs, betas, dims=([2], [0])) + self.v_template
        else:
            v_shaped=self.v_template
        
        v_normal=Normaler(v_shaped.unsqueeze(0),torch.from_numpy(self.faces.astype(np.int64)).cuda().unsqueeze(0))
    
        # mesh=om.TriMesh(v_shaped.cpu().numpy(),self.faces)
        # mesh.request_vertex_normals()
        # normals=torch.from_numpy(mesh.vertex_normals()).to(self.device)
        # normals=nn.functional.normalize(normals,dim=1)
        return v_normal[0]
    
    def get_edge_list(self):
        faces=torch.from_numpy(self.faces.copy()).cuda().unsqueeze(0)
    
        edges_list = [faces[..., 0:2],
                    faces[..., 1:3],
                    torch.stack([faces[..., 2], faces[..., 0]], dim=-1)]
        edges = torch.cat(edges_list, dim=1)

        # those edges are sometimes duplicated (within the mesh) and sometimes
        # single (at the mesh boundary).
        # sort & pack edges as single tf.int64
        receivers = edges.min(dim=-1)[0]
        senders = edges.max(dim=-1)[0]


        packed_edges = torch.stack([senders, receivers], dim=-1)
        unique_edges = torch.unique(packed_edges, dim=1)

        sortvals = unique_edges[..., 0] * 10000 + unique_edges[..., 1]
        sort_idx = torch.sort(sortvals, dim=1).indices[0]
        unique_edges = unique_edges[:, sort_idx]
        # senders, receivers = torch.unbind(unique_edges, dim=-1)

    
        # all_senders = torch.cat([senders, receivers], dim=0)
        # all_receivers = torch.cat([receivers, senders], dim=0)

        # edges = torch.cat([all_senders.unsqueeze(0), all_receivers.unsqueeze(0)], dim=0)
        return unique_edges.squeeze(0)



    def get_joints_rots(self, betas, pose, body_position=None,correct_Rs = None):
    
        batch_size = max(betas.shape[0], pose.shape[0])
        device, dtype = betas.device, betas.dtype
    
        # Add shape contribution
        shapedirs = torch.cat([self.shapedirs, self.expr_dirs], dim=-1)
        v_shaped = self.v_template + blend_shapes(betas, shapedirs)
 
        # Get the joints
        # NxJx3 array
        J =torch.einsum('bik,ji->bjk', [v_shaped, self.J_regressor])

        # 3. Add pose blend shapes
        # N x J x 3 x 3
        ident = torch.eye(3, dtype=dtype, device=device)
      
        rot_mats = batch_rodrigues(pose.view(-1, 3)).view(
            [batch_size, -1, 3, 3])

        pose_feature = (rot_mats[:, 1:, :, :] - ident).view([batch_size, -1])
     
       
        J_transformed, A = batch_rigid_transform(rot_mats, J, self.parents, dtype=dtype)

        return A, pose_feature

    def densify(self,iter=1):
      if iter>0:
        
        self.densify_J_regressor=self.J_regressor.clone() #[24,N_pts]
        for times in range(iter):
    
          body_faces=torch.from_numpy(self.faces).to(self.v_template.device)
      
          v0,v1,v2 = body_faces[:,0],body_faces[:,1],body_faces[:,2] #[F]
          v_n = torch.arange(self.v_template.shape[0],self.v_template.shape[0] + body_faces.shape[0]).long().to(self.v_template.device) #[F]
          pos_vn=(self.v_template[v0]+self.v_template[v1]+self.v_template[v2])/3 #[F,3]
          verts_vn=(self.verts[v0]+self.verts[v1]+self.verts[v2])/3
          weight_vn=(self.weights[v0]+self.weights[v1]+self.weights[v2])/3 #[F,24]
          shapedirs_vn=(self.shapedirs[v0]+self.shapedirs[v1]+self.shapedirs[v2])/3
         
          posedirs_vn=(self.posedirs[v0]+self.posedirs[v1]+self.posedirs[v2])/3
          J_regressor_vn=(self.densify_J_regressor[:,v0]+self.densify_J_regressor[:,v1]+self.densify_J_regressor[:,v2])/3
          
          self.v_template =torch.cat((self.v_template,pos_vn),dim=0)
          self.verts =torch.cat((self.verts,verts_vn),0)
          self.weights=torch.cat((self.weights,weight_vn),dim=0)
          self.shapedirs=torch.cat((self.shapedirs,shapedirs_vn),dim=0)
          self.posedirs = torch.cat((self.posedirs,posedirs_vn),dim=0)
          self.densify_J_regressor=torch.cat((self.densify_J_regressor,J_regressor_vn),1)


          new_faces1=torch.cat([v0.unsqueeze(-1),v1.unsqueeze(-1),v_n.unsqueeze(-1)],dim=-1) #[F,3]
          new_faces2=torch.cat([v1.unsqueeze(-1),v2.unsqueeze(-1),v_n.unsqueeze(-1)],dim=-1) #[F,3]
          new_faces3=torch.cat([v2.unsqueeze(-1),v0.unsqueeze(-1),v_n.unsqueeze(-1)],dim=-1) #[F,3]
          new_faces = torch.cat([new_faces1.unsqueeze(1),new_faces2.unsqueeze(1),new_faces3.unsqueeze(1)],dim=1) #[F,3,3]
          body_faces=new_faces.reshape(-1,3)
          self.faces=body_faces.cpu().numpy().astype(np.int64)
      
        self.connected_faces = find_connected_faces(torch.from_numpy(self.faces))


def test_gpu(gpu_id=[0]):
  if len(gpu_id) > 0 and torch.cuda.is_available():
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id[0])
    device = torch.device('cuda')
  else:
    device = torch.device('cpu')
  print(device)

  pose_size = 72
  beta_size = 10
  smpl_para_path='/data3/pbb/Human/Data/zju_mocap/ZJU313/new_params/1.npy'
  para=np.load(smpl_para_path,allow_pickle=True).item()

  pose=torch.from_numpy(para["poses"][0]).type(torch.float32).to(device)#.resize(24,3)

  betas=torch.from_numpy(para["shapes"][0]).type(torch.float32).to(device)

  Rh=para['Rh']
  Rh=torch.tensor(Rh).float().to(device)
  Th=para['Th']
  Th=torch.tensor(Th).float().to(device)
  # print(Rh.shape)
  rot = batch_rodrigues(Rh)
  transl = Th.unsqueeze(1)

  trans = torch.from_numpy(np.zeros(3)).type(torch.float32).to(device)


  model = SMPLModel(device=device)
  
  # result,rots = model(betas, pose, trans)
  
  # result=result.unsqueeze(dim=0).float()
  # result = torch.matmul(result, rot.transpose(1, 2))+transl
  # result=result[0]
  # model.write_obj(result, 'debug/before.obj')
  results,R_cube_big=model.get_joints_rots( betas, pose)
  
  model.densify()

  results_densify,R_cube_big_densify=model.get_joints_rots( betas, pose)

  model.write_obj(result, 'debug/after.obj')


def test_beta(smpl_path,gpu_id=[0]):
  if len(gpu_id) > 0 and torch.cuda.is_available():
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id[0])
    device = torch.device('cuda')
  else:
    device = torch.device('cpu')
  print(device)
  model=SMPLModel(device=device)
  smpl_betas_path='data3/pbb/Human/Data/ustc/ustc_zjt/new_params/1.npy'
  para=np.load(smpl_path,allow_pickle=True).item()
  smpl_betas=torch.from_numpy(para["shapes"][0]).type(torch.float32).to(device)
  print(smpl_betas)
  v1=model.get_template_v(smpl_betas)
  mesh1=trimesh.Trimesh(v1.cpu().numpy(),model.faces)
  mesh1.export('./mesh1.obj')
  smpl_betas[0]-=5
  # smpl_betas[5]-=5
  normal=model.get_template_normal(smpl_betas)
  v2=v1-normal*0.025
  mesh2=model.inner_mesh(inner_length=0.025)
  mesh2.export('./mesh2.obj')
  # v3=model.v_template
  # mesh3=trimesh.Trimesh(v3.cpu().numpy(),model.faces)
  # mesh3.export('./template.obj')

def test_smplx(smplx_path):
    smplx_model = SMPLX(smplx_path)
    smpl_path = '/data3/pbb/PICA/Data/actorshq/Actor03/Sequence1/smplx/000475.json'
    import json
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

          para = json.load(open(smpl_para_path, 'r'))[0]
          # print(smpl_para_path)
          para["poses"]=torch.tensor(para["poses"]).type(torch.float32) #[1,87]
          para["shapes"]=torch.tensor(para["shapes"]).type(torch.float32) #[1,10]
  
          para['Rh']=torch.tensor(para['Rh']).float()#[1,3]
          para['Th']=torch.tensor(para['Th']).float()#[1,3]
          para['expression']=torch.tensor(para['expression']).float()
          para=convert_to_standard_smpl(para)
          # breakpoint()
          self.body_pose=para["body_pose"] #[1,66]
          self.betas=para["betas"] #[1,10]
          self.left_hand_pose=para["left_hand_pose"]
          self.right_hand_pose=para["right_hand_pose"]
          self.expression=para["expression"]
          self.global_orient=para['global_orient']#[1,3]
          self.transl=para['transl']#[1,3]
          self.reye_pose=para["reye_pose"]
          self.jaw_pose=para["jaw_pose"]
          self.leye_pose=para["leye_pose"]
    smplx_p=SMPLX_para(smpl_path)
    smplx_output=smplx_model(smplx_p.betas.cuda(),smplx_p.global_orient.cuda(),smplx_p.body_pose.cuda(),smplx_p.left_hand_pose.cuda(),smplx_p.right_hand_pose.cuda(),smplx_p.transl.cuda(),smplx_p.expression.cuda(),torch.zeros_like(smplx_p.jaw_pose).cuda(),smplx_p.leye_pose.cuda(),smplx_p.reye_pose.cuda())
    from pytorch3d import io as pt3dio
    pt3dio.save_obj('./assets/figures/03/0475/smplx_f.obj', smplx_output['vertices'][0], torch.from_numpy(smplx_model.faces.astype(np.int32)))
   
    # smplx_model.densify()
    # breakpoint()


if __name__ == "__main__":

    # test_gpu([1])
    # smpl_path='/data3/pbb/Human/Data/ustc/ustc_zjt/new_params/1.npy'
    # test_beta(smpl_path)
    
    smplx_path = 'assets/smplx/SMPLX_FEMALE.npz'
    test_smplx(smplx_path)
    # obj_path='/data3/pbb/Human/Data/zju_mocap/ZJU313/new_smpl/0.obj'
    # ply_path='/data3/pbb/gaussian_avatar/assets/0.ply'
    # obj2ply(obj_path,ply_path)