import numpy as np
import torch
import os.path as osp
import copy
from pytorch3d.io import load_obj
# import smplx  # 确保已安装 smplx 库
from .smplx_exavatar import SMPLX
from pytorch3d.ops import knn_points


def write_pc(path_mesh, v, vn=None, f=None):
    assert v.ndim == 2 and v.shape[1] == 3
    with open(path_mesh, 'w') as fp:
        fp.write(('v {:f} {:f} {:f}\n' * v.shape[0]).format(*v.reshape(-1)))
        if vn is not None:
            fp.write(('vn {:f} {:f} {:f}\n' * vn.shape[0]).format(*vn.reshape(-1)))
        if f is not None:
            fp.write(('f {:d} {:d} {:d}\n' * f.shape[0]).format(*f.reshape(-1) + 1))
    print("save mesh to:", path_mesh)


class SMPLX_Deformer(object):
    def __init__(self, model_path, gender):
        # 参数维度
        self.shape_param_dim = 100
        self.expr_param_dim = 50
        self.model_path = model_path
        # 初始化 SMPLX 层的参数
        self.layer_arg = {
            'create_global_orient': False,
            'create_body_pose': False,
            'create_left_hand_pose': False,
            'create_right_hand_pose': False,
            'create_jaw_pose': False,
            'create_leye_pose': False,
            'create_reye_pose': False,
            'create_betas': False,
            'create_expression': False,
            'create_transl': False
        }
        
        # 创建 SMPLX 模型
        # print("smplx:", smplx)
        # exit()
        self.k = 4
        self.layer = SMPLX(
            model_path=model_path,
            model_type='smplx',
            gender=gender,
            num_betas=self.shape_param_dim,
            num_expression_coeffs=self.expr_param_dim,
            use_pca=False,
            use_face_contour=True,
            **self.layer_arg
        ).to('cuda')

        self.lbs_weights = self.layer.lbs_weights
        
        # 加载面部顶点索引
        self.face_vertex_idx = np.load(
            osp.join(model_path, 'SMPL-X__FLAME_vertex_ids.npy')
        )
        
        # 使用 FLAME 表情
        # self.layer = self.get_expr_from_flame(self.layer)
        
        # 顶点数和面信息
        self.vertex_num = 10475
        self.face = self.layer.faces.astype(np.int64)
        
        # 加载翻转对应关系
        self.flip_corr = np.load(
            osp.join(model_path, 'smplx_flip_correspondences.npz')
        )
        
        # 加载 UV 信息
        self.vertex_uv, self.face_uv = self.load_uv_info()
        
        # 定义关节
        self.joint = {
            'num': 55,
            'name': (
                'Pelvis', 'L_Hip', 'R_Hip', 'Spine_1', 'L_Knee', 'R_Knee', 'Spine_2',
                'L_Ankle', 'R_Ankle', 'Spine_3', 'L_Foot', 'R_Foot', 'Neck',
                'L_Collar', 'R_Collar', 'Head', 'L_Shoulder', 'R_Shoulder',
                'L_Elbow', 'R_Elbow', 'L_Wrist', 'R_Wrist', 
                'Jaw', 'L_Eye', 'R_Eye',
                'L_Index_1', 'L_Index_2', 'L_Index_3', 'L_Middle_1', 'L_Middle_2',
                'L_Middle_3', 'L_Pinky_1', 'L_Pinky_2', 'L_Pinky_3', 'L_Ring_1',
                'L_Ring_2', 'L_Ring_3', 'L_Thumb_1', 'L_Thumb_2', 'L_Thumb_3',
                'R_Index_1', 'R_Index_2', 'R_Index_3', 'R_Middle_1', 'R_Middle_2',
                'R_Middle_3', 'R_Pinky_1', 'R_Pinky_2', 'R_Pinky_3', 'R_Ring_1',
                'R_Ring_2', 'R_Ring_3', 'R_Thumb_1', 'R_Thumb_2', 'R_Thumb_3'
            )
        }
        
        self.joint['root_idx'] = self.joint['name'].index('Pelvis')
        self.joint['part_idx'] = {
            'body': range(
                self.joint['name'].index('Pelvis'),
                self.joint['name'].index('R_Wrist') + 1
            ),
            'face': range(
                self.joint['name'].index('Jaw'),
                self.joint['name'].index('R_Eye') + 1
            ),
            'lhand': range(
                self.joint['name'].index('L_Index_1'),
                self.joint['name'].index('L_Thumb_3') + 1
            ),
            'rhand': range(
                self.joint['name'].index('R_Index_1'),
                self.joint['name'].index('R_Thumb_3') + 1
            )
        }
        
        # 定义关键点
        self.kpt = {
            'num': 135,
            'name': (
                'Pelvis', 'L_Hip', 'R_Hip', 'L_Knee', 'R_Knee', 'L_Ankle', 'R_Ankle',
                'Neck', 'L_Shoulder', 'R_Shoulder', 'L_Elbow', 'R_Elbow', 'L_Wrist',
                'R_Wrist', 'L_Big_toe', 'L_Small_toe', 'L_Heel', 'R_Big_toe',
                'R_Small_toe', 'R_Heel', 'L_Ear', 'R_Ear', 'L_Eye', 'R_Eye', 'Nose',
                'L_Thumb_1', 'L_Thumb_2', 'L_Thumb_3', 'L_Thumb_4', 'L_Index_1',
                'L_Index_2', 'L_Index_3', 'L_Index_4', 'L_Middle_1', 'L_Middle_2',
                'L_Middle_3', 'L_Middle_4', 'L_Ring_1', 'L_Ring_2', 'L_Ring_3',
                'L_Ring_4', 'L_Pinky_1', 'L_Pinky_2', 'L_Pinky_3', 'L_Pinky_4',
                'R_Thumb_1', 'R_Thumb_2', 'R_Thumb_3', 'R_Thumb_4', 'R_Index_1',
                'R_Index_2', 'R_Index_3', 'R_Index_4', 'R_Middle_1', 'R_Middle_2',
                'R_Middle_3', 'R_Middle_4', 'R_Ring_1', 'R_Ring_2', 'R_Ring_3',
                'R_Ring_4', 'R_Pinky_1', 'R_Pinky_2', 'R_Pinky_3', 'R_Pinky_4',
                'Head', 'Jaw', *['Face_' + str(i) for i in range(1, 69)]
            ),
            'idx': (
                0,1,2,4,5,7,8,12,16,17,18,19,20,21,60,61,62,63,64,65,59,58,57,56,55,
                37,38,39,66,25,26,27,67,28,29,30,68,34,35,36,69,31,32,33,70,
                52,53,54,71,40,41,42,72,43,44,45,73,49,50,51,74,46,47,48,75,
                15,22,
                76,77,78,79,80,81,82,83,84,85,
                86,87,88,89,
                90,91,92,93,94,
                95,96,97,98,99,100,101,102,103,104,105,106,
                107,
                108,109,110,111,112,
                113,
                114,115,116,117,118,
                119,
                120,121,122,
                123,
                124,125,126,
                127,128,129,130,131,132,133,134,135,136,137,138,139,140,141,142,143
            )
        }
        
        self.kpt['root_idx'] = self.kpt['name'].index('Pelvis')
        self.kpt['part_idx'] = {
            'body': range(
                self.kpt['name'].index('Pelvis'),
                self.kpt['name'].index('Nose') + 1
            ),
            'lhand': range(
                self.kpt['name'].index('L_Thumb_1'),
                self.kpt['name'].index('L_Pinky_4') + 1
            ),
            'rhand': range(
                self.kpt['name'].index('R_Thumb_1'),
                self.kpt['name'].index('R_Pinky_4') + 1
            ),
            'face': [
                self.kpt['name'].index('Neck'),
                self.kpt['name'].index('Head'),
                self.kpt['name'].index('Jaw'),
                self.kpt['name'].index('L_Eye'),
                self.kpt['name'].index('R_Eye')
            ] + list(range(
                self.kpt['name'].index('Face_1'),
                self.kpt['name'].index('Face_68') + 1
            )) + [
                self.kpt['name'].index('L_Ear'),
                self.kpt['name'].index('R_Ear')
            ]
        }

    def initialize(self, betas, pose=None, save_path=None):
        """
        使用SMPLX输入与输出，将模型初始化到参考姿态（如T-Pose）。
        
        参数：
        - betas: [batch_size, num_betas] 身形参数张量
        - pose: 一个可选的字典，用于覆盖默认的姿态参数，包括 
                'global_orient', 'body_pose', 'jaw_pose', 'leye_pose', 'reye_pose', 'left_hand_pose', 'right_hand_pose', 'expression'
                如果为 None，则使用默认T-Pose设定。
        - save_path: 如果提供路径，则将初始化后的网格保存到指定路径（需要自行实现保存函数或使用pytorch3d.io.save_obj）
        """
        batch_size = betas.shape[0]

        # 定义默认姿态参数（T-Pose）
        # global_orient: [batch_size,3]
        global_orient = torch.zeros(batch_size, 3)
        # body_pose: [batch_size,63], 21个关节，每关节3维轴角
        body_pose_t = torch.zeros(batch_size, 63)
        # 在此例中，对body_pose稍作调整，模拟T-Pose的手臂微旋转，可根据需求修改或去掉
        body_pose_t[:, 2] = torch.pi / 36
        body_pose_t[:, 5] = -torch.pi / 36
        
        body_pose_t[:, 50] = torch.pi / 4
        body_pose_t[:, 47] = -torch.pi / 4

        jaw_pose = torch.zeros(batch_size, 3)
        leye_pose = torch.zeros(batch_size, 3)
        reye_pose = torch.zeros(batch_size, 3)
        left_hand_pose = torch.zeros(batch_size, 45)  # 左手15关节，每关节3维
        right_hand_pose = torch.zeros(batch_size, 45) # 右手15关节，每关节3维
        expression = torch.zeros(batch_size, self.expr_param_dim)
        transl = torch.zeros(batch_size, 3) # 平移设为0

        # 如果用户提供了pose字典，则用其覆盖默认值
        if pose is not None:
            if 'global_orient' in pose:
                global_orient = pose['global_orient']
            if 'body_pose' in pose:
                body_pose_t = pose['body_pose']
            if 'jaw_pose' in pose:
                jaw_pose = pose['jaw_pose']
            if 'leye_pose' in pose:
                leye_pose = pose['leye_pose']
            if 'reye_pose' in pose:
                reye_pose = pose['reye_pose']
            if 'left_hand_pose' in pose:
                left_hand_pose = pose['left_hand_pose']
            if 'right_hand_pose' in pose:
                right_hand_pose = pose['right_hand_pose']
            if 'expression' in pose:
                expression = pose['expression']
        
        # 将所有张量移动到模型所在的设备上
        betas = betas.cuda()
        global_orient = global_orient.cuda()
        body_pose_t = body_pose_t.cuda()
        jaw_pose = jaw_pose.cuda()
        leye_pose = leye_pose.cuda()
        reye_pose = reye_pose.cuda()
        left_hand_pose = left_hand_pose.cuda()
        right_hand_pose = right_hand_pose.cuda()
        expression = expression.cuda()
        transl = transl.cuda()

        # 前向计算，获取SMPLX输出
        # print("init betas:", betas.shape)
        # print("init global_orient:", global_orient.shape)
        # print("init body_pose_t:", body_pose_t.shape)
        # print("init jaw_pose:", jaw_pose.shape)
        # print("init leye_pose:", leye_pose.shape)
        # print("init reye_pose:", reye_pose.shape)
        # print("init left_hand_pose:", left_hand_pose.shape)
        # print("init right_hand_pose:", right_hand_pose.shape)
        # print("init expression:", expression.shape)
        # print("init transl:", transl.shape) 

        output, A = self.layer(
            betas=betas,
            global_orient=global_orient,
            body_pose=body_pose_t,
            jaw_pose=jaw_pose,
            leye_pose=leye_pose,
            reye_pose=reye_pose,
            left_hand_pose=left_hand_pose,
            right_hand_pose=right_hand_pose,
            expression=expression,
            transl=transl
        )

        # 存储顶点和面信息
        self.vs_template = output.vertices
        self.f = self.layer.faces_tensor
        self.vertices = self.vs_template.float()
        self.init_A = A

        # 如果需要保存网格文件，请自行实现write_pc或使用save_obj
        # 例如使用pytorch3d.io.save_obj:
        # from pytorch3d.io import save_obj
        print("self.f:", self.f.shape)
        if save_path is not None:
            write_pc(save_path, self.vs_template[0], f=self.f)

    def get_expr_from_flame(self, smplx_layer):
        flame_layer = smplx.create(
            model_path=self.model_path,
            model_type='flame',
            gender='neutral',
            num_betas=self.shape_param_dim,
            num_expression_coeffs=self.expr_param_dim
        ).to('cuda')
        
        # 将 FLAME 表情方向赋值给 SMPLX 的面部顶点
        smplx_layer.expression[:, self.face_vertex_idx, :] = flame_layer.expression
        return smplx_layer

    def get_face_offset(self, face_offset):
        """
        将面部偏移量应用到模型的面部顶点上
        """
        batch_size = face_offset.shape[0]
        face_offset_pad = torch.zeros((batch_size, self.vertex_num, 3)).float().cuda()
        face_offset_pad[:, self.face_vertex_idx, :] = face_offset
        return face_offset_pad

    def get_joint_offset(self, joint_offset):
        """
        对关节偏移量进行处理，排除根关节和髋关节
        """
        weight = torch.ones((1, self.joint['num'], 1)).float().cuda()
        weight[:, self.joint['root_idx'], :] = 0
        weight[:, self.joint['name'].index('R_Hip'), :] = 0
        weight[:, self.joint['name'].index('L_Hip'), :] = 0
        joint_offset = joint_offset * weight
        return joint_offset

    def get_locator_offset(self, locator_offset):
        """
        仅对髋关节应用偏移量
        """
        weight = torch.zeros((1, self.joint['num'], 1)).float().cuda()
        weight[:, self.joint['name'].index('R_Hip'), :] = 1
        weight[:, self.joint['name'].index('L_Hip'), :] = 1
        locator_offset = locator_offset * weight
        return locator_offset

    def load_uv_info(self):
        """
        加载 UV 信息
        """
        verts, faces, aux = load_obj(
            osp.join(self.model_path,  'smplx_uv', 'smplx_uv.obj')
        )
        vertex_uv = aux.verts_uvs.numpy().astype(np.float32)  # (V, 2)
        face_uv = faces.textures_idx.numpy().astype(np.int64)  # (F, 3). 0-based
        return vertex_uv, face_uv

    def get_smplx_coord(
        self,
        smplx_param,
        cam_param=None,
        use_pose=True,
        use_expr=True,
        use_face_offset=True,
        use_joint_offset=True,
        use_locator_offset=True,
        root_rel=False
    ):
        """
        根据输入参数获取 SMPLX 模型的顶点坐标
        """
        # 深拷贝 SMPLX 层并移动到 GPU
        self.smplx_layer = copy.deepcopy(self.layer).cuda()
        
        batch_size = smplx_param['root_pose'].shape[0]
        
        # 处理姿态参数
        if use_pose:
            root_pose = smplx_param['root_pose']
            body_pose = smplx_param['body_pose']
            jaw_pose = smplx_param['jaw_pose']
            leye_pose = smplx_param['leye_pose']
            reye_pose = smplx_param['reye_pose']
            lhand_pose = smplx_param['lhand_pose']
            rhand_pose = smplx_param['rhand_pose']
        else:
            root_pose = torch.zeros_like(smplx_param['root_pose'])
            body_pose = torch.zeros_like(smplx_param['body_pose'])
            jaw_pose = torch.zeros_like(smplx_param['jaw_pose'])
            leye_pose = torch.zeros_like(smplx_param['leye_pose'])
            reye_pose = torch.zeros_like(smplx_param['reye_pose'])
            lhand_pose = torch.zeros_like(smplx_param['lhand_pose'])
            rhand_pose = torch.zeros_like(smplx_param['rhand_pose'])
        
        # 处理表情参数
        if use_expr:
            expr = smplx_param['expr']
        else:
            expr = torch.zeros_like(smplx_param['expr'])
        
        # 处理面部偏移量
        if use_face_offset:
            face_offset = self.get_face_offset(smplx_param['face_offset'])
        else:
            face_offset = None
        
        # 处理关节偏移量
        if use_joint_offset:
            joint_offset = self.get_joint_offset(smplx_param['joint_offset'])
        else:
            joint_offset = None
        
        # 处理定位器偏移量
        if use_locator_offset:
            locator_offset = self.get_locator_offset(smplx_param['locator_offset'])
        else:
            locator_offset = None
        
        # 生成模型输出
        output = self.smplx_layer(
            global_orient=root_pose,
            body_pose=body_pose,
            jaw_pose=jaw_pose.detach(),
            leye_pose=leye_pose.detach(),
            reye_pose=reye_pose.detach(),
            left_hand_pose=lhand_pose,
            right_hand_pose=rhand_pose,
            expression=expr.detach(),
            betas=smplx_param['shape'],
            face_offset=face_offset,
            joint_offset=joint_offset,
            locator_offset=locator_offset
        )

        return output
        
        # # 获取相机中心的3D坐标
        # mesh_cam = output.vertices  # (batch_size, V, 3)
        # kpt_cam = output.joints[:, self.kpt['idx'], :]  # (batch_size, 135, 3)
        # root_cam = kpt_cam[:, self.kpt['root_idx'], :]  # (batch_size, 3)
        
        # # 平移顶点和关键点
        # mesh_cam = mesh_cam - root_cam[:, None, :] + smplx_param['trans'][:, None, :]
        # kpt_cam = kpt_cam - root_cam[:, None, :] + smplx_param['trans'][:, None, :]
        
        # # 2D 投影
        # if cam_param is not None:
        #     x = kpt_cam[:, :, 0] / kpt_cam[:, :, 2] * cam_param['focal'][:, None, 0] + cam_param['princpt'][:, None, 0]
        #     y = kpt_cam[:, :, 1] / kpt_cam[:, :, 2] * cam_param['focal'][:, None, 1] + cam_param['princpt'][:, None, 1]
        #     kpt_proj = torch.stack((x, y), dim=2)  # (batch_size, 135, 2)
        
        # # 根相对坐标
        # if root_rel:
        #     mesh_cam = mesh_cam - smplx_param['trans'][:, None, :]
        #     kpt_cam = kpt_cam - smplx_param['trans'][:, None, :]
        
        # # 返回结果
        # if cam_param is not None:
        #     return mesh_cam, kpt_cam, root_cam, kpt_proj
        # else:
        #     return mesh_cam, kpt_cam, root_cam

   

    def interpolate_weights(self, pts):
        """
        对任意拓扑的点使用KNN查找顶点邻居，并根据距离对LBS权重插值。
        返回 w_pts: [B,P,J]
        """
        B, P, _ = pts.shape
        # KNN查找最近邻顶点
        dist_sq, idx, _ = knn_points(pts, self.vs_template.expand(B, -1, -1), K=self.k) # idx: [B,P,K]
        dist = torch.sqrt(dist_sq + 1e-9)
        w_distance = 1.0 / (dist + 1e-9)  # [B,P,K]
        w_distance = w_distance / w_distance.sum(dim=2, keepdim=True) # [B,P,K]
        w_distance = w_distance.unsqueeze(-1) # [B,P,K,1]

        # 扩展lbs_weights到batch维度: [B,V,J]
        lbs_w_expanded = self.lbs_weights.unsqueeze(0).expand(B, -1, -1) # [B,V,J]
        J = lbs_w_expanded.shape[2]

        # 将 (P,K) 合并为一个维度，方便gather操作
        PK = P * self.k
        idx_flat = idx.reshape(B, PK)  # [B,P*K]

        # gather需要的index与input维度数相同，input是3维[B,V,J]，index也必须是3维。
        # 当前idx_flat是[B, P*K]，是2维，需要扩展为3维。
        # gather沿dim=1操作，dim=0是B维，dim=1是V维。保持J维不变。
        # idx需与input在除dim=1外的维度匹配。
        # input: [B,V,J]
        # index: [B,P*K] (2D) -> 需unsqueeze在最后加1维表示与J维对齐前的一致性
        idx_flat = idx_flat.unsqueeze(-1).expand(B, PK, J) # [B,P*K,J]

        # 在dim=1上gather，相当于用idx_flat替换V维度，输出形状与index相同，即[B,P*K,J]
        w_neighbors = torch.gather(lbs_w_expanded, 1, idx_flat) # [B,P*K,J]

        # 将 [B,P*K,J] reshape 回 [B,P,K,J]
        w_neighbors = w_neighbors.reshape(B, P, self.k, J) # [B,P,K,J]

        # 跟w_distance相乘并对K聚合
        # w_distance: [B,P,K,1]
        # w_neighbors: [B,P,K,J]
        w_pts = (w_neighbors * w_distance).sum(dim=2) # [B,P,J]

        return w_pts

    def apply_lbs_inverse(self, pts, init_A, w_pts, Inverse=True):
        """
        将pts从init_A对应的姿态逆回到canonical空间（近似方法）。
        pts: [B,P,3], init_A: [B,J,4,4], w_pts: [B,P,J]
        
        原理：
        p_init = Σ_j w_{p,j} init_A_j p_canonical
        希望 p_canonical = (Σ_j w_{p,j} init_A_j)^{-1} p_init
        
        对于每个点p：
        M_p = Σ_j w_{p,j} init_A_j
        p_canonical = M_p^{-1} p_init
        需要注意的是 M_p 并不一定是刚体变换，可能需要正交化。
        """
        device = pts.device
        B, P, _ = pts.shape
        ones = torch.ones(B, P, 1, device=device)
        pts_h = torch.cat([pts, ones], dim=2) # [B,P,4]

        # 将init_A加权平均得到 M_p
        # init_A: [B,J,4,4], w_pts: [B,P,J]
        # 对每个点加权：
        # M_p = Σ_j w_{p,j} init_A_j
        # 先将w_pts [B,P,J] -> [B,P,J,1,1]以便对A加权
        w_pts_mat = w_pts.unsqueeze(-1).unsqueeze(-1) # [B,P,J,1,1]
        A_expanded = init_A.unsqueeze(2) # [B,J,1,4,4]
        A_expanded = A_expanded.expand(B, -1, P, -1, -1) # [B,J,P,4,4]
        A_expanded = A_expanded.permute(0,2,1,3,4) # [B,P,J,4,4]

        # 加权和
        M_p = (A_expanded * w_pts_mat).sum(dim=2) # [B,P,4,4]

        # 对M_p求逆
        if Inverse==True:
            M_p_inv = torch.inverse(M_p) # [B,P,4,4]
        else:
            M_p_inv = M_p

        pts_h = pts_h.unsqueeze(-1) # [B,P,4,1]
        pts_canonical_h = torch.matmul(M_p_inv, pts_h) # [B,P,4,1]

        pts_canonical = pts_canonical_h[..., :3, 0]  

        return pts_canonical


 

    def lbs_forward_inverse(self, pts):
        pts = pts.cuda()
        w_pts = self.interpolate_weights(pts) # [B,P,J] 
        pts_canonical = self.apply_lbs_inverse(pts, self.init_A, w_pts)

        return pts_canonical



    def lbs_forward(self, pts, smplx_param, idx):
        """
        使用给定的smplx_param参数（包含root_pose, body_pose, jaw_pose, ...，以及face_offset, joint_offset, locator_offset）
        将任意拓扑的点云pts从canonical变形到指定姿态。

        参数：
        - pts: [B,P,3] canonical空间下的点
        - smplx_param: 包含SMPLX所有参数的字典
        - joint_info: 包含joint相关信息的字典（如 joint['name'], joint['num'], root_idx等）

        返回：
        - pts_posed: [B,P,3] 变形后点云
        """
        # device = self.device
        B, P, _ = pts.shape
        pts = pts.cuda()

       
        shape = smplx_param['shape']
        face_offset = smplx_param['face_offset']
        joint_offset = smplx_param['joint_offset']
        locator_offset = smplx_param['locator_offset']

      
        trans = smplx_param['trans'][idx].reshape(1, 3)
        rhand_pose = smplx_param['rhand_pose'][idx].reshape(1, 45)
        jaw_pose = smplx_param['jaw_pose'][idx].reshape(1, 3)
        expr = smplx_param['expr'][idx].reshape(1, self.expr_param_dim)
        body_pose = smplx_param['body_pose'][idx].reshape(1, 63)
        root_pose = smplx_param['root_pose'][idx].reshape(1, 3)
        lhand_pose = smplx_param['lhand_pose'][idx].reshape(1, 45)
        leye_pose = smplx_param['leye_pose'][idx].reshape(1, 3)
        reye_pose = smplx_param['reye_pose'][idx].reshape(1, 3)

        # face_offset = self.get_face_offset(face_offset)
        # joint_offset = self.get_joint_offset(joint_info)
        # locator_offset = self.get_locator_offset(locator_offset)

        # 前向传播SMPLX模型，返回A
        # 请确保您的SMPLX模型forward支持face_offset,joint_offset,locator_offset并返回A
        # print("body_pose:", body_pose)
        # exit()

        w_pts = self.interpolate_weights(pts) # [B,P,J] 
        # print("pts:", pts.shape) # pts: torch.Size([1, 63803, 3])
        # print("w_pts:", w_pts.shape, w_pts) # w_pts: torch.Size([1, 63803])
        # exit()

        # print("shape:", shape.shape)
        # print("root_pose:", root_pose.shape)
        # print("body_pose:", body_pose.shape)
        # print("jaw_pose:", jaw_pose.shape)
        # print("leye_pose:", leye_pose.shape)
        # print("reye_pose:", reye_pose.shape)
        # print("lhand_pose:", lhand_pose.shape)
        # print("rhand_pose:", rhand_pose.shape)
        # print("expr:", expr.shape)
        # print("trans:", trans.shape)


        output, A = self.layer.forward(
            betas=shape,
            global_orient=root_pose,
            body_pose=body_pose,
            jaw_pose=jaw_pose,
            leye_pose=leye_pose,
            reye_pose=reye_pose,
            left_hand_pose=lhand_pose,
            right_hand_pose=rhand_pose,
            expression=expr,
            transl=trans,
            face_offset=face_offset,
            joint_offset=joint_offset,
            locator_offset=locator_offset,
            pose2rot=True, 
        )

        # 对任意点构建LBS权重


        # 应用LBS获得目标姿态下的点位置
        # print("pts:", pts.shape)
        # print("w_pts:", w_pts.shape)
        # print("A:", A.shape)
        # pts_posed = self.apply_lbs(pts, A, w_pts)

        pts_canonical = self.apply_lbs_inverse(pts, self.init_A, w_pts)
      
        pts_new = self.apply_lbs_inverse(pts_canonical, A, w_pts, Inverse=False) + trans
    

        return pts_new.reshape(-1, 3)

# 使用示例
if __name__ == "__main__":
    # 初始化 SMPLX 类
    smplx_model = SMPLX_Deformer(model_path = '/nas_ssd/chh/gs_tryon')
    save_path = "../chh_script/smplx_out.obj"
    beta = torch.zeros(1, 100)
    smplx_model.initialize(beta, save_path=save_path)
    # exit()
    
    vs_template = smplx_model.vs_template[None].cuda()  # [1,V,3]
    print("vs_template:", vs_template.shape)
    face_vertex_idx = torch.arange(100).cuda()  # 示例，需要用实际face vertex idx替换
    lbs_weights = smplx_model.lbs_weights
    pose_offset_t = torch.zeros(1,3).cuda()
    shape_offset_t = torch.zeros(1,3).cuda()
    T_template = torch.eye(4).unsqueeze(0).cuda()

    joint_info = {
        'num': 55,
        'name': ('Pelvis','L_Hip','R_Hip','Spine_1','L_Knee','R_Knee','Spine_2','L_Ankle','R_Ankle','Spine_3','L_Foot','R_Foot','Neck','L_Collar','R_Collar','Head','L_Shoulder','R_Shoulder','L_Elbow','R_Elbow','L_Wrist','R_Wrist','Jaw','L_Eye','R_Eye','L_Index_1','L_Index_2','L_Index_3','L_Middle_1','L_Middle_2','L_Middle_3','L_Pinky_1','L_Pinky_2','L_Pinky_3','L_Ring_1','L_Ring_2','L_Ring_3','L_Thumb_1','L_Thumb_2','L_Thumb_3','R_Index_1','R_Index_2','R_Index_3','R_Middle_1','R_Middle_2','R_Middle_3','R_Pinky_1','R_Pinky_2','R_Pinky_3','R_Ring_1','R_Ring_2','R_Ring_3','R_Thumb_1','R_Thumb_2','R_Thumb_3'),
    }
    joint_info['root_idx'] = joint_info['name'].index('Pelvis')

    print("joint_info:", joint_info)
    print("joint_info['num']:", joint_info['num'])
    exit()
    # transformer = smplx_model.lbs_forward(vs_template, face_vertex_idx, lbs_weights, pose_offset_t, shape_offset_t, T_template, k=4)

    batch_size = 1
    smplx_param = {
        'root_pose': torch.randn(batch_size, 3).cuda(),
        'body_pose': torch.randn(batch_size, 63).cuda(),
        'jaw_pose': torch.randn(batch_size, 3).cuda(),
        'leye_pose': torch.randn(batch_size, 3).cuda(),
        'reye_pose': torch.randn(batch_size, 3).cuda(),
        'lhand_pose': torch.randn(batch_size, 45).cuda(),
        'rhand_pose': torch.randn(batch_size, 45).cuda(),
        'expr': torch.randn(batch_size, 50).cuda(),
        'shape': torch.randn(batch_size, 100).cuda(),
        'face_offset': torch.randn(batch_size, len(face_vertex_idx), 3).cuda(),
        'joint_offset': torch.randn(batch_size, joint_info['num'], 1).cuda(),
        'locator_offset': torch.randn(batch_size, joint_info['num'], 1).cuda(),
        'trans': torch.randn(batch_size, 3).cuda()
    }

    # 任意点云 pts [B,P,3], canonical下的点（不与vs_template同拓扑）
    pts = torch.randn(batch_size, 2000, 3).cuda()

    pts_posed = smplx_model.lbs_forward(pts, smplx_param, joint_info)
    print("Transformed points shape:", pts_posed.shape)
    # 创建示例输入参数
    # batch_size = 2
    
    # smplx_param = {
    #     'root_pose': torch.randn(batch_size, 3).cuda(),  # [batch_size, 3]
    #     'body_pose': torch.randn(batch_size, 63).cuda(),  # [batch_size, 63] (21 joints * 3)
    #     'jaw_pose': torch.randn(batch_size, 3).cuda(),  # [batch_size, 3]
    #     'leye_pose': torch.randn(batch_size, 3).cuda(),  # [batch_size, 3]
    #     'reye_pose': torch.randn(batch_size, 3).cuda(),  # [batch_size, 3]
    #     'lhand_pose': torch.randn(batch_size, 45).cuda(),  # [batch_size, 45] (15 joints * 3)
    #     'rhand_pose': torch.randn(batch_size, 45).cuda(),  # [batch_size, 45]
    #     'expr': torch.randn(batch_size, smplx_model.expr_param_dim).cuda(),  # [batch_size, 50]
    #     'shape': torch.randn(batch_size, smplx_model.shape_param_dim).cuda(),  # [batch_size, 100]
    #     'face_offset': torch.randn(batch_size, len(smplx_model.face_vertex_idx), 3).cuda(),  # [batch_size, num_face_vertices, 3]
    #     'joint_offset': torch.randn(batch_size, smplx_model.joint['num'], 1).cuda(),  # [batch_size, 55, 1]
    #     'locator_offset': torch.randn(batch_size, smplx_model.joint['num'], 1).cuda(),  # [batch_size, 55, 1]
    #     'trans': torch.randn(batch_size, 3).cuda()  # [batch_size, 3]
    # }
    
    # cam_param = {
    #     'focal': torch.tensor([[1000.0, 1000.0]]).cuda(),  # [batch_size, 2]
    #     'princpt': torch.tensor([[512.0, 512.0]]).cuda()  # [batch_size, 2]
    # }
    
    
    # out = smplx_model.get_smplx_coord(
    #     smplx_param=smplx_param,
    #     cam_param=cam_param,
    #     use_pose=True,
    #     use_expr=True,
    #     use_face_offset=True,
    #     use_joint_offset=True,
    #     use_locator_offset=True,
    #     root_rel=False
    # )

    # print("out:", out)
    # 打印结果形状
    # print("Mesh Camera Coordinates Shape:", mesh_cam.shape)  # [batch_size, V, 3]
    # print("Keypoints Camera Coordinates Shape:", kpt_cam.shape)  # [batch_size, 135, 3]
    # print("Root Camera Coordinates Shape:", root_cam.shape)  # [batch_size, 3]
    # print("Projected Keypoints Shape:", kpt_proj.shape)  # [batch_size, 135, 2]
