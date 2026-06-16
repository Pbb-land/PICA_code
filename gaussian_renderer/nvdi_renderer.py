import torch
import torch.nn as nn
import nvdiffrast.torch as dr


def get_ndc_matrix(cam_paras, img_size, n=0.001, f=1000.):
    batch_size = cam_paras.shape[0]
    height, width = img_size
    ndc_proj_mat = cam_paras.new_zeros((batch_size, 4, 4))
    fx, fy, cx, cy = cam_paras[:, 0], cam_paras[:, 1], cam_paras[:, 2], cam_paras[:, 3]
    ndc_proj_mat[:, 0, 0] = 2*fx/(width-1)
    ndc_proj_mat[:, 0, 2] = 1-2*cx/(width-1)
    ndc_proj_mat[:, 1, 1] = -2*fy/(height-1)
    ndc_proj_mat[:, 1, 2] = 1-2*cy/(height-1)
    ndc_proj_mat[:, 2, 2] = -(f+n)/(f-n)
    ndc_proj_mat[:, 2, 3] = -(2*f*n)/(f-n)
    ndc_proj_mat[:, 3, 2] = -1.
    return ndc_proj_mat

class MeshRenderer(nn.Module):
    def __init__(self, img_size=[1080, 1080]):
        super(MeshRenderer, self).__init__()
        self.img_size = img_size
        self.h, self.w = img_size
        self.glctx = None
    
    def render_mask(self, vertices_cam, tris, ndc_proj_mat, img_size = None):
        """
        vertex: (b, nv, 3), tri: (b, nf, 3)
        Return:
        depth: (b, h, w, 1)
        """
        tris = tris.int()
        if img_size is None:
            img_size = self.img_size
        vertices_homo = torch.cat((vertices_cam, torch.ones_like(vertices_cam[..., :1])), dim=-1)
        vertices_ndc = torch.bmm(vertices_homo, ndc_proj_mat.permute(0, 2, 1))
        if self.glctx ==None:
            # self.glctx = dr.RasterizeGLContext(device=vertices_cam.device)
            self.glctx = dr.RasterizeCudaContext(device=vertices_cam.device)
        rast_out , rast_db = dr.rasterize(self.glctx, vertices_ndc.contiguous(), tris[0], resolution=img_size)
        vertices_mask = torch.ones_like(vertices_cam[..., :1])
        rendered_mask = dr.interpolate(vertices_mask, rast_out, tris[0], rast_db=rast_db, diff_attrs='all')[0]
        rendered_mask = dr.antialias(rendered_mask, rast_out, vertices_ndc.contiguous(), tris[0])
     
        return rendered_mask.permute(0,3,1,2).clamp(0,1)
    
    def render_cloth(self, vertices_cam, tris, ndc_proj_mat,cloth_labels, img_size = None):
        """
        vertex: (b, nv, 3), tri: (b, nf, 3), cloth_labels(b,n,1)
        Return:
        depth: (b, h, w, 1)
        """
        tris = tris.int()
        if img_size is None:
            img_size = self.img_size
        vertices_homo = torch.cat((vertices_cam, torch.ones_like(vertices_cam[..., :1])), dim=-1)
        vertices_ndc = torch.bmm(vertices_homo, ndc_proj_mat.permute(0, 2, 1))
        if self.glctx ==None:
            # self.glctx = dr.RasterizeGLContext(device=vertices_cam.device)
            self.glctx = dr.RasterizeCudaContext(device=vertices_cam.device)
        rast_out , rast_db = dr.rasterize(self.glctx, vertices_ndc.contiguous(), tris[0], resolution=img_size)
        # vertices_mask = torch.ones_like(vertices_cam[..., :1])
        rendered_mask = dr.interpolate(cloth_labels, rast_out, tris[0], rast_db=rast_db, diff_attrs='all')[0]
        rendered_mask = dr.antialias(rendered_mask, rast_out, vertices_ndc.contiguous(), tris[0])
     
        return rendered_mask.permute(0,3,1,2).clamp(0,1)
