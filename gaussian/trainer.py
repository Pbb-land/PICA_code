import os
import glob
import tqdm
import math

import random
import warnings
import tensorboardX

import numpy as np



import time
from datetime import datetime

import cv2


import torch
import torch.nn as nn
import torchvision.models as models
import torch.optim as optim
import torch.nn.functional as F
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader

import trimesh

from rich.console import Console


from packaging import version as pver
# import lpips

from gaussian_renderer import render
from gaussian.network_dfm import GaussianModel
from utils.graphics_utils import BasicPointCloud
from plyfile import PlyData, PlyElement
from utils.loss_utils import l1_loss, ssim, l2_loss
from submodules.lpips import LPIPS
from torchvision import transforms
# from hood.utils.common import pickle_dump

img2mse = lambda x, y : torch.mean((x - y) ** 2)



def scale_for_lpips(image_tensor):
    return image_tensor * 2. - 1.

def set_requires_grad(nets, requires_grad=False):
    if not isinstance(nets, list):
        nets = [nets]
    for net in nets:
        if net is not None:
            for param in net.parameters():
                param.requires_grad = requires_grad




def percep_loss_func_idr(img1, img2) -> torch.Tensor:
    percep_module = lpips.LPIPS(net="vgg", verbose=False).cuda(rank)
    set_requires_gradpercep_module()
    percep_resize = transforms.Resize([opts.percep_size, opts.percep_size]).cuda(rank)
    resized_img1 = (img1 * 2.0 - 1.0)
    resized_img2 = (img2 * 2.0 - 1.0)
    return percep_module.forward(resized_img1, resized_img2).flatten() * 0.05

@torch.jit.script
def linear_to_srgb(x):
    return torch.where(x < 0.0031308, 12.92 * x, 1.055 * x ** 0.41666 - 0.055)


@torch.jit.script
def srgb_to_linear(x):
    return torch.where(x < 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)




class PipelineParams():
    def __init__(self):
        self.convert_SHs_python = False
        self.compute_cov3D_python = False
        self.debug = False
     
class MobileNetPerceptualLoss(nn.Module):
    def __init__(self, layers=[2, 4, 7], use_gpu=True):
        super(MobileNetPerceptualLoss, self).__init__()
        mobilenet = models.mobilenet_v2(pretrained=True).features
        # mobilenet = models.mobilenet_v3_large(pretrained=True).features
        # mobilenet = models.mobilenet_v3_small(pretrained=True).features
        self.layers = layers
        self.features = nn.ModuleList(mobilenet).eval()
        if use_gpu:
            self.features = self.features.cuda()
        for param in self.features.parameters():
            param.requires_grad = False
        self.criterion = nn.L1Loss()

    def forward(self, x, y):
        loss = 0
        # print("self.features:", self.features) # input 224*224
        for i, layer in enumerate(self.features):
            x = layer(x)
            y = layer(y)
            if i in self.layers:
                # print("-------:", i)
                loss += self.criterion(x, y)
        # loss = loss/(i+1)
        loss = loss/3
        return loss



class Trainer(object):
    def __init__(self, 
                 name, # name of this experiment
                 cfg, # config
                 model : GaussianModel, # network 
           
                 metrics=[], # metrics for evaluation, if None, use val_loss to measure performance, else use the first metric.
                 local_rank=0, # which GPU am I
                 world_size=1, # total num of GPUs
                 device=None, # device to use, usually setting to None is OK. (auto choose device)
                 eval_interval=1, # eval once every $ epoch        
                 workspace='workspace', # workspace to save logs & ckpts
                 best_mode='min', # the smaller/larger result, the better
                 use_loss_as_metric=True, # use loss as the first metric
                 report_metric_at_train=False, # also report metrics at training
                 use_checkpoint="latest", # which ckpt to use at init time
                 use_tensorboardX=True, # whether to use tensorboard for logging
                 scheduler_update_every_step=False, # whether to call scheduler.step() after every train step
                 ):
        
        self.name = name
        self.fp16=False
        self.cfg=cfg
        self.mute=False
        self.metrics = metrics
        self.local_rank = local_rank
        self.world_size = world_size
        self.workspace = workspace
        self.remove_old=True
        self.best_mode = best_mode
        self.use_loss_as_metric = use_loss_as_metric
        self.report_metric_at_train = report_metric_at_train

        self.eval_interval = eval_interval
        self.use_checkpoint = use_checkpoint
        self.use_tensorboardX = use_tensorboardX
        self.time_stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
        self.scheduler_update_every_step = scheduler_update_every_step
        self.device = device if device is not None else torch.device(f'cuda:{local_rank}' if torch.cuda.is_available() else 'cpu')
        self.console = Console()
        
        self.pipe=PipelineParams()

        if self.cfg.loss.lpips_weight > 0:
            # self.criterion_lpips = lpips.LPIPS(net='vgg').to(self.device)
            self.criterion_lpips = LPIPS(net='vgg').to(self.device)
            set_requires_grad(self.criterion_lpips, requires_grad=False)


        self.max_keep_ckpt=2

        # variable init
        self.epoch = 0
        self.global_step = 0
        self.hood_global_step=0
        self.hood_epoch=0
        self.local_step = 0
        self.stats = {
            "loss": [],
            "valid_loss": [],
            "results": [], # metrics[0], or valid_loss
            "checkpoints": [], # record path of saved ckpt, to automatically remove old ckpt
            "hood_checkpoints": [],
            "best_result": None,
            }

        # auto fix
        if len(metrics) == 0 or self.use_loss_as_metric:
            self.best_mode = 'min'

        # workspace prepare
        self.log_ptr = None
        if self.workspace is not None:
            os.makedirs(self.workspace, exist_ok=True)        
            self.log_path = os.path.join(workspace, f"log_{self.name}.txt")
            self.log_ptr = open(self.log_path, "a+")

            self.ckpt_path = os.path.join(self.workspace, 'checkpoints')
            self.hood_ckpt_path = os.path.join(self.workspace, 'checkpoints_hood')
            self.best_path = f"{self.ckpt_path}/{self.name}.pth"
            os.makedirs(self.ckpt_path, exist_ok=True)

            self.debug_path=os.path.join(self.workspace, 'debug')
            os.makedirs(self.debug_path, exist_ok=True)
            self.hood_debug_path=os.path.join(self.workspace, 'hood_debug')
            os.makedirs(self.hood_debug_path, exist_ok=True)
            self.pcd_path=os.path.join(self.workspace, 'pcd')
            os.makedirs(self.pcd_path, exist_ok=True)
            
        self.log(f'[INFO] Trainer: {self.name} | {self.time_stamp} | {self.device} | {"fp32"} | {self.workspace}')
    
        
        
        self.model=model
   
        if os.path.exists(self.hood_ckpt_path):
            checkpoint_list = sorted(glob.glob(f'{self.hood_ckpt_path}/*.pth'),key= lambda x: int(x.split('/')[-1].split('.')[0]))
        else:
            checkpoint_list = sorted(glob.glob(f'{self.ckpt_path}/*.pth'),key= lambda x: int(x.split('/')[-1].split('.')[0]))

        if checkpoint_list:
            checkpoint = checkpoint_list[-1]
            self.log(f"[INFO] Latest checkpoint is {checkpoint}")
            (model_params, self.global_step) = torch.load(checkpoint)
   
            self.hood_global_step = self.global_step - cfg.max_iters
         
            self.epoch=np.floor(self.global_step / (cfg.data.n_train*len(cfg.train.train_view))).astype(np.int32)
            self.hood_epoch=np.floor(self.hood_global_step / (cfg.data.n_train*len(cfg.train.train_view))).astype(np.int32)
            # self.model.load_ply(os.path.join(self.pcd_path,f'{self.global_step}.ply'))        
            self.model.training_setup(cfg,iter =self.global_step)
            self.model.restore(model_params, cfg, iter =self.global_step)
            
        else:
            if self.cfg.data.cloth_mesh=='':
                self.model.create_from_SMPLX(cfg.cam_ratio)
            else:
                self.model.create_from_mesh(self.cfg.data.cloth_mesh,cfg.cam_ratio)
            self.model.training_setup(cfg,iter =self.global_step)
        # clip loss prepare
      
        self.l1_loss_func = nn.L1Loss().cuda()
    # def __del__(self):
    #     if self.log_ptr: 
    #         self.log_ptr.close()

    def log(self, *args, **kwargs):
        if self.local_rank == 0:
            if not self.mute: 
                #print(*args)
                self.console.print(*args, **kwargs)
            if self.log_ptr: 
                print(*args, file=self.log_ptr)
                self.log_ptr.flush() # write immediately to file
 

    def replace_clothes(self,clothes_model):
        (model_params, self.global_step) = torch.load(clothes_model)
        self.model.replace_clothes(model_params)

    def train_step(self, data):
        self.model.training=True      
        smpl_params=data["smpl_params"]
        viewpoint_cams=data["camera"]
        viewpoint_cam = viewpoint_cams[-1]
        t_index=data["t_index"]

        if self.cfg.train.bg==1:
            bg_color = [1, 1, 1]
        elif self.cfg.train.bg==2:
            bg_color = [0, 1, 0]
        else:
            bg_color = [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")       
       
        self.model.update_learning_rate(self.global_step)



        gt_images,gt_masks,gt_parsings,gt_normals=[],[],[],[]
        
        for camera in viewpoint_cams:
            image6d = camera.image6d.cuda()
            gt_image=image6d[:3,:,:] #[3,H,W]
            gt_images.append(gt_image)
            gt_mask=camera.mask.float().cuda()
            gt_mask[gt_mask!=0]=1
            gt_masks.append(gt_mask)

            parsing_map=image6d[3:6] #[3,H,W]
            clothes_parsing=torch.zeros_like(parsing_map)
            clothes_parsing[parsing_map==1]=1
            gt_parsings.append(clothes_parsing)

            load_normal=image6d[6:]
            gt_normals.append(load_normal)

        
        gt_image = torch.stack(gt_images,dim=0) #[B,3,H,W]
        gt_mask = torch.stack(gt_masks,dim=0) #[B,1,H,W]
        gt_parsing = torch.stack(gt_parsings,dim=0) #[B,3,H,W]
        gt_normal = torch.stack(gt_normals,dim=0) #[B,3,H,W]

        #for training step_num=0, we only use the last frame
        #for hood infer, step_num=1, we use the last two frames
        gt_image = gt_image[-self.model.step_num-1:]
        gt_mask = gt_mask[-self.model.step_num-1:]
        gt_parsing = gt_parsing[-self.model.step_num-1:]
        gt_normal = gt_normal[-self.model.step_num-1:]
        
        # loss_function = nn.BCELoss()
        loss_function = l1_loss
      
        render_pkg = render(viewpoint_cam,smpl_params,t_index, self.model, self.pipe, background, global_step=self.global_step)
        image, mask, parsing,albedo, shadings,normal_map,viewspace_point_tensor, visibility_filter, radii, loss_dict =\
            render_pkg["render"], render_pkg["mask"] , render_pkg["parsing"], render_pkg["albedo"], render_pkg["shadings"], render_pkg["used_normal_map"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"],render_pkg["loss_dict"]

        x, y, w, h = viewpoint_cam.x, viewpoint_cam.y, viewpoint_cam.w, viewpoint_cam.h
        img_pred = image[:,:, y:y + h, x:x + w]
        img_gt = gt_image[:,:, y:y + h, x:x + w]
        mask_pred = mask[:,:, y:y + h, x:x + w]
        mask_gt = gt_mask[:,:, y:y + h, x:x + w]



       


        if self.global_step % 1000 == 0:
            self.model.oneupSHdegree()

        Ll1=l1_loss(img_pred,img_gt)
        loss_dict['l1_loss'] = self.cfg.loss.mse_weight*Ll1


        if self.cfg.loss.mask_weight > 0:
            mask_loss =loss_function(mask,gt_mask)
            if self.cfg.data.mod8:
                mask_loss += loss_function(mesh_mask,gt_mask)
            loss_dict['mask_loss'] = self.cfg.loss.mask_weight * mask_loss
        if (self.cfg.loss.parsing_weight > 0):
            # loss_function=nn.BCELoss() 
            parsing_loss =loss_function(parsing, gt_parsing)
            if self.cfg.data.mod8:
                parsing_loss += loss_function(cloth_mask, gt_parsing)
            loss_dict['parsing_loss'] = self.cfg.loss.parsing_weight * parsing_loss
        if self.cfg.loss.lpips_weight > 0 and self.global_step > self.cfg.loss.lpips_kick_in_iter and self.global_step <= self.cfg.loss.lpips_end_iter:
            lpips_loss=self.criterion_lpips(scale_for_lpips(img_pred), 
                                    scale_for_lpips(img_gt)).mean()
            loss_dict['lpips_loss'] = self.cfg.loss.lpips_weight*lpips_loss
        if self.cfg.loss.ssim_weight > 0:
            ssim_loss=(1.0 - ssim(img_pred, img_gt)) 
            loss_dict['ssim_loss'] = self.cfg.loss.ssim_weight * ssim_loss


        if self.cfg.loss.opac_weight >0 and self.global_step > self.cfg.loss.opac_kick_in_iter:
            loss_dict['opac_sparse_loss'] = self.cfg.loss.opac_weight * self.model.opac_sparse_loss()
        if self.global_step > self.cfg.loss.surf_kick_in_iter:
            rend_normal  = render_pkg['rend_normal']
            surf_normal = render_pkg['surf_normal']
            normal_error = (1 - (rend_normal * surf_normal).sum(dim=0))[None]
            loss_dict['surf_loss'] = self.cfg.loss.surf_weight * (normal_error).mean()

        if self.global_step > self.cfg.shadow_module.kick_in_iter and self.cfg.loss.shadow_reg_weight > 0:
            loss_dict['shadow_reg_loss'] = self.cfg.loss.shadow_reg_weight * l2_loss(shadings,torch.zeros_like(shadings))

        loss = sum(loss_dict.values())

        loss.backward()
        with torch.no_grad():
            self.model.optimizer.step()
            self.model.optimizer.zero_grad()

        if self.global_step % 10000 ==0:
            # [B, N, 3] or [B, H, W, 3], range[0, 1]
            preds = image.permute(0,2,3,1).clone().detach().cpu().numpy()
            truths = gt_image.permute(0,2,3,1).clone().detach().cpu().numpy()
            psnr = -10 * np.log10(np.mean((preds - truths) ** 2))
            
            self.log('psnr:',psnr)
            self.log(loss_dict)      
            np_image=255.*image[-1].permute(1,2,0).detach().cpu().numpy()
            np_gtimage=255.*gt_image[-1].permute(1,2,0).detach().cpu().numpy()
            H,W,C=np_image.shape
            img_com=np.zeros((H,W*2,3))
            img_com[:,:W,:]=np_image
            img_com[:,W:,:]=np_gtimage
            img_com=cv2.cvtColor(img_com.astype(np.float32), cv2.COLOR_BGR2RGB)
            cv2.imwrite(os.path.join(self.debug_path,f'{self.global_step}.png'),img_com)

            mask_com=np.zeros((H,W*2))
            np_mask=255.*mask[-1,0].detach().cpu().numpy()
            np_gtmask=255.*gt_mask[-1,0].detach().cpu().numpy()
       
            
            mask_com[:,:W]=np_mask
            mask_com[:,W:2*W]=np_gtmask
            

            mask_com=cv2.cvtColor(mask_com.astype(np.float32), cv2.COLOR_BGR2RGB)
            cv2.imwrite(os.path.join(self.debug_path,f'{self.global_step}_mask.png'),mask_com)
            parsing_com=np.zeros((H,W*2,3))
            np_parsing=255.*parsing[-1].permute(1,2,0).detach().cpu().numpy()
            np_gtparsing=255.*gt_parsing[-1].permute(1,2,0).detach().cpu().numpy()
         
            
            parsing_com[:,:W,:]=np_parsing
            parsing_com[:,W:2*W,:]=np_gtparsing
            
            parsing_com=cv2.cvtColor(parsing_com.astype(np.float32), cv2.COLOR_BGR2RGB)
            cv2.imwrite(os.path.join(self.debug_path,f'{self.global_step}_parsing.png'),parsing_com)
     
            cv2.imwrite(os.path.join(self.debug_path,f'{self.global_step}_shading.png'), (shadings+0.5).clamp(0,1).permute(1,2,0).clone().detach().cpu().numpy()*255)
            cv2.imwrite(os.path.join(self.debug_path,f'{self.global_step}_albedo.png'), albedo[[2,1,0]].permute(1,2,0).clone().detach().cpu().numpy()*255)
          
            
            posed_ed_obj_path = os.path.join(self.pcd_path, f"{self.global_step}_{t_index+self.cfg.data.start_frame}_posed_ed.obj")
            self.model.save_posed_ed_obj(smpl_params, t_index, self.global_step,posed_ed_obj_path)
            posed_body_obj_path = os.path.join(self.pcd_path, f"{self.global_step}_{t_index+self.cfg.data.start_frame}_posed_body.obj")
            self.model.save_posed_body_obj(smpl_params, t_index, self.global_step,posed_body_obj_path)
            ed_obj_path=os.path.join(self.pcd_path, "{}_ed.obj".format(self.global_step))
            self.model.save_ed_obj(ed_obj_path)
            body_obj_path=os.path.join(self.pcd_path, "{}_body.obj".format(self.global_step))
            self.model.save_body_obj(body_obj_path)
            np_image=255.*img_pred[-1].permute(1,2,0).detach().cpu().numpy()
            np_gtimage=255.*img_gt[-1].permute(1,2,0).detach().cpu().numpy()
            H,W,C=np_image.shape
            img_com=np.zeros((H,W*2,3))
            img_com[:,:W,:]=np_image
            img_com[:,W:,:]=np_gtimage
            img_com=cv2.cvtColor(img_com.astype(np.float32), cv2.COLOR_BGR2RGB)
            cv2.imwrite(os.path.join(self.debug_path,f'{self.global_step}_bound.png'),img_com)
          

        if (self.global_step % 1000 ==0):
            print("\n[ITER {}] Saving Checkpoint".format(self.global_step))
            file_path=os.path.join(self.ckpt_path,f"{self.global_step}.pth")
            torch.save((self.model.capture(), self.global_step), file_path)    
            
            if self.remove_old:
                self.stats["checkpoints"].append(file_path)

                if len(self.stats["checkpoints"]) > self.max_keep_ckpt:
                    old_ckpt = self.stats["checkpoints"].pop(0)
                    if os.path.exists(old_ckpt):
                        os.remove(old_ckpt)

        return loss, loss_dict
    

    def eval_step(self, data):
        self.model.training=False
        smpl_params=data["smpl_params"]
        viewpoint_cams=data["camera"]
        viewpoint_cam = viewpoint_cams[-1]
        t_index=data["t_index"]        

        if self.cfg.train.bg==1:
            bg_color = [1, 1, 1]
        elif self.cfg.train.bg==2:
            bg_color = [0, 1, 0]
        else:
            bg_color = [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")    
        # if self.opt.color_space == 'linear':
        #     images[..., :3] = srgb_to_linear(images[..., :3])

        # eval with fixed background color
        render_pkg = render(viewpoint_cam,smpl_params,t_index, self.model, self.pipe, background)
        image, mask, parsing,mesh_mask,cloth_mask, viewspace_point_tensor, visibility_filter, radii, loss_dict =\
        render_pkg["render"], render_pkg["mask"] , render_pkg["parsing"],  render_pkg["mesh_mask"], render_pkg["cloth_mask"],render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"],render_pkg["loss_dict"]
        image,mask = image[0],mask[0]

        image6d = viewpoint_cam.image6d.cuda()
        gt_image=image6d[:3,:,:]
    

        loss = l1_loss(image, gt_image)

        image=image.permute(1,2,0).unsqueeze(0)
        mask=mask.permute(1,2,0).unsqueeze(0)
        gt_image=gt_image.permute(1,2,0).unsqueeze(0)
      
        return image.clamp(0,1), mask, gt_image, loss


    # moved out bg_color and perturb for more flexible control...
    def test_step(self, data):
        self.model.training=False  
        smpl_params=data["smpl_params"]
   
        viewpoint_cams=data["camera"]
        viewpoint_cam = viewpoint_cams[-1]
        t_index=data["t_index"]

        if self.cfg.train.bg==1:
            bg_color = [1, 1, 1]
        elif self.cfg.train.bg==2:
            bg_color = [0, 1, 0]
        else:
            bg_color = [0, 0, 0]
            
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")       

      
        render_pkg = render(viewpoint_cam,smpl_params,t_index, self.model, self.pipe, background, only_render_cloth=self.cfg.test.only_cloth,global_step=self.global_step)
        image, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]
        image = image[0]
        albedo, shadings,normal_map =\
            render_pkg["albedo"], render_pkg["shadings"], render_pkg["used_normal_map"]

        
        return image.clamp(0,1),albedo.clamp(0,1), shadings.clamp(0,1),normal_map.clamp(0,1)


  


    def train(self, train_loader, max_epochs):
        if self.use_tensorboardX and self.local_rank == 0:
            self.writer = tensorboardX.SummaryWriter(os.path.join(self.workspace, "run", self.name))

      
        
        for epoch in range(self.epoch + 1, max_epochs + 1):
            self.epoch = epoch

            self.train_one_epoch(train_loader)


        if self.use_tensorboardX and self.local_rank == 0:
            self.writer.close()


    def evaluate(self, loader, name=None):
        self.use_tensorboardX, use_tensorboardX = False, self.use_tensorboardX
        self.evaluate_one_epoch(loader, name)
        self.use_tensorboardX = use_tensorboardX
    
    
    def export_mesh(self):
        mesh_path = os.path.join(self.workspace, 'mesh.ply')
     
        mesh = self.model.extract_mesh(self.cfg.test.mesh_density_thresh)

        mesh.write_ply(mesh_path)

    def test(self, loader, save_path=None, name=None, write_video=True,view=-1,max_frame=10000000,path_name=None):
        # self.model.training=False
        if path_name is None:
            if self.cfg.test.only_cloth:
                save_path = os.path.join(self.workspace, 'results/Camera ({})_cloth'.format(view))
            elif self.model.step_num>0:        
                save_path = os.path.join(self.workspace, 'hood_results/Camera ({})'.format(view))
            else:
                save_path = os.path.join(self.workspace, 'results/Camera ({})'.format(view))
        
        else:
            save_path = os.path.join(self.workspace, 'novel_pose',path_name)
            
        if name is None:
            name = f'{self.name}_ep{self.epoch:04d}'

        os.makedirs(save_path, exist_ok=True)
        
        self.log(f"==> Start Test, save results to {save_path}")

        pbar = tqdm.tqdm(total=len(loader) * loader.batch_size, bar_format='{percentage:3.0f}% {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]')
     

        for i, data in enumerate(loader):
            if i == max_frame:
                break
            with torch.cuda.amp.autocast(enabled=self.fp16):
                preds, albedo, shadings, normal_map = self.test_step(data)


            pred=255.*preds.permute(1,2,0).detach().cpu().numpy()
            albedo=255.*albedo.permute(1,2,0).detach().cpu().numpy()
            shadings=255.*shadings.permute(1,2,0).detach().cpu().numpy()
            normal_map=255.*normal_map.permute(1,2,0).detach().cpu().numpy()
        

            cv2.imwrite(os.path.join(save_path, f'{i:04d}.jpg'), cv2.cvtColor(pred, cv2.COLOR_RGB2BGR))
            # cv2.imwrite(os.path.join(save_path, f'{i:04d}_normal.jpg'), normal_map)
            # cv2.imwrite(os.path.join(save_path, f'{i:04d}_albedo.jpg'), cv2.cvtColor(albedo, cv2.COLOR_RGB2BGR))
            # cv2.imwrite(os.path.join(save_path, f'{i:04d}_shading.jpg'), shadings)

            pbar.update(loader.batch_size)
    
        
        pos_dict_path= os.path.join(self.workspace, 'pos_dict.pkl')
        self.model.save_pos_dict(pos_dict_path)
      

        self.log(f"==> Finished Test.")
     
    def train_one_epoch(self, loader):
        self.log(f"==> Start Training Epoch {self.epoch}, lr_pos={self.model.optimizer.param_groups[0]['lr']:.6f},\
                lr_fdc={self.model.optimizer.param_groups[1]['lr']:.6f}, \
                lr_opac={self.model.optimizer.param_groups[3]['lr']:.6f}, \
                lr_scale ={self.model.optimizer.param_groups[4]['lr']:.6f},\
                lr_bary={self.model.optimizer.param_groups[5]['lr']:.6f},\
                lr_dfm={self.model.optimizer.param_groups[8]['lr']:.6f},\
                lr_color={self.model.optimizer.param_groups[11]['lr']:.6f}")

        total_loss = 0
        if self.local_rank == 0 and self.report_metric_at_train:
            for metric in self.metrics:
                metric.clear()


        # distributedSampler: must call set_epoch() to shuffle indices across multiple epochs
        # ref: https://pytorch.org/docs/stable/data.html
        if self.world_size > 1:
            loader.sampler.set_epoch(self.epoch)
        
        if self.local_rank == 0:
            pbar = tqdm.tqdm(total=len(loader) * loader.batch_size, bar_format='{desc}: {percentage:3.0f}% {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]')

        self.local_step = 0

        for data in loader:
            
            # update grid every 16 steps
        
                    
            self.local_step += 1
            self.global_step += 1
            if self.global_step > self.cfg.max_iters:
                break
            
            with torch.cuda.amp.autocast(enabled=self.fp16):
                loss, loss_dict=self.train_step(data)

            loss_val = loss.item()
            total_loss += loss_val

            if self.scheduler_update_every_step:
                pbar.set_description(f"loss={loss_val:.4f} ({total_loss/self.local_step:.4f}), lr={self.model.optimizer.param_groups[0]['lr']:.6f}")


            else:
                # pbar.set_description(f"loss={loss_val:.4f} ({total_loss/self.local_step:.4f})")
                if hasattr(loss_dict, 'normal_perceptual_loss'):
                    pbar.set_description(
                        f"loss={loss_val:.4f} ({total_loss/self.local_step:.4f}), "
                        f"l1_loss={loss_dict['l1_loss']:.4f}, "
                        f"normal_perceptual_loss={loss_dict['normal_perceptual_loss']:.4f}, "
                        f"mask_loss={loss_dict['mask_loss']:.4f}, "
                        f"parsing_loss={loss_dict['parsing_loss']:.4f}, "
                        f"lpips_loss={loss_dict['lpips_loss']:.4f}, "
                        f"ssim_loss={loss_dict['ssim_loss']:.4f}, "
                        f"scaling_loss={loss_dict['scaling_loss']:.4f}, \n"

                    )
                else:
                    # pbar.set_description(
                    #     f"loss={loss_val:.4f} ({total_loss/self.local_step:.4f}), "
                    #     f"l1_loss={loss_dict['l1_loss']:.4f}, "
                    #     f"mask_loss={loss_dict['mask_loss']:.4f}, "
                    #     f"parsing_loss={loss_dict['parsing_loss']:.4f}, "
                    #     f"lpips_loss={loss_dict['lpips_loss']:.4f}, "
                    #     f"ssim_loss={loss_dict['ssim_loss']:.4f}, "
                    #     f"scaling_loss={loss_dict['scaling_loss']:.4f}, \n"

                    # )
                    pass
                pbar.update(loader.batch_size)

 

    def evaluate_one_epoch(self, loader, name=None):
        self.log(f"++> Evaluate at epoch {self.epoch} ...")

        if name is None:
            name = f'{self.name}_ep{self.epoch:04d}'

        total_loss = 0
        if self.local_rank == 0:
            for metric in self.metrics:
                metric.clear()

     

        if self.local_rank == 0:
            pbar = tqdm.tqdm(total=len(loader) * loader.batch_size, bar_format='{desc}: {percentage:3.0f}% {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]')

        with torch.no_grad():
            self.local_step = 0

            for data in loader:    
                self.local_step += 1

                with torch.cuda.amp.autocast(enabled=self.fp16):
                    preds, preds_depth, truths, loss = self.eval_step(data)

                # all_gather/reduce the statistics (NCCL only support all_*)
                if self.world_size > 1:
                    dist.all_reduce(loss, op=dist.ReduceOp.SUM)
                    loss = loss / self.world_size
                    
                    preds_list = [torch.zeros_like(preds).to(self.device) for _ in range(self.world_size)] # [[B, ...], [B, ...], ...]
                    dist.all_gather(preds_list, preds)
                    preds = torch.cat(preds_list, dim=0)

                    preds_depth_list = [torch.zeros_like(preds_depth).to(self.device) for _ in range(self.world_size)] # [[B, ...], [B, ...], ...]
                    dist.all_gather(preds_depth_list, preds_depth)
                    preds_depth = torch.cat(preds_depth_list, dim=0)

                    truths_list = [torch.zeros_like(truths).to(self.device) for _ in range(self.world_size)] # [[B, ...], [B, ...], ...]
                    dist.all_gather(truths_list, truths)
                    truths = torch.cat(truths_list, dim=0)
                
                loss_val = loss.item()
                total_loss += loss_val

                # only rank = 0 will perform evaluation.
                if self.local_rank == 0:

                    for metric in self.metrics:
                        metric.update(preds, truths)

                    # save image
                    save_path_gt = os.path.join(self.workspace, 'validation', f'{name}_{self.local_step:04d}_gt.png')
                    save_path = os.path.join(self.workspace, 'validation', f'{name}_{self.local_step:04d}_rgb.png')
                    save_path_depth = os.path.join(self.workspace, 'validation', f'{name}_{self.local_step:04d}_depth.png')

                    #self.log(f"==> Saving validation image to {save_path}")
                    os.makedirs(os.path.dirname(save_path), exist_ok=True)

     

                    pred = preds[0].detach().cpu().numpy()
                    pred = (pred * 255).astype(np.uint8)
                    truths = truths[0].detach().cpu().numpy()
                    truths = (truths * 255).astype(np.uint8)
                    pred_depth = preds_depth[0].detach().cpu().numpy()
                    pred_depth = (pred_depth * 255).astype(np.uint8)
                    
                    cv2.imwrite(save_path_gt, cv2.cvtColor(truths, cv2.COLOR_RGB2BGR))
                    cv2.imwrite(save_path, cv2.cvtColor(pred, cv2.COLOR_RGB2BGR))
                    cv2.imwrite(save_path_depth, pred_depth)


                    pbar.set_description(f"loss={loss_val:.4f} ({total_loss/self.local_step:.4f})")
                    pbar.update(loader.batch_size)


        average_loss = total_loss / self.local_step
        self.stats["valid_loss"].append(average_loss)

        if self.local_rank == 0:
            pbar.close()
            if not self.use_loss_as_metric and len(self.metrics) > 0:
                result = self.metrics[0].measure()
                self.stats["results"].append(result if self.best_mode == 'min' else - result) # if max mode, use -result
            else:
                self.stats["results"].append(average_loss) # if no metric, choose best by min loss

            for metric in self.metrics:
                self.log(metric.report(), style="blue")
                if self.use_tensorboardX:
                    metric.write(self.writer, self.epoch, prefix="evaluate")
                metric.clear()

        self.log(f"++> Evaluate epoch {self.epoch} Finished.")
