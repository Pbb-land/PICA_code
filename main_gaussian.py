import os
HOOD_PROJECT =  "./ContourCraft"
HOOD_DATA = "./ContourCraft/hood_data"

os.environ["HOOD_PROJECT"] = HOOD_PROJECT
os.environ["HOOD_DATA"] = HOOD_DATA
import torch
import argparse

from gaussian.provider import GaussianDataset, get_camera_ratio, SMPLX_para

from gaussian.trainer import *
from subprocess import  check_call
from config import cfg


from utils.system_utils import run

import tqdm
from multiprocessing import cpu_count
import pickle
from config import yacs



if __name__ == '__main__':
    print(cfg)

    from gaussian.network_dfm import GaussianModel

    seed_everything(cfg.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


    metrics=[]
  
    if cfg.hood_train:
        get_camera_ratio(cfg)
        model = GaussianModel(cfg,smpl_paras=None)
       
        trainer = Trainer('gaussian', cfg,model, device=device, workspace=cfg.workspace, metrics=metrics, use_checkpoint=cfg.ckpt)
        trainer.model.step_num=1
        trainer.model.hood_setup()
        trainer.model.train_hood_para()
        #HOOD TEST VIEW
        i=127

        test_loader = GaussianDataset(cfg, device=device, type='test',test_view1=i,test_view2=i).dataloader()
        trainer.test(test_loader, write_video=False,view=5)
        env = os.environ
        out_image_glob=os.path.join(cfg.workspace, f"hood_results/Camera ({i})/%4d.jpg")
        out_video_file= os.path.join(cfg.workspace, f"hood_results/Camera{i}.mp4")
        cmd = f"../ffmpeg-6.1-amd64-static/ffmpeg -i '{out_image_glob}' -vcodec libx264 -crf 28 -vf 'pad=ceil(iw/2)*2:ceil(ih/2)*2' -y {out_video_file}"
    
        print(cmd)
        run(cmd, env)



    elif cfg.hood_infer:
   
        get_camera_ratio(cfg)
        model = GaussianModel(cfg,smpl_paras=None)
        
       
        trainer = Trainer('gaussian', cfg,model, device=device, workspace=cfg.workspace, metrics=metrics, use_checkpoint=cfg.ckpt)
 
        if cfg.data.data_type == 'zju' or cfg.data.data_type == 'snapshot':
            i=0
        else:
            i=126
        test_loader = GaussianDataset(cfg,device=device, hood_test=True,type='test',test_view1=i,test_view2=i).dataloader()

        trainer.model.step_num=1

        
        #Change INFERENCE POSE SEQUENCE HERE
        # pose_sequence_path=None
        # pose_sequence_path='assets/pose_sequences/10_01_stageii.pkl'
        # pose_sequence_path='assets/pose_sequences/01_01_stageii.pkl'
        pose_sequence_path='assets/pose_sequences/144_28_stageii.pkl'
        trainer.model.hood_setup(smplx_param_path=pose_sequence_path)

    
        if pose_sequence_path!=None:
            with open(pose_sequence_path, 'rb') as f:
                smpl_dict = pickle.load(f)
                max_frame = smpl_dict['body_pose'].shape[0] - 2
        else:
            max_frame = 10000
 
        if pose_sequence_path!=None:
            trainer.test(test_loader, write_video=False,view=i,max_frame=max_frame,path_name=os.path.basename(pose_sequence_path))
        else:
            trainer.test(test_loader, write_video=False,view=i,max_frame=max_frame)
        traj_path= os.path.join(cfg.workspace, f"hood_traj.pkl")
        trainer.model.save_traj_dict(traj_path)
        env = os.environ
        if pose_sequence_path!=None:
            out_image_glob=os.path.join(cfg.workspace,'novel_pose',os.path.basename(pose_sequence_path), f"%4d.jpg")
            out_video_file= os.path.join(cfg.workspace, f"{os.path.basename(pose_sequence_path)}.mp4")
        else:
            out_image_glob=os.path.join(cfg.workspace, f"hood_results/Camera ({i})/%4d.jpg")
            out_video_file= os.path.join(cfg.workspace, f"hood_results/Camera{i}.mp4")
        cmd = f"../ffmpeg-6.1-amd64-static/ffmpeg -i '{out_image_glob}' -vcodec libx264 -crf 28 -vf 'pad=ceil(iw/2)*2:ceil(ih/2)*2' -y {out_video_file}"
    
        print(cmd)
        run(cmd, env)
    #dirty try-on code
    # elif cfg.tryon_mode:
    #     get_camera_ratio(cfg)
    #     model = GaussianModel(cfg,smpl_paras=None)
        
       
    #     trainer = Trainer('gaussian', cfg,model, device=device, workspace=cfg.workspace, metrics=metrics, use_checkpoint=cfg.ckpt)
 
    #     i=127
    #     test_loader = GaussianDataset(cfg,device=device, hood_test=True,type='test',test_view1=i,test_view2=i).dataloader()

    #     trainer.model.step_num=1
       


 
    #     with open(cfg.tryon, 'r') as f:
    #         tryon_cfg = yacs.load_cfg(f)
    #     tryon_pinned_path = tryon_cfg.hood.pinned_path
    #     tryon_ckpt_path = os.path.join(tryon_cfg.workspace, 'checkpoints')
    #     tryon_hoodckpt_path = os.path.join(tryon_cfg.workspace, 'checkpoints_hood')
    #     if os.path.exists(tryon_hoodckpt_path):
    #         checkpoint_list = sorted(glob.glob(f'{tryon_hoodckpt_path}/*.pth'),key= lambda x: int(x.split('/')[-1].split('.')[0]))
    #     else:
    #         checkpoint_list = sorted(glob.glob(f'{tryon_ckpt_path}/*.pth'),key= lambda x: int(x.split('/')[-1].split('.')[0]))
    #     checkpoint = checkpoint_list[-1]
      
    #     trainer.replace_clothes(checkpoint)


    #     # trainer.model.hood_setup(tryon_pinned='assets/a2_pinned.npy')
    #     # trainer.model.hood_setup(tryon_pinned='assets/a3_pinned.npy')
    #     # trainer.model.hood_setup(tryon_pinned='assets/a4_pinned.npy')

    #     # pose_sequence_path='/home/juyonggroup/pbb/code/PICA/exp/compare_exp/A4/pose_sequence.pkl'
    #     # pose_sequence_path=None
    #     pose_sequence_path='/nas_ssd/pbb/PICA/assets/pose_sequences/106_02_stageii.pkl'
    #     # trainer.model.hood_setup(tryon_pinned='assets/pinned_list/chhpinned.npy', smplx_param_path=pose_sequence_path)
    #     trainer.model.hood_setup(tryon_pinned=tryon_pinned_path, smplx_param_path=pose_sequence_path)

    
    #     if pose_sequence_path!=None:
    #         with open(pose_sequence_path, 'rb') as f:
    #             smpl_dict = pickle.load(f)
    #             max_frame = smpl_dict['body_pose'].shape[0] - 2
    #             print(pose_sequence_path, max_frame)
    #     else:
    #         max_frame = 5000
    
          
    #     if pose_sequence_path!=None:
    #         trainer.test(test_loader, write_video=False,view=i,max_frame=max_frame,path_name=os.path.basename(pose_sequence_path))
    #     else:
    #         trainer.test(test_loader, write_video=False,view=i,max_frame=max_frame)
    #     traj_path= os.path.join(cfg.workspace, f"hood_traj.pkl")
    #     trainer.model.save_traj_dict(traj_path)
    #     env = os.environ
    #     if pose_sequence_path!=None:
    #         out_image_glob=os.path.join(cfg.workspace,'novel_pose',os.path.basename(pose_sequence_path), f"%4d.jpg")
    #         out_video_file= os.path.join(cfg.workspace, f"{os.path.basename(pose_sequence_path)}.mp4")
    #     else:
    #         out_image_glob=os.path.join(cfg.workspace, f"hood_results/Camera ({i})/%4d.jpg")
    #         out_video_file= os.path.join(cfg.workspace, f"hood_results/Camera{i}.mp4")
    #     cmd = f"../ffmpeg-6.1-amd64-static/ffmpeg -i '{out_image_glob}' -vcodec libx264 -crf 28 -vf 'pad=ceil(iw/2)*2:ceil(ih/2)*2' -y {out_video_file}"
    #     print(cmd)
    #     run(cmd, env)
   
    elif cfg.test_mode:
        cfg.hood_mode=False
        get_camera_ratio(cfg)
        
        model = GaussianModel(cfg,smpl_paras=None)
        
        trainer = Trainer('gaussian', cfg,model, device=device, workspace=cfg.workspace, metrics=metrics, use_checkpoint=cfg.ckpt)
    
        trainer.model.step_num=0
        for i in cfg.test.test_view:
            
            test_loader = GaussianDataset(cfg, device=device, type='test',test_view1=i,test_view2=i).dataloader()
         
            trainer.test(test_loader, write_video=False,view=i) # test and save video
 
            env = os.environ
            out_image_glob=os.path.join(cfg.workspace, f"results/Camera ({i})/%4d.jpg")
            out_video_file= os.path.join(cfg.workspace, f"results/Camera{i}.mp4")
            cmd = f"../ffmpeg-6.1-amd64-static/ffmpeg -i '{out_image_glob}' -vcodec libx264 -crf 28 -vf 'pad=ceil(iw/2)*2:ceil(ih/2)*2' -y {out_video_file}"
            print(cmd)
            run(cmd, env)
        
    else:      
   
        train_dataset = GaussianDataset(cfg, device=device, type='train')
        # train_loader = GaussianDataset(cfg, device=device, type='train').dataloader(shuffle=True)
        train_loader = train_dataset.dataloader(shuffle=True)
        model = GaussianModel(cfg, smpl_paras = None)

        trainer = Trainer('gaussian', cfg, model, device=device, workspace=cfg.workspace, metrics=metrics, use_checkpoint=cfg.ckpt,eval_interval=500)

        tar_cmd =  f"tar -zcvf {os.path.join(cfg.workspace, 'src.tar.gz')}  *.py gaussian ContourCraft gaussian_renderer submodules utils"      
        run(tar_cmd)
        scp_cmd = f"scp {cfg.cfg_file} {cfg.workspace}"
        print(scp_cmd)
        run(scp_cmd)

    
        max_epoch = np.ceil(cfg.max_iters / len(train_loader)).astype(np.int32)
        
        trainer.train(train_loader, max_epoch)
        
        #test after train
        for i in cfg.test.test_view:

            test_loader = GaussianDataset(cfg, device=device, type='test',test_view1=i,test_view2=i).dataloader()
        
            trainer.test(test_loader, view=i)
            env = os.environ
            out_image_glob=os.path.join(cfg.workspace, f"results/Camera ({i})/%4d.jpg")
            out_video_file= os.path.join(cfg.workspace, f"results/Camera{i}.mp4")
            cmd = f"../ffmpeg-6.1-amd64-static/ffmpeg -i '{out_image_glob}' -vcodec libx264 -crf 28 -vf 'pad=ceil(iw/2)*2:ceil(ih/2)*2' -y {out_video_file}"
            print(cmd)
            run(cmd, env)

        trainer.model.step_num=1
        test_loader = GaussianDataset(cfg, device=device, hood_test=True, type='test',test_view1=i,test_view2=i).dataloader()
        trainer.model.hood_setup()
        trainer.model.train_hood_para()
        
      
        i=127


        test_loader = GaussianDataset(cfg, device=device, hood_test=True, type='test',test_view1=i,test_view2=i).dataloader()
        trainer.model.hood_setup()
        trainer.test(test_loader, view=i)
        traj_path= os.path.join(cfg.workspace, f"hood_traj.pkl")
        trainer.model.save_traj_dict(traj_path)
        env = os.environ
        out_image_glob=os.path.join(cfg.workspace, f"hood_results/Camera ({i})/%4d.jpg")
        out_video_file= os.path.join(cfg.workspace, f"hood_results/Camera{i}.mp4")
        cmd = f"../ffmpeg-6.1-amd64-static/ffmpeg -i '{out_image_glob}' -vcodec libx264 -crf 28 -vf 'pad=ceil(iw/2)*2:ceil(ih/2)*2' -y {out_video_file}"
    
        print(cmd)
        run(cmd, env)
        