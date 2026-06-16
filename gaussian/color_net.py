import numpy as np
import torch.nn as nn
import torch
import torch.nn.functional as F
from pytorch3d.transforms import *
from sklearn.decomposition import PCA
from .Embedder import get_embedder



class Color_Net(nn.Module):
	def __init__(self, cfg, weight_norm=False):
		super().__init__()
		self.cfg=cfg
		self.use_dir=cfg.Gaussian.use_dir
		self.use_pose_cond=cfg.Gaussian.use_pose_cond
		self.use_appcode = cfg.Gaussian.use_appcode
		self.feature_vector_size=cfg.Gaussian.color_feature_size
		self.pose_size = cfg.Gaussian.pose_size
		self.pca=None
		depth=cfg.Gaussian.depth
		width = cfg.Gaussian.width
		dims=[]
		dims.append(3+self.feature_vector_size)
		for layers in range(depth):
			dims.append(width)
		dims.append(3)
		if self.use_dir:
			embed_fn, input_ch = get_embedder(multires=2,input_dims=3)
			self.embed_fn = embed_fn
		else:
			self.embed_fn = None

		dims[0] = self.feature_vector_size
		if self.use_pose_cond:
			
			dims[0]+=self.pose_size
		if self.use_dir:
			dims[0]+=input_ch

		if self.use_appcode:
			self.latent_size = cfg.Gaussian.appcode_size
			self.latent = nn.Embedding(cfg.data.n_train, self.latent_size)
			self.latent_fc = nn.Conv1d(self.latent_size + self.feature_vector_size, self.feature_vector_size, 1)
			# dims[0]=input_ch+self.latent_size
			# dims[0]+=self.latent_size
		
		self.num_layers = len(dims)

		for l in range(0, self.num_layers - 1):
			out_dim = dims[l + 1]
			lin = nn.Linear(dims[l], out_dim)

			# initialize with zeros translation
			if l==self.num_layers-2:
				torch.nn.init.normal_(lin.weight, mean=0., std=0.001)
				torch.nn.init.constant_(lin.bias, 0.)
			setattr(self, "lin" + str(l), lin)

		self.relu = nn.ReLU()
		self.Sigmoid=nn.Sigmoid()

	def forward(self, features, ds, smplx_para,t_index,global_step=300000):

		#features[N,48]
		#ds[N,3]
		#Pose[self.pose_size]
	
		pose = smplx_para[t_index].body_pose
		

		if t_index >=self.cfg.data.n_train:
			t_index = self.cfg.data.n_train-1

		if self.embed_fn is not None:
			ds = self.embed_fn(ds)

		if self.cfg.Gaussian.use_appcode:
			latent=self.latent(torch.tensor(t_index).cuda())
			latent=latent.reshape(1,self.latent_size).expand(features.shape[0],self.latent_size)#[N,self.latent_size]
			features = torch.cat((features, latent), dim=-1).permute(1,0).unsqueeze(0)#[B,self.latent_size + self.feature_vector_size,N]
			features = self.latent_fc(features).squeeze(0).permute(1,0)#[N,self.latent_size]
		if self.use_dir:
			x=torch.cat([features,ds],dim=-1)
		else:
			x = features

		

		if self.use_pose_cond:
			if self.pca==None:	
				self.compute_pca(smplx_para,n_components=self.pose_size)
			new_pose_cond = torch.from_numpy(self.transform_pca(pose)).cuda().float()
			if self.cfg.Gaussian.delay_opt and global_step<=self.cfg.Gaussian.end_iter:
				weights = torch.zeros_like(new_pose_cond)
				if global_step > self.cfg.Gaussian.start_iter:
					active_dim = int(self.pose_size * (global_step-self.cfg.Gaussian.start_iter) / (self.cfg.Gaussian.end_iter-self.cfg.Gaussian.start_iter))
					weights[:,:active_dim] = 1
				x=torch.cat([x, (weights*new_pose_cond).expand(ds.shape[0],self.pose_size)], dim=-1)
			else:
				x=torch.cat([x, new_pose_cond.expand(ds.shape[0],self.pose_size)], dim=-1)




		x=self.Sigmoid(x)
		
		return x



	def compute_pca(self,smpl_para,n_components = 10):
		from sklearn.decomposition import PCA
		pose_conds = []
		for i in range(len(smpl_para)):
			pose_conds.append(smpl_para[i].body_pose)
		pose_conds=torch.cat(pose_conds,dim=0).cpu().numpy() #[n,63]
		pose_conds = pose_conds.reshape(pose_conds.shape[0], -1)
		
		self.pca = PCA(n_components = n_components)
		self.pca.fit(pose_conds)
		



	def transform_pca(self, pose_conds, sigma_pca = 2.):
		pose_conds = pose_conds.reshape(1, -1)
		lowdim_pose_conds = self.pca.transform(pose_conds)
		std = np.sqrt(self.pca.explained_variance_)
		lowdim_pose_conds = np.maximum(lowdim_pose_conds, -sigma_pca * std)
		lowdim_pose_conds = np.minimum(lowdim_pose_conds, sigma_pca * std)
		# new_pose_conds = self.pca.inverse_transform(lowdim_pose_conds)
		# new_pose_conds = new_pose_conds.reshape(-1, self.pose_size)
		return lowdim_pose_conds