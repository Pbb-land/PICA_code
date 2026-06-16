import numpy as np
import torch.nn as nn
import torch
import torch.nn.functional as F
from pytorch3d.transforms import *

from .Embedder import get_embedder

class MLPTranslator(nn.Module):
	def __init__(self,cfg,multires, depth=4 , width=512):
		super().__init__()
		# dims = [3+feature_vector_size,512,512,512,512,9]
		feature_vector_size=cfg.time_feature_lenth
		depth=cfg.dfm_net.depth
		width = cfg.dfm_net.width
		dims=[]
		dims.append(3+feature_vector_size)
		for layers in range(depth):
			dims.append(width)
		dims.append(6)

		self.cfg=cfg
		self.time_cond=cfg.dfm_net.time_cond
		self.time_noise=cfg.dfm_net.time_noise
		self.feature_vector_size=feature_vector_size

		self.embed_fn = None
		self.multires=multires
		if self.time_cond:
			if multires > 0:
				embed_fn, input_ch = get_embedder(multires,3)
				self.embed_fn = embed_fn
				dims[0] = input_ch + feature_vector_size

		else:
			if multires > 0:
				embed_fn, input_ch = get_embedder(multires,3)
				self.embed_fn = embed_fn
				self.embed_fn_time, input_ch_time= get_embedder(multires,1)
				dims[0] = input_ch + input_ch_time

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

		if self.time_noise:
			import torch.distributions as dist
			self.normal_dist=dist.Normal(0, 1)
		
	def forward(self,pts,conds,global_step,batch_inds=None,**kwargs):
		ratio=None
		
		if self.embed_fn is not None:
			if ratio is None:	#one weight, all equal one
				ps = self.embed_fn(pts)
			elif ratio<=0: #zero weight
				ps = self.embed_fn(pts, [0. for _ in range(self.multires*2)])
			else:
				ps = self.embed_fn(pts, utils.annealing_weights(self.multires,ratio))



		if self.time_cond:
			if batch_inds is not None:
				x=torch.cat([ps,conds[batch_inds].expand(ps.shape[0],self.feature_vector_size)],dim=1)
			else:
				x=torch.cat([ps,conds.view(-1,1,self.feature_vector_size).expand(-1,ps.shape[1],self.feature_vector_size)],dim=-1).view(-1,ps.shape[-1]+self.feature_vector_size)
		else:
			time_feature=self.embed_fn_time(torch.tensor(batch_inds[0]).unsqueeze(0).cuda()).repeat(ps.shape[0],1)
			if self.time_noise and global_step<self.cfg.dfm_net.time_noise_iter_threshold:
				gaussian_noise=self.normal_dist.sample(time_feature.shape).cuda()
				time_feature+=gaussian_noise*0.1*(1-global_step/self.cfg.dfm_net.time_noise_iter_threshold)

				
			x=torch.cat([ps,time_feature],dim=1)


		for l in range(0, self.num_layers - 1):
			lin = getattr(self, "lin" + str(l))
			x = lin(x)

			if l < self.num_layers - 2:
				x = self.relu(x)
		if x.shape[0]!=ps.shape[0]:
			x=x.view(ps.shape[0],-1,6)

		v=x[...,:3]
	
		t=x[...,3:6]
		
		theta=v.norm(dim=-1,keepdim=True)
		q=torch.cat([torch.cos(theta),torch.sin(theta)*(v/theta)],dim=-1)
		x=pts+t
		self.offset=t
		return x


class MLPTranslatorPose(nn.Module):
	def __init__(self,cfg,multires, depth=5 , width=512):
		super().__init__()
		# dims = [3+feature_vector_size,512,512,512,512,9]
		feature_vector_size=162
		depth=cfg.dfm_net.depth
		width = cfg.dfm_net.width
		dims=[]
		dims.append(3+feature_vector_size)
		for layers in range(depth):
			dims.append(width)
		dims.append(3)

		self.cfg=cfg
		self.time_cond=cfg.dfm_net.time_cond
		self.time_noise=cfg.dfm_net.time_noise
		self.feature_vector_size=feature_vector_size

		self.embed_fn = None
		self.multires=multires
	
		if multires > 0:
			embed_fn, input_ch = get_embedder(multires,3)
			self.embed_fn = embed_fn
			dims[0] = input_ch + feature_vector_size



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

		if self.time_noise:
			import torch.distributions as dist
			self.normal_dist=dist.Normal(0, 1)
		
	def forward(self,pts,conds,global_step,batch_inds=None,**kwargs):
		ratio=None
		if self.embed_fn is not None:
			if ratio is None:	#one weight, all equal one
				ps = self.embed_fn(pts)
			elif ratio<=0: #zero weight
				ps = self.embed_fn(pts, [0. for _ in range(self.multires*2)])
			else:
				ps = self.embed_fn(pts, utils.annealing_weights(self.multires,ratio))



	
	
		x=torch.cat([ps,conds.expand(ps.shape[0],self.feature_vector_size)],dim=1)


		for l in range(0, self.num_layers - 1):
			lin = getattr(self, "lin" + str(l))
			x = lin(x)

			if l < self.num_layers - 2:
				x = self.relu(x)
		if x.shape[0]!=ps.shape[0]:
			x=x.view(ps.shape[0],-1,3)
		t=x[...,:3]
	
		x=pts+t
		self.offset=t
		return x

