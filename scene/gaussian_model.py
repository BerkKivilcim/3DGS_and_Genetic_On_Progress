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
from typing import Optional, Dict, Tuple
import time

import torch
import numpy as np
from utils.general_utils import inverse_sigmoid, get_expon_lr_func, build_rotation
from torch import nn
import os
import json
from utils.system_utils import mkdir_p
from plyfile import PlyData, PlyElement
from utils.sh_utils import RGB2SH
from simple_knn._C import distCUDA2
from utils.graphics_utils import BasicPointCloud
from utils.general_utils import strip_symmetric, build_scaling_rotation
from typing import List
from tqdm import tqdm

from PIL import Image

try:
    from diff_gaussian_rasterization import SparseGaussianAdam
except:
    pass

class GaussianModel:

    def setup_functions(self):
        def build_covariance_from_scaling_rotation(scaling, scaling_modifier, rotation):
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            actual_covariance = L @ L.transpose(1, 2)
            symm = strip_symmetric(actual_covariance)
            return symm
        
        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log

        self.covariance_activation = build_covariance_from_scaling_rotation

        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid

        self.rotation_activation = torch.nn.functional.normalize


    def __init__(self, sh_degree, optimizer_type="default"):
        self.active_sh_degree = 0
        self.optimizer_type = optimizer_type
        self.max_sh_degree = sh_degree  
        self._xyz = torch.empty(0)
        self._features_dc = torch.empty(0)
        self._features_rest = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._opacity = torch.empty(0)
        self.max_radii2D = torch.empty(0)
        self.xyz_gradient_accum = torch.empty(0)
        self.denom = torch.empty(0)
        self.optimizer = None
        self.percent_dense = 0
        self.spatial_lr_scale = 0
        self.setup_functions()

    def capture(self):
        return (
            self.active_sh_degree,
            self._xyz,
            self._features_dc,
            self._features_rest,
            self._scaling,
            self._rotation,
            self._opacity,
            self.max_radii2D,
            self.xyz_gradient_accum,
            self.denom,
            self.optimizer.state_dict(),
            self.spatial_lr_scale,
        )
    
    def restore(self, model_args, training_args):
        (self.active_sh_degree, 
        self._xyz, 
        self._features_dc, 
        self._features_rest,
        self._scaling, 
        self._rotation, 
        self._opacity,
        self.max_radii2D, 
        xyz_gradient_accum, 
        denom,
        opt_dict, 
        self.spatial_lr_scale) = model_args
        self.training_setup(training_args)
        self.xyz_gradient_accum = xyz_gradient_accum
        self.denom = denom
        self.optimizer.load_state_dict(opt_dict)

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
    def get_features(self):
        features_dc = self._features_dc
        features_rest = self._features_rest
        return torch.cat((features_dc, features_rest), dim=1)
    
    @property
    def get_features_dc(self):
        return self._features_dc
    
    @property
    def get_features_rest(self):
        return self._features_rest
    
    @property
    def get_opacity(self):
        return self.opacity_activation(self._opacity)
    
    @property
    def get_exposure(self):
        return self._exposure

    def get_exposure_from_name(self, image_name):
        if self.pretrained_exposures is None:
            return self._exposure[self.exposure_mapping[image_name]]
        else:
            return self.pretrained_exposures[image_name]
    
    def get_covariance(self, scaling_modifier = 1):
        return self.covariance_activation(self.get_scaling, scaling_modifier, self._rotation)

    def oneupSHdegree(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1

    def create_from_pcd(self, pcd : BasicPointCloud, cam_infos : int, spatial_lr_scale : float):
        self.spatial_lr_scale = spatial_lr_scale
        fused_point_cloud = torch.tensor(np.asarray(pcd.points)).float().cuda()
        fused_color = RGB2SH(torch.tensor(np.asarray(pcd.colors)).float().cuda())
        features = torch.zeros((fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2)).float().cuda()
        features[:, :3, 0 ] = fused_color
        features[:, 3:, 1:] = 0.0

        print("Number of points at initialisation : ", fused_point_cloud.shape[0])

        dist2 = torch.clamp_min(distCUDA2(torch.from_numpy(np.asarray(pcd.points)).float().cuda()), 0.0000001)
        scales = torch.log(torch.sqrt(dist2))[...,None].repeat(1, 3)
        rots = torch.zeros((fused_point_cloud.shape[0], 4), device="cuda")
        rots[:, 0] = 1

        opacities = self.inverse_opacity_activation(0.1 * torch.ones((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda"))

        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._features_dc = nn.Parameter(features[:,:,0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(features[:,:,1:].transpose(1, 2).contiguous().requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")
        self.exposure_mapping = {cam_info.image_name: idx for idx, cam_info in enumerate(cam_infos)}
        self.pretrained_exposures = None
        exposure = torch.eye(3, 4, device="cuda")[None].repeat(len(cam_infos), 1, 1)
        self._exposure = nn.Parameter(exposure.requires_grad_(True))

    def training_setup(self, training_args):
        self.percent_dense = training_args.percent_dense
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")

        l = [
            {'params': [self._xyz], 'lr': training_args.position_lr_init * self.spatial_lr_scale, "name": "xyz"},
            {'params': [self._features_dc], 'lr': training_args.feature_lr, "name": "f_dc"},
            {'params': [self._features_rest], 'lr': training_args.feature_lr / 20.0, "name": "f_rest"},
            {'params': [self._opacity], 'lr': training_args.opacity_lr, "name": "opacity"},
            {'params': [self._scaling], 'lr': training_args.scaling_lr, "name": "scaling"},
            {'params': [self._rotation], 'lr': training_args.rotation_lr, "name": "rotation"}
        ]

        if self.optimizer_type == "default":
            self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
        elif self.optimizer_type == "sparse_adam":
            try:
                self.optimizer = SparseGaussianAdam(l, lr=0.0, eps=1e-15)
            except:
                # A special version of the rasterizer is required to enable sparse adam
                self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)

        self.exposure_optimizer = torch.optim.Adam([self._exposure])

        self.xyz_scheduler_args = get_expon_lr_func(lr_init=training_args.position_lr_init*self.spatial_lr_scale,
                                                    lr_final=training_args.position_lr_final*self.spatial_lr_scale,
                                                    lr_delay_mult=training_args.position_lr_delay_mult,
                                                    max_steps=training_args.position_lr_max_steps)
        
        self.exposure_scheduler_args = get_expon_lr_func(training_args.exposure_lr_init, training_args.exposure_lr_final,
                                                        lr_delay_steps=training_args.exposure_lr_delay_steps,
                                                        lr_delay_mult=training_args.exposure_lr_delay_mult,
                                                        max_steps=training_args.iterations)

    def update_learning_rate(self, iteration):
        ''' Learning rate scheduling per step '''
        if self.pretrained_exposures is None:
            for param_group in self.exposure_optimizer.param_groups:
                param_group['lr'] = self.exposure_scheduler_args(iteration)

        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "xyz":
                lr = self.xyz_scheduler_args(iteration)
                param_group['lr'] = lr
                return lr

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
        for i in range(self._rotation.shape[1]):
            l.append('rot_{}'.format(i))
        return l

    def save_ply(self, path):
        mkdir_p(os.path.dirname(path))

        xyz = self._xyz.detach().cpu().numpy()
        normals = np.zeros_like(xyz)
        f_dc = self._features_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        f_rest = self._features_rest.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        opacities = self._opacity.detach().cpu().numpy()
        scale = self._scaling.detach().cpu().numpy()
        rotation = self._rotation.detach().cpu().numpy()

        dtype_full = [(attribute, 'f4') for attribute in self.construct_list_of_attributes()]

        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        attributes = np.concatenate((xyz, normals, f_dc, f_rest, opacities, scale, rotation), axis=1)
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el]).write(path)

    def reset_opacity(self):
        opacities_new = self.inverse_opacity_activation(torch.min(self.get_opacity, torch.ones_like(self.get_opacity)*0.01))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        self._opacity = optimizable_tensors["opacity"]

    def load_ply(self, path, use_train_test_exp = False):
        plydata = PlyData.read(path)
        if use_train_test_exp:
            exposure_file = os.path.join(os.path.dirname(path), os.pardir, os.pardir, "exposure.json")
            if os.path.exists(exposure_file):
                with open(exposure_file, "r") as f:
                    exposures = json.load(f)
                self.pretrained_exposures = {image_name: torch.FloatTensor(exposures[image_name]).requires_grad_(False).cuda() for image_name in exposures}
                print(f"Pretrained exposures loaded.")
            else:
                print(f"No exposure to be loaded at {exposure_file}")
                self.pretrained_exposures = None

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
        assert len(extra_f_names)==3*(self.max_sh_degree + 1) ** 2 - 3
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

    def replace_tensor_to_optimizer(self, tensor, name):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = self.optimizer.state.get(group['params'][0], None)
                stored_state["exp_avg"] = torch.zeros_like(tensor)
                stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def _prune_optimizer(self, mask):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter((group["params"][0][mask].requires_grad_(True)))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def prune_points(self, mask):
        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask)

        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        self.xyz_gradient_accum = self.xyz_gradient_accum[valid_points_mask]

        self.denom = self.denom[valid_points_mask]
        self.max_radii2D = self.max_radii2D[valid_points_mask]
        self.tmp_radii = self.tmp_radii[valid_points_mask]

    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            assert len(group["params"]) == 1
            extension_tensor = tensors_dict[group["name"]]
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:

                stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=0)
                stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=0)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    def densification_postfix(self, new_xyz, new_features_dc, new_features_rest, new_opacities, new_scaling, new_rotation, new_tmp_radii):
        d = {"xyz": new_xyz,
        "f_dc": new_features_dc,
        "f_rest": new_features_rest,
        "opacity": new_opacities,
        "scaling" : new_scaling,
        "rotation" : new_rotation}

        optimizable_tensors = self.cat_tensors_to_optimizer(d)
        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        self.tmp_radii = torch.cat((self.tmp_radii, new_tmp_radii))
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")

    def densify_and_split(self, grads, grad_threshold, scene_extent, N=2):
        n_init_points = self.get_xyz.shape[0]
        # Extract points that satisfy the gradient condition
        padded_grad = torch.zeros((n_init_points), device="cuda")
        padded_grad[:grads.shape[0]] = grads.squeeze()
        selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.get_scaling, dim=1).values > self.percent_dense*scene_extent)

        stds = self.get_scaling[selected_pts_mask].repeat(N,1)
        means =torch.zeros((stds.size(0), 3),device="cuda")
        samples = torch.normal(mean=means, std=stds)
        rots = build_rotation(self._rotation[selected_pts_mask]).repeat(N,1,1)
        new_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.get_xyz[selected_pts_mask].repeat(N, 1)
        new_scaling = self.scaling_inverse_activation(self.get_scaling[selected_pts_mask].repeat(N,1) / (0.8*N))
        new_rotation = self._rotation[selected_pts_mask].repeat(N,1)
        new_features_dc = self._features_dc[selected_pts_mask].repeat(N,1,1)
        new_features_rest = self._features_rest[selected_pts_mask].repeat(N,1,1)
        new_opacity = self._opacity[selected_pts_mask].repeat(N,1)
        new_tmp_radii = self.tmp_radii[selected_pts_mask].repeat(N)

        self.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacity, new_scaling, new_rotation, new_tmp_radii)

        prune_filter = torch.cat((selected_pts_mask, torch.zeros(N * selected_pts_mask.sum(), device="cuda", dtype=bool)))
        self.prune_points(prune_filter)

    def densify_and_clone(self, grads, grad_threshold, scene_extent):
        # Extract points that satisfy the gradient condition
        selected_pts_mask = torch.where(torch.norm(grads, dim=-1) >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.get_scaling, dim=1).values <= self.percent_dense*scene_extent)
        
        new_xyz = self._xyz[selected_pts_mask]
        new_features_dc = self._features_dc[selected_pts_mask]
        new_features_rest = self._features_rest[selected_pts_mask]
        new_opacities = self._opacity[selected_pts_mask]
        new_scaling = self._scaling[selected_pts_mask]
        new_rotation = self._rotation[selected_pts_mask]

        new_tmp_radii = self.tmp_radii[selected_pts_mask]

        self.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacities, new_scaling, new_rotation, new_tmp_radii)

    def densify_and_prune(self, max_grad, min_opacity, extent, max_screen_size, radii):
        grads = self.xyz_gradient_accum / self.denom
        grads[grads.isnan()] = 0.0

        self.tmp_radii = radii
        self.densify_and_clone(grads, max_grad, extent)
        self.densify_and_split(grads, max_grad, extent)

        prune_mask = (self.get_opacity < min_opacity).squeeze()
        if max_screen_size:
            big_points_vs = self.max_radii2D > max_screen_size
            big_points_ws = self.get_scaling.max(dim=1).values > 0.1 * extent
            prune_mask = torch.logical_or(torch.logical_or(prune_mask, big_points_vs), big_points_ws)
        self.prune_points(prune_mask)
        tmp_radii = self.tmp_radii
        self.tmp_radii = None

        torch.cuda.empty_cache()

    def add_densification_stats(self, viewspace_point_tensor, update_filter):
        self.xyz_gradient_accum[update_filter] += torch.norm(viewspace_point_tensor.grad[update_filter,:2], dim=-1, keepdim=True)
        self.denom[update_filter] += 1

################################################################
################################################################

    @torch.no_grad()
    def ga_refine_after_densify_loss_based(
        self,
        render_fn,
        scene,
        pipe,
        bg,
        l1_loss_fn,
        ssim_fn,
        lambda_dssim: float,

        # --- selection (percentages) ---
        select_pct: float = 0.05,
        select_mode: str = "eval_visible",
        visibility_filter=None,
        oldN_before_densify=None,

        # --- GA controls ---
        ga_generations: int = 2,
        pop_size: int = 100,

        # --- TOURNAMENT SELECTION ---
        tournament_k: int = 10,

        crossover_rate: float = 0.7,
        mutation_rate: float = 0.15,

        # --- ELITISM ---
        elite_frac: float = 0.10,   # top %10 elit (dokunulmaz)

        # --- ADAPTIVE RATES ---
        use_piecewise_rates: bool = True,
        ga_phase1: float = 0.30,
        ga_phase2: float = 0.70,
        ga_cross_start: float = 0.85,
        ga_cross_mid:   float = 0.75,
        ga_cross_end:   float = 0.65,
        ga_mut_start: float = 0.25,
        ga_mut_mid:   float = 0.15,
        ga_mut_end:   float = 0.08,

        # --- crossover ---
        crossover_type: str = "one_point",
        crossover_n_points: int = 2,  # n_point crossover için nokta sayısı

        # --- bounds (clamp YOK; bu paramlar signature'da dursun diye) ---
        opacity_bounds=(0.0, 1.0),
        clamp_log_scaling: bool = False,
        log_scaling_bounds=(-20.0, 20.0),

        # --- evaluation cameras ---
        eval_views: int = 1,
        eval_view_mode: str = "uniform_train",
        seed: int = 42,
        eval_cam_select_mode: str = "deterministic",
        restrict_to_eval_visible: bool = True,

        # ============================================================
        # ROTATING EVAL CAMERAS (NEW PARAMETER)
        # ============================================================
        # Her ga_cam_rotate_every genetik iterasyonda (generation) kamera seti
        # yeniden random seçilir. 0 veya negatif = devre dışı (orijinal sabit davranış).
        # Örnek: eval_views=6, ga_cam_rotate_every=25
        #   -> Gen 0..24:  slot_index=0 -> seed=seed+0 ile seçilen 6 kamera
        #   -> Gen 25..49: slot_index=1 -> seed=seed+1 ile seçilen 6 kamera
        #   -> Gen 50..74: slot_index=2 -> seed=seed+2 ile seçilen 6 kamera
        ga_cam_rotate_every: int = 0,

        # ============================================================
        # HISTORICAL POPULATION INIT (NEW PARAMETER)
        # ============================================================
        # Bu parametre aktifken initial population, mevcut state'i mutasyonla
        # bozmak yerine geçmiş iterasyonlardan kaydedilen gerçek gaussian
        # snapshot'larından oluşturulur.
        #
        # historical_snapshots: train.py tarafından doldurulup geçirilen liste.
        #   Her eleman: {"iter": int, "xyz": Tensor[k], "s": Tensor[k], "o": Tensor[k]}
        #   (sadece seçili idx gaussian'larının değerleri — delta DEĞİL, absolute)
        #
        # Yeterli snapshot yoksa kalan slotlar _rand_individual() ile doldurulur.
        # Snapshot'lar delta individual'a çevrilir: d_xyz = snap_xyz - current_xyz0
        historical_snapshots: list = None,

        # --- progress info ---
        progress_cur: int = 0,
        progress_total: int = 0,

        # --- timing + plotting ---
        do_timing: bool = True,
        do_plot: bool = False,
        plot_dir: str = "ga_debug",
        plot_cam_mode: str = "random_one",
        plot_cam_idx: int = 0,
        plot_max_res: int = 1024,
        plot_tag: str = "",

        wandb_run=None,
        ga_step_base: int = 0,

        # --- MEMORY MANAGEMENT ---
        clear_cache_every_n_evals: int = 2,
        reduce_pop_on_oom: bool = True,
        min_pop_size: int = 10,

        # --- VARIANT ---
        ga_variant: str = "population",   # "population" | "genetic2"
        genetic2_std_mult: float = 0.2,   # GA2'de daha lokal oynamak için önerilir (0.1~0.5)

        # --- guided gaussian selection ---
        guided_selection: bool = False,
        guided_top_q: float = 0.90,
        guided_score_pow: float = 1.0,
        guided_mix_uniform: float = 0.0,
        guided_save_error_maps: bool = False,
        guided_save_every: int = 10,
        guided_error_dir: str = "ga_guided_error_maps",
    ):
        """
        TWO MODES (same principles, same eval, same mutation/crossover operators):
        1) ga_variant="population": klasik GA (population + tournament + elitism)
        2) ga_variant="genetic2": pop yok; base'ten 2 mutation + 1 crossover üret,
        base'ten iyi olanı commit et, base güncellenir.

        NOT (ga_cam_rotate_every):
        ga_cam_rotate_every > 0 ise, her ga_cam_rotate_every generation'da bir
        kamera seti yeniden seçilir. Seçim deterministik olarak seed + slot_index
        ile yapılır; böylece aynı run iki kez çalıştırıldığında sonuçlar
        tekrarlanabilir olur.

        Not: Clamp kaldırıldı. Sadece nan_to_num ile güvenlik var.
        """
        import time
        import math
        import gc
        from typing import Dict, Tuple
        from tqdm import tqdm

        # Error-map guided pool (opsiyonel; import başarısız olursa devre dışı)
        try:
            from utils.error_map_utils import build_error_guided_pool as _build_error_pool
            _ERROR_GUIDE_AVAILABLE = True
        except ImportError:
            _ERROR_GUIDE_AVAILABLE = False

        t0 = time.time() if do_timing else None
        device = self._xyz.device

        N = int(self._xyz.shape[0])
        if N == 0:
            return {"ga_best_loss": float("inf"), "ga_best_psnr": 0.0, "ga_applied": 0.0}

        cams_local = scene.getTrainCameras()
        M = len(cams_local)
        if M == 0:
            return {"ga_best_loss": float("inf"), "ga_best_psnr": 0.0, "ga_applied": 0.0}

        # RNG on GPU
        g = torch.Generator(device=device)
        g.manual_seed(int(seed))

        # ============================================================
        # MEMORY MANAGEMENT HELPERS
        # ============================================================
        eval_counter = 0
        oom_count = 0
        current_pop_size = int(pop_size)
        current_tournament_k = int(tournament_k)

        def _clear_cache_light():
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        def _clear_cache_aggressive():
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                torch.cuda.ipc_collect()
            gc.collect()

        def _safe_del(*args):
            for v in args:
                if v is not None:
                    del v

        def _check_memory_available():
            if torch.cuda.is_available():
                allocated = torch.cuda.memory_allocated(device) / 1e9
                total = torch.cuda.get_device_properties(device).total_memory / 1e9
                free = total - allocated
                return free, allocated, total
            return 999.0, 0.0, 999.0

        def _reduce_population_on_oom():
            nonlocal current_pop_size, current_tournament_k, oom_count
            oom_count += 1
            if reduce_pop_on_oom and current_pop_size > min_pop_size:
                old = current_pop_size
                current_pop_size = max(min_pop_size, current_pop_size // 2)
                current_tournament_k = max(2, min(current_tournament_k, max(2, current_pop_size // 5)))
                print(f"\n⚠️ OOM #{oom_count}! Pop: {old}→{current_pop_size}, K→{current_tournament_k}")
                _clear_cache_aggressive()
                return True
            return False

        # ============================================================
        # LOSS/PSNR COMPUTATION (DETACHED, same principle)
        # ============================================================
        def _compute_loss_psnr_detached(cam_obj, gaussians_model):
            try:
                with torch.no_grad():
                    pkg = render_fn(cam_obj, gaussians_model, pipe, bg)

                if "render" in pkg:
                    img = pkg["render"]
                elif "rendered_image" in pkg:
                    img = pkg["rendered_image"]
                else:
                    img = None
                    for vv in pkg.values():
                        if torch.is_tensor(vv) and vv.ndim == 3:
                            img = vv
                            break
                    if img is None:
                        _safe_del(pkg)
                        return float("inf"), 0.0

                gt = cam_obj.original_image.to(device)

                img_det = img.detach()
                gt_det = gt.detach()

                Ll1 = l1_loss_fn(img_det, gt_det)
                Lssim = 1.0 - ssim_fn(img_det, gt_det)

                Ll1_val = float(Ll1.detach().item())
                Lssim_val = float(Lssim.detach().item())
                L_val = (1.0 - float(lambda_dssim)) * Ll1_val + float(lambda_dssim) * Lssim_val

                img_c = img_det.clamp(0, 1)
                gt_c = gt_det.clamp(0, 1)
                mse = torch.mean((img_c - gt_c) ** 2)
                mse_val = float(mse.detach().item())

                if (not math.isfinite(mse_val)) or mse_val <= 1e-12:
                    P = 100.0 if mse_val <= 1e-12 else 0.0
                else:
                    P = float(10.0 * math.log10(1.0 / mse_val))

                if not math.isfinite(L_val):
                    L_val = float("inf")
                if not math.isfinite(P):
                    P = 0.0

                _safe_del(pkg, img, gt, img_det, gt_det, Ll1, Lssim, img_c, gt_c, mse)
                return float(L_val), float(P)
            except Exception as e:
                print(f"❌ Error in loss computation: {e}")
                return float("inf"), 0.0

        def _safe_render_with_fallback(cam, apply_delta_fn, revert_fn):
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    apply_delta_fn()
                    L_val, P = _compute_loss_psnr_detached(cam, self)
                    revert_fn()
                    return L_val, P
                except RuntimeError as e:
                    revert_fn()
                    if "out of memory" in str(e).lower():
                        print(f"\n💥 OOM attempt {attempt+1}/{max_retries}")
                        free, alloc, total = _check_memory_available()
                        print(f"   GPU: {alloc:.2f}GB / {total:.2f}GB")
                        _clear_cache_aggressive()
                        time.sleep(0.5)
                        if attempt == max_retries - 1:
                            if _reduce_population_on_oom():
                                raise RuntimeError("OOM_REDUCE_POP")
                            raise
                    else:
                        raise

        # ============================================================
        # EVAL CAMERA SELECTION
        # ============================================================
        # _pick_eval_cam_ids: belirli bir slot_seed ile eval kameralarını seçer.
        # slot_seed = seed + slot_index, böylece her rotate döneminde
        # farklı ama tekrarlanabilir bir kamera seti elde edilir.
        def _pick_eval_cam_ids_for_slot(slot_seed: int):
            """
            Verilen slot_seed ile eval kameralarını seç ve liste olarak döndür.

            eval_cam_select_mode değerlerine göre davranış:
              "random_one" / "one_random" / "rand1"
                  → 1 adet random kamera (eski davranış)
              "random" / "random_n"
                  → eval_views adet random kamera, tekrarsız (replacement=False)
                  → slot_seed değişince farklı ama tekrarlanabilir set
              "uniform"
                  → kameraları eşit aralıklarla deterministik seç
                  → rotate aktifken slot_seed ile offset kaydırılır
            """
            slot_g = torch.Generator(device=device)
            slot_g.manual_seed(int(slot_seed))

            mode = str(eval_cam_select_mode).lower()
            if M <= 0:
                return []

            # ── Sadece 1 random kamera ──
            if mode in ["random_one", "one_random", "rand1"]:
                rid = int(torch.randint(0, M, (1,), generator=slot_g, device=device).item())
                return [rid]

            m = min(int(eval_views), M)
            if m <= 0:
                return []

            # ── eval_views adet random kamera, tekrarsız ──
            # "random" artık eval_views kadar kamera seçiyor
            if mode in ["random", "random_n"]:
                perm = torch.randperm(M, generator=slot_g, device=device)
                return perm[:m].tolist()

            # ── Uniform deterministik seçim ──
            # slot_seed'den tamamen bağımsız: her zaman aynı kamera seti.
            # ga_cam_rotate_every aktif olsa bile uniform modda kameralar değişmez.
            if mode in ["uniform", "uniform_train"]:
                if m == 1:
                    return [M // 2]
                step = max(1, (M - 1) // (m - 1))
                return [min(i * step, M - 1) for i in range(m)]

            # ── Fallback: eval_views adet random ──
            perm = torch.randperm(M, generator=slot_g, device=device)
            return perm[:m].tolist()

        # İlk slot (slot_index=0) için kamera setini seç — başlangıç noktası
        _rotate_enabled = int(ga_cam_rotate_every) > 0
        _rotate_every   = int(ga_cam_rotate_every) if _rotate_enabled else 0

        # Başlangıç kamera seti: slot 0
        fixed_eval_cam_ids = _pick_eval_cam_ids_for_slot(int(seed) + 0)
        fixed_eval_cam_ids = [int(c) for c in fixed_eval_cam_ids]
        eval_cam_id_list = fixed_eval_cam_ids  # başlangıçta slot-0 seti aktif
        print(f"[GA] Initial eval cams (slot=0): {fixed_eval_cam_ids}")
        if _rotate_enabled:
            print(f"[GA] Camera rotation ENABLED: new set every {_rotate_every} generations")

        if len(eval_cam_id_list) == 0:
            return {"ga_best_loss": float("inf"), "ga_best_psnr": 0.0, "ga_applied": 0.0}

        def _extract_render_image(pkg):
            if "render" in pkg:
                return pkg["render"]
            if "rendered_image" in pkg:
                return pkg["rendered_image"]

            for vv in pkg.values():
                if torch.is_tensor(vv) and vv.ndim == 3:
                    return vv
            return None

        def _compute_error_map(img, gt):
            err = (img.detach() - gt.detach()).abs().mean(dim=0)  # [H, W]
            err = torch.nan_to_num(err, nan=0.0, posinf=0.0, neginf=0.0)
            return err

        def _project_xyz_to_image(cam, xyz):
            H = int(cam.image_height)
            W = int(cam.image_width)

            ones = torch.ones((xyz.shape[0], 1), device=xyz.device, dtype=xyz.dtype)
            xyz_h = torch.cat([xyz, ones], dim=1)  # [N, 4]

            full_proj = cam.full_proj_transform.to(device=xyz.device, dtype=xyz.dtype)
            clip = xyz_h @ full_proj.transpose(0, 1)  # [N, 4]

            w = clip[:, 3]
            valid_w = torch.abs(w) > 1e-8
            w_safe = torch.where(valid_w, w, torch.ones_like(w))

            ndc = clip[:, :3] / w_safe.unsqueeze(1)
            x_ndc = ndc[:, 0]
            y_ndc = ndc[:, 1]

            u = ((x_ndc + 1.0) * 0.5 * (W - 1)).round().long()
            v = ((1.0 - (y_ndc + 1.0) * 0.5) * (H - 1)).round().long()

            valid = valid_w & (u >= 0) & (u < W) & (v >= 0) & (v < H)
            return u, v, valid

        def _compute_guided_scores_from_cam_list(cam_id_list):
            gauss_scores = torch.zeros((N,), device=device, dtype=torch.float32)
            xyz_det = self._xyz.detach()

            for ci in cam_id_list:
                cam = cams_local[int(ci)]
                with torch.no_grad():
                    pkg = render_fn(cam, self, pipe, bg)

                img = _extract_render_image(pkg)
                if img is None:
                    _safe_del(pkg)
                    continue

                gt = cam.original_image.to(device)
                err_map = _compute_error_map(img, gt)

                thr = torch.quantile(err_map.flatten(), float(guided_top_q))
                high_mask = err_map >= thr

                u, v, valid = _project_xyz_to_image(cam, xyz_det)
                valid_idx = torch.where(valid)[0]
                if valid_idx.numel() > 0:
                    uu = u[valid_idx]
                    vv = v[valid_idx]

                    high_idx_mask = high_mask[vv, uu]
                    chosen_idx = valid_idx[high_idx_mask]

                    if chosen_idx.numel() > 0:
                        chosen_u = u[chosen_idx]
                        chosen_v = v[chosen_idx]
                        chosen_scores = err_map[chosen_v, chosen_u].float()
                        gauss_scores[chosen_idx] += chosen_scores

                _safe_del(pkg, img, gt, err_map, high_mask, u, v, valid, valid_idx)

            gauss_scores = torch.nan_to_num(gauss_scores, nan=0.0, posinf=0.0, neginf=0.0)
            return gauss_scores

        def _save_guided_error_maps_if_needed(gen_idx: int, cam_id_list):
            if not bool(guided_selection):
                return
            if not bool(guided_save_error_maps):
                return

            every = max(1, int(guided_save_every))
            if int(gen_idx) <= 0:
                return
            if (int(gen_idx) % every) != 0:
                return

            tag_name = str(plot_tag).strip() if str(plot_tag).strip() else "ga"
            out_dir = os.path.join(str(plot_dir), str(guided_error_dir), tag_name)
            os.makedirs(out_dir, exist_ok=True)

            for ci in cam_id_list:
                cam = cams_local[int(ci)]
                with torch.no_grad():
                    pkg = render_fn(cam, self, pipe, bg)

                img = _extract_render_image(pkg)
                if img is None:
                    _safe_del(pkg)
                    continue

                gt = cam.original_image.to(device)
                err_map = _compute_error_map(img, gt)

                thr = torch.quantile(err_map.flatten(), float(guided_top_q))
                high_mask = (err_map >= thr).float().unsqueeze(0)  # [1, H, W]

                masked_gt = gt.detach().clamp(0.0, 1.0) * high_mask
                out_np = (masked_gt.permute(1, 2, 0).contiguous().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)

                save_name = f"{tag_name}_gen_{int(gen_idx):04d}_cam_{int(ci):03d}.png"
                Image.fromarray(out_np).save(os.path.join(out_dir, save_name))

                _safe_del(pkg, img, gt, err_map, high_mask, masked_gt)

        # ============================================================
        # UNION VISIBILITY — başlangıç slot kameralarına göre hesaplanır.
        # Kamera seti dönerken visibility'yi yeniden hesaplamıyoruz;
        # gaussian seçim havuzu bu ilk hesaplama üzerinden sabit kalır.
        # ============================================================
        eval_union_vis = None
        for ci in eval_cam_id_list:
            viewpoint_cam = cams_local[int(ci)]
            with torch.no_grad():
                pkg = render_fn(viewpoint_cam, self, pipe, bg)
            vv = pkg.get("visibility_filter", None)
            if vv is None:
                _safe_del(pkg)
                continue

            vv = vv.detach().clone().to(device=device).reshape(-1).bool()
            if eval_union_vis is None:
                eval_union_vis = vv
            else:
                if vv.numel() != eval_union_vis.numel():
                    nmin = min(vv.numel(), eval_union_vis.numel())
                    eval_union_vis[:nmin] |= vv[:nmin]
                    if vv.numel() > eval_union_vis.numel():
                        eval_union_vis = torch.cat([eval_union_vis[:nmin], vv[nmin:]], dim=0)
                else:
                    eval_union_vis |= vv

            _safe_del(pkg, vv)

        if eval_union_vis is None:
            eval_union_vis = torch.ones((int(self._xyz.shape[0]),), dtype=torch.bool, device=device)

        _clear_cache_aggressive()

        # ============================================================
        # BUILD INDEX POOL (same principle)
        # ============================================================
        if select_mode == "eval_visible":
            pool = torch.where(eval_union_vis)[0]
        elif select_mode == "visible" and visibility_filter is not None:
            pool = torch.where(visibility_filter.to(device))[0]
        elif select_mode == "new_only" and oldN_before_densify is not None:
            oldN = int(oldN_before_densify)
            if oldN >= N:
                return {"ga_best_loss": float("inf"), "ga_best_psnr": 0.0, "ga_applied": 0.0}
            pool = torch.arange(oldN, N, device=device)
        else:
            pool = torch.arange(N, device=device)

        if restrict_to_eval_visible:
            pool = pool[eval_union_vis[pool]]

        if pool.numel() == 0:
            return {"ga_best_loss": float("inf"), "ga_best_psnr": 0.0, "ga_applied": 0.0}

        k = max(1, int(round(float(select_pct) * float(pool.numel()))))
        k = min(k, int(pool.numel()))

        if not bool(guided_selection):
            perm = torch.randperm(pool.numel(), generator=g, device=device)
            idx = pool[perm[:k]]
        else:
            guided_scores = _compute_guided_scores_from_cam_list(eval_cam_id_list)
            guided_scores_pool = guided_scores[pool].float()
            guided_scores_pool = torch.nan_to_num(
                guided_scores_pool, nan=0.0, posinf=0.0, neginf=0.0
            )

            if float(guided_score_pow) != 1.0:
                guided_scores_pool = guided_scores_pool.clamp_min(0.0).pow(float(guided_score_pow))

            if float(guided_mix_uniform) > 0.0 and guided_scores_pool.numel() > 0:
                mix_w = float(guided_mix_uniform)
                mean_val = guided_scores_pool.mean()
                guided_scores_pool = (1.0 - mix_w) * guided_scores_pool + mix_w * mean_val

            positive_local = torch.where(guided_scores_pool > 0)[0]

            if positive_local.numel() == 0:
                print("[GA] Guided selection fallback -> random (no positive guided scores found)")
                perm = torch.randperm(pool.numel(), generator=g, device=device)
                idx = pool[perm[:k]]
            else:
                if positive_local.numel() >= k:
                    pos_scores = guided_scores_pool[positive_local]
                    pos_scores = pos_scores / pos_scores.sum().clamp_min(1e-12)
                    chosen_local = positive_local[
                        torch.multinomial(pos_scores, num_samples=k, replacement=False)
                    ]
                    idx = pool[chosen_local]
                else:
                    chosen_local = positive_local

                    remaining_mask = torch.ones((pool.numel(),), dtype=torch.bool, device=device)
                    remaining_mask[chosen_local] = False
                    remaining_local = torch.where(remaining_mask)[0]

                    need = k - chosen_local.numel()
                    if remaining_local.numel() > 0 and need > 0:
                        perm_rem = torch.randperm(remaining_local.numel(), generator=g, device=device)
                        fill_local = remaining_local[perm_rem[:min(need, remaining_local.numel())]]
                        chosen_local = torch.cat([chosen_local, fill_local], dim=0)

                    idx = pool[chosen_local[:k]]

            print(f"[GA] Guided selection active | selected={int(idx.numel())} / pool={int(pool.numel())}")

        # ============================================================
        # ERROR-MAP GUIDED POOL
        # ============================================================
        if _ERROR_GUIDE_AVAILABLE:
            try:
                _error_pool = _build_error_pool(
                    gaussians        = self,
                    render_fn        = render_fn,
                    cams_local       = cams_local,
                    eval_cam_id_list = eval_cam_id_list,
                    pipe             = pipe,
                    bg               = bg,
                    top_k_ratio      = float(getattr(
                                           self, "_ga_error_top_k_ratio", 0.30)),
                    blur_sigma       = float(getattr(
                                           self, "_ga_error_blur_sigma", 2.0)),
                    export_dir       = str(plot_dir),
                    gen_idx          = int(progress_cur),
                    export_every     = int(getattr(
                                           self, "_ga_error_export_every", 20)),
                    device           = device,
                )
                if _error_pool is not None and _error_pool.numel() > 0:
                    idx = _error_pool.to(device=device, dtype=torch.long)
                    k   = int(idx.shape[0])
                    print(f"[ErrorMapGuide] ✅ Guided pool aktif: {k} Gaussian seçildi")
                else:
                    print("[ErrorMapGuide] ⚠️  Guided pool None/boş, orijinal rastgele idx kullanılıyor")
            except Exception as _eg_exc:
                print(f"[ErrorMapGuide] ⚠️  Hata ({_eg_exc}), orijinal idx korunuyor")

        # ============================================================
        # SNAPSHOT ORIGINALS (DETACHED)
        # ============================================================
        xyz0 = self._xyz[idx].detach().clone()
        s0   = self._scaling[idx].detach().clone() if hasattr(self, "_scaling") else None
        o0   = self._opacity[idx].detach().clone() if hasattr(self, "_opacity") else None

        extent = float(getattr(scene, "cameras_extent", 1.0))

        # prealloc noise (used by mutation)
        _xyz_noise = torch.zeros((k, 3), device=device, dtype=xyz0.dtype)
        _s_noise = torch.zeros(s0.shape, device=device, dtype=s0.dtype) if s0 is not None else None
        _o_noise = torch.zeros(o0.shape, device=device, dtype=o0.dtype) if o0 is not None else None

        # ============================================================
        # SIGMA CALCULATION
        # ============================================================
        def _safe_std(x: torch.Tensor, dim=0, eps=1e-8):
            x2 = torch.nan_to_num(x.detach().clone(), nan=0.0, posinf=0.0, neginf=0.0).float()
            s = x2.std(dim=dim, unbiased=False)
            s = torch.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0)
            _safe_del(x2)
            return s.clamp_min(eps)

        sigma_xyz_gpu = _safe_std(xyz0, dim=0).view(1, 3).expand(k, 3).to(device=device, dtype=xyz0.dtype)
        sigma_s_gpu  = _safe_std(s0,  dim=0).to(device=device, dtype=s0.dtype) if s0 is not None else None
        sigma_o_gpu  = _safe_std(o0,  dim=0).to(device=device, dtype=o0.dtype) if o0 is not None else None

        # ============================================================
        # GRADIENT-AWARE u_i
        # ============================================================
        print("🧬 Computing gradient-aware mutation strengths...")
        u_xyz_gpu = torch.ones((k,), device=device, dtype=torch.float32) * 0.5
        u_scaling_gpu = torch.ones((k,), device=device, dtype=torch.float32) * 0.5
        u_opacity_gpu = torch.ones((k,), device=device, dtype=torch.float32) * 0.5

        # xyz
        if hasattr(self, "xyz_gradient_accum") and hasattr(self, "denom"):
            acc = getattr(self, "xyz_gradient_accum")
            den = getattr(self, "denom")
            if torch.is_tensor(acc) and torch.is_tensor(den) and acc.shape[0] == N:
                acc_i = acc[idx].detach().clone()
                den_i = den[idx].detach().clone()
                den_i = torch.nan_to_num(den_i, nan=1.0, posinf=1.0, neginf=1.0).clamp_min(1e-8)
                if acc_i.ndim == 2 and acc_i.shape[1] == 3:
                    gmag = torch.linalg.norm(acc_i / den_i, dim=1)
                else:
                    gmag = (acc_i / den_i).view(-1)
                gmag = torch.nan_to_num(gmag, nan=0.0, posinf=0.0, neginf=0.0)
                h = torch.log1p(gmag)
                mu = h.mean()
                sd = h.std(unbiased=False)
                sd = torch.nan_to_num(sd, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(1e-8)
                z = (h - mu) / sd
                u_xyz_gpu = torch.sigmoid(z).to(device=device, dtype=torch.float32)
                u_xyz_gpu = torch.nan_to_num(u_xyz_gpu, nan=0.5, posinf=1.0, neginf=0.0)
                _safe_del(acc_i, den_i, gmag, h, mu, sd, z)

        # scaling
        if hasattr(self, "scaling_gradient_accum") and hasattr(self, "denom"):
            acc_s = getattr(self, "scaling_gradient_accum")
            den = getattr(self, "denom")
            if torch.is_tensor(acc_s) and torch.is_tensor(den) and acc_s.shape[0] == N:
                acc_si = acc_s[idx].detach().clone()
                den_i = den[idx].detach().clone()
                den_i = torch.nan_to_num(den_i, nan=1.0, posinf=1.0, neginf=1.0).clamp_min(1e-8)
                if acc_si.ndim == 2 and acc_si.shape[1] == 3:
                    gmag_s = torch.linalg.norm(acc_si / den_i, dim=1)
                else:
                    gmag_s = (acc_si / den_i).view(-1)
                gmag_s = torch.nan_to_num(gmag_s, nan=0.0, posinf=0.0, neginf=0.0)
                h_s = torch.log1p(gmag_s)
                mu_s = h_s.mean()
                sd_s = h_s.std(unbiased=False)
                sd_s = torch.nan_to_num(sd_s, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(1e-8)
                z_s = (h_s - mu_s) / sd_s
                u_scaling_gpu = torch.sigmoid(z_s).to(device=device, dtype=torch.float32)
                u_scaling_gpu = torch.nan_to_num(u_scaling_gpu, nan=0.5, posinf=1.0, neginf=0.0)
                _safe_del(acc_si, den_i, gmag_s, h_s, mu_s, sd_s, z_s)

        # opacity
        if hasattr(self, "opacity_gradient_accum") and hasattr(self, "denom"):
            acc_o = getattr(self, "opacity_gradient_accum")
            den = getattr(self, "denom")
            if torch.is_tensor(acc_o) and torch.is_tensor(den) and acc_o.shape[0] == N:
                acc_oi = acc_o[idx].detach().clone()
                den_i = den[idx].detach().clone()
                den_i = torch.nan_to_num(den_i, nan=1.0, posinf=1.0, neginf=1.0).clamp_min(1e-8)
                gmag_o = (acc_oi / den_i).view(-1)
                gmag_o = torch.nan_to_num(gmag_o, nan=0.0, posinf=0.0, neginf=0.0)
                h_o = torch.log1p(gmag_o.abs())
                mu_o = h_o.mean()
                sd_o = h_o.std(unbiased=False)
                sd_o = torch.nan_to_num(sd_o, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(1e-8)
                z_o = (h_o - mu_o) / sd_o
                u_opacity_gpu = torch.sigmoid(z_o).to(device=device, dtype=torch.float32)
                u_opacity_gpu = torch.nan_to_num(u_opacity_gpu, nan=0.5, posinf=1.0, neginf=0.0)
                _safe_del(acc_oi, den_i, gmag_o, h_o, mu_o, sd_o, z_o)

        # ============================================================
        # SETUP PURE PYTORCH ZERO-ALLOC MUTATION BUFFERS
        # ============================================================
        print("🔧 Setting up PURE PYTORCH zero-allocation mutation...")

        u_xyz = u_xyz_gpu.detach()
        u_scaling = u_scaling_gpu.detach()
        u_opacity = u_opacity_gpu.detach()

        sigma_xyz_scaled = (sigma_xyz_gpu * extent).detach()
        sigma_s = sigma_s_gpu.detach() if sigma_s_gpu is not None else None
        sigma_o = sigma_o_gpu.detach() if sigma_o_gpu is not None else None

        del u_xyz_gpu, u_scaling_gpu, u_opacity_gpu, sigma_xyz_gpu, sigma_s_gpu, sigma_o_gpu
        _clear_cache_aggressive()

        has_s = s0 is not None
        has_o = o0 is not None
        s_shape = tuple(s0.shape) if has_s else None
        o_shape = tuple(o0.shape) if has_o else None

        print(f"   Shapes: k={k}, xyz=(k,3), s={s_shape}, o={o_shape}")

        # prealloc masks+buffers
        _xyz_mask = torch.zeros((k, 3), device=device, dtype=torch.bool)
        _xyz_rand = torch.zeros((k, 3), device=device, dtype=xyz0.dtype)
        _xyz_amp = torch.zeros((k, 3), device=device, dtype=xyz0.dtype)
        _xyz_delta = torch.zeros((k, 3), device=device, dtype=xyz0.dtype)

        if has_s:
            _s_mask = torch.zeros(s_shape, device=device, dtype=torch.bool)
            _s_rand = torch.zeros(s_shape, device=device, dtype=s0.dtype)
            _s_amp = torch.zeros(s_shape, device=device, dtype=s0.dtype)
            _s_delta = torch.zeros(s_shape, device=device, dtype=s0.dtype)

        if has_o:
            _o_mask = torch.zeros(o_shape, device=device, dtype=torch.bool)
            _o_rand = torch.zeros(o_shape, device=device, dtype=o0.dtype)
            _o_amp = torch.zeros(o_shape, device=device, dtype=o0.dtype)
            _o_delta = torch.zeros(o_shape, device=device, dtype=o0.dtype)

        # ----------------- MUTATION OPERATORS -----------------
        def _mut_xyz_inplace(x: torch.Tensor, mut_rate: float, std_mult: float = 1.0):
            if mut_rate <= 0.0:
                return
            torch.rand((k, 3), device=device, generator=g, out=_xyz_rand)
            torch.lt(_xyz_rand, float(mut_rate), out=_xyz_mask)
            if not _xyz_mask.any():
                return
            torch.randn((k, 3), device=device, generator=g, out=_xyz_noise)

            if sigma_xyz_scaled.ndim == 2 and sigma_xyz_scaled.shape[0] == 1:
                _xyz_amp.copy_(sigma_xyz_scaled.expand(k, 3))
            else:
                _xyz_amp.copy_(sigma_xyz_scaled)

            _xyz_amp.mul_(float(std_mult))
            _xyz_amp.mul_(u_xyz.view(k, 1))

            _xyz_delta.copy_(_xyz_noise)
            _xyz_delta.mul_(_xyz_amp)
            _xyz_delta.mul_(0.1)
            _xyz_delta.mul_(_xyz_mask.to(dtype=x.dtype))

            x.add_(_xyz_delta)
            x.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)

        def _mut_s_inplace(x: torch.Tensor, mut_rate: float, std_mult: float = 1.0):
            if (not has_s) or sigma_s is None or mut_rate <= 0.0:
                return
            torch.rand(s_shape, device=device, generator=g, out=_s_rand)
            torch.lt(_s_rand, float(mut_rate), out=_s_mask)
            if not _s_mask.any():
                return
            torch.randn(s_shape, device=device, generator=g, out=_s_noise)

            s_nd = len(s_shape)
            s_is_k3 = (s_nd == 2 and s_shape[0] == k and s_shape[1] == 3)
            s_is_k1 = (s_nd == 2 and s_shape[0] == k and s_shape[1] == 1)
            s_is_k  = (s_nd == 1 and s_shape[0] == k)

            if sigma_s.ndim == 0:
                _s_amp.fill_(float(sigma_s.item()))
            elif sigma_s.ndim == 1:
                if sigma_s.numel() == 1:
                    _s_amp.fill_(float(sigma_s.item()))
                elif sigma_s.numel() == 3 and s_is_k3:
                    _s_amp.copy_(sigma_s.view(1, 3).expand(k, 3))
                elif sigma_s.numel() == k and (s_is_k1 or s_is_k):
                    _s_amp.copy_(sigma_s.view(k, 1) if s_is_k1 else sigma_s.view(k))
                else:
                    _s_amp.fill_(float(sigma_s.mean().item()))
            elif sigma_s.ndim == 2:
                if sigma_s.shape[0] == 1 and sigma_s.shape[1] == 3 and s_is_k3:
                    _s_amp.copy_(sigma_s.expand(k, 3))
                elif sigma_s.shape[0] == k and s_is_k3 and sigma_s.shape[1] == 3:
                    _s_amp.copy_(sigma_s)
                elif sigma_s.shape[0] == k and s_is_k1 and sigma_s.shape[1] == 1:
                    _s_amp.copy_(sigma_s)
                else:
                    _s_amp.fill_(float(sigma_s.mean().item()))
            else:
                _s_amp.fill_(float(sigma_s.mean().item()))

            _s_amp.mul_(float(std_mult))
            if s_is_k3 or s_is_k1:
                _s_amp.mul_(u_scaling.view(k, 1))
            elif s_is_k:
                _s_amp.mul_(u_scaling)
            else:
                _s_amp.mul_(float(u_scaling.mean().item()))

            _s_delta.copy_(_s_noise)
            _s_delta.mul_(_s_amp)
            _s_delta.mul_(0.1)
            _s_delta.mul_(_s_mask.to(dtype=x.dtype))

            x.add_(_s_delta)
            x.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)

        def _mut_o_inplace(x: torch.Tensor, mut_rate: float, std_mult: float = 1.0):
            if (not has_o) or sigma_o is None or mut_rate <= 0.0:
                return
            torch.rand(o_shape, device=device, generator=g, out=_o_rand)
            torch.lt(_o_rand, float(mut_rate), out=_o_mask)
            if not _o_mask.any():
                return
            torch.randn(o_shape, device=device, generator=g, out=_o_noise)

            sigma_flat = sigma_o.flatten()
            if sigma_flat.numel() == 1:
                _o_amp.fill_(float(sigma_flat.item()))
            else:
                if len(o_shape) == 2:
                    _o_amp.copy_(sigma_flat.view(k, 1))
                else:
                    _o_amp.copy_(sigma_flat)

            _o_amp.mul_(float(std_mult))
            if len(o_shape) == 2:
                _o_amp.mul_(u_opacity.view(k, 1))
            else:
                _o_amp.mul_(u_opacity)

            _o_delta.copy_(_o_noise)
            _o_delta.mul_(_o_amp)
            _o_delta.mul_(0.1)
            _o_delta.mul_(_o_mask.to(dtype=x.dtype))

            x.add_(_o_delta)
            x.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)

        # ============================================================
        # APPLY/REVERT
        # ============================================================
        idx_long = idx.to(device=device, dtype=torch.long)

        def _apply_deltas(d: Dict[str, torch.Tensor]) -> None:
            new_xyz = torch.nan_to_num(
                (xyz0 + d["d_xyz"]).to(dtype=self._xyz.dtype, device=device),
                nan=0.0, posinf=0.0, neginf=0.0
            )
            self._xyz.data.index_copy_(0, idx_long, new_xyz)

            if (s0 is not None) and ("d_s" in d):
                new_s = torch.nan_to_num(
                    (s0 + d["d_s"]).to(dtype=self._scaling.dtype, device=device),
                    nan=0.0, posinf=0.0, neginf=0.0
                )
                self._scaling.data.index_copy_(0, idx_long, new_s)

            if (o0 is not None) and ("d_o" in d):
                new_o = torch.nan_to_num(
                    (o0 + d["d_o"]).to(dtype=self._opacity.dtype, device=device),
                    nan=0.0, posinf=0.0, neginf=0.0
                )
                self._opacity.data.index_copy_(0, idx_long, new_o)

        def _revert() -> None:
            self._xyz.data.index_copy_(0, idx_long, xyz0.to(dtype=self._xyz.dtype, device=device))
            if s0 is not None:
                self._scaling.data.index_copy_(0, idx_long, s0.to(dtype=self._scaling.dtype, device=device))
            if o0 is not None:
                self._opacity.data.index_copy_(0, idx_long, o0.to(dtype=self._opacity.dtype, device=device))

        # ============================================================
        # LOSS+PSNR for selected cams and one individual
        # ============================================================
        def _compute_loss_psnr_for_cam(ci, ind) -> Tuple[float, float]:
            cam_list = ci if isinstance(ci, (list, tuple)) else [int(ci)]
            if len(cam_list) == 0:
                return float("inf"), 0.0

            total_L = 0.0
            total_P = 0.0
            for one_ci in cam_list:
                cam = cams_local[int(one_ci)]
                L, P = _safe_render_with_fallback(
                    cam,
                    lambda: _apply_deltas(ind),
                    _revert
                )
                total_L += L
                total_P += P

            m_ = float(len(cam_list))
            return total_L / m_, total_P / m_

        # ============================================================
        # PIECEWISE RATES
        # ============================================================
        if use_piecewise_rates:
            if not (0.0 < float(ga_phase1) < float(ga_phase2) < 1.0):
                raise ValueError("Expected 0 < ga_phase1 < ga_phase2 < 1")

        def _piecewise_rates(gen: int, total_gens: int):
            t = gen / max(1, (total_gens - 1))
            p1 = float(ga_phase1)
            p2 = float(ga_phase2)
            if t < p1:
                return float(ga_mut_start), float(ga_cross_start)
            elif t < p2:
                return float(ga_mut_mid), float(ga_cross_mid)
            else:
                return float(ga_mut_end), float(ga_cross_end)

        # ============================================================
        # INDIVIDUAL OPS
        # ============================================================
        def _make_zero_ind() -> Dict[str, torch.Tensor]:
            d = {"d_xyz": torch.zeros((k, 3), device=device, dtype=xyz0.dtype)}
            if has_s:
                d["d_s"] = torch.zeros(s_shape, device=device, dtype=s0.dtype)
            if has_o:
                d["d_o"] = torch.zeros(o_shape, device=device, dtype=o0.dtype)
            return d

        def _clone_ind(ind: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
            return {kk: vv.clone() for kk, vv in ind.items()}

        def _mutate_inplace_dict(d: Dict[str, torch.Tensor], mr: float, std_mult: float = 1.0) -> Dict[str, torch.Tensor]:
            _mut_xyz_inplace(d["d_xyz"], float(mr), std_mult=float(std_mult))
            if has_s and ("d_s" in d):
                _mut_s_inplace(d["d_s"], float(mr), std_mult=float(std_mult))
            if has_o and ("d_o" in d):
                _mut_o_inplace(d["d_o"], float(mr), std_mult=float(std_mult))
            return d

        def _mutate(d: Dict[str, torch.Tensor], mr: float, std_mult: float = 1.0) -> Dict[str, torch.Tensor]:
            return _mutate_inplace_dict(d, mr, std_mult=std_mult)

        # --- crossover operators ---
        def _gauss_uniform_crossover(p1, p2, prob: float = 0.5):
            child1, child2 = {}, {}
            base_mask = (torch.rand((k, 1), device=device, generator=g) < float(prob))
            for kk in p1.keys():
                a = p1[kk]
                b = p2[kk]
                if (a.shape != b.shape) or (a.ndim < 1) or (a.shape[0] != k):
                    child1[kk] = a.clone()
                    child2[kk] = b.clone()
                    continue
                if a.ndim == 1:
                    m = base_mask.view(k)
                else:
                    m = base_mask.view(k, *([1] * (a.ndim - 1)))
                child1[kk] = torch.where(m, a, b).clone()
                child2[kk] = torch.where(m, b, a).clone()
            del base_mask
            return child1, child2

        def _one_point_crossover(p1, p2):
            if k <= 1:
                child1 = {}
                child2 = {}
                for kk in p1.keys():
                    child1[kk] = (0.5 * (p1[kk] + p2[kk])).detach().clone()
                    child2[kk] = child1[kk].detach().clone()
                return child1, child2

            cp = int(torch.randint(1, k, (1,), generator=g, device=device).item())
            child1 = {}
            child2 = {}
            for kk in p1.keys():
                a = p1[kk]
                b = p2[kk]
                if a.ndim >= 1 and a.shape[0] == k and b.ndim >= 1 and b.shape[0] == k:
                    child1[kk] = torch.cat([a[:cp].clone(), b[cp:].clone()], dim=0)
                    child2[kk] = torch.cat([b[:cp].clone(), a[cp:].clone()], dim=0)
                else:
                    child1[kk] = a.clone()
                    child2[kk] = b.clone()
            return child1, child2

        def _n_point_crossover(p1, p2, n_points: int):
            """
            N-point crossover: gaussian dizisi (k adet) üzerinde n_points adet
            rastgele kesim noktası seçilir. Bölümler sırayla iki ebeveyn arasında
            değiştirilir.

            Örnek n_points=3, k=10, kesimler=[2,5,8]:
              child1 = p1[0:2] | p2[2:5] | p1[5:8] | p2[8:10]
              child2 = p2[0:2] | p1[2:5] | p2[5:8] | p1[8:10]
            """
            if k <= 1 or n_points <= 0:
                return _one_point_crossover(p1, p2)

            # En fazla k-1 nokta seçilebilir
            actual_n = min(n_points, k - 1)

            # Rastgele kesim noktaları (sıralı, tekrarsız)
            perm = torch.randperm(k - 1, generator=g, device=device)[:actual_n]
            cut_points = sorted((perm + 1).tolist())  # [1, k-1] aralığında

            # Segment maski: her gaussian için hangi ebeveynden alınacağı
            # segment 0 → p1, segment 1 → p2, segment 2 → p1, ...
            mask = torch.zeros(k, dtype=torch.bool, device=device)
            use_p2 = False
            prev = 0
            for cp in cut_points:
                if use_p2:
                    mask[prev:cp] = True
                prev = cp
                use_p2 = not use_p2
            if use_p2:
                mask[prev:] = True

            child1 = {}
            child2 = {}
            for kk in p1.keys():
                a = p1[kk]
                b = p2[kk]
                if a.ndim >= 1 and a.shape[0] == k and b.ndim >= 1 and b.shape[0] == k:
                    m = mask.view(k, *([1] * (a.ndim - 1)))
                    child1[kk] = torch.where(m, b, a).clone()
                    child2[kk] = torch.where(m, a, b).clone()
                else:
                    child1[kk] = a.clone()
                    child2[kk] = b.clone()
            return child1, child2

        def _mean_crossover(p1, p2):
            child1 = {}
            child2 = {}
            for kk in p1.keys():
                noise1 = torch.randn_like(p1[kk], generator=g) * 0.1
                child1[kk] = (0.5 * (p1[kk] + p2[kk]) + noise1 * _safe_std(p1[kk])).clone()
                noise2 = torch.randn_like(p2[kk], generator=g) * 0.1
                child2[kk] = (0.5 * (p1[kk] + p2[kk]) + noise2 * _safe_std(p2[kk])).clone()
                del noise1, noise2
            return child1, child2

        def _do_crossover(p1, p2):
            ct = str(crossover_type).lower()
            if ct in ["uniform", "gauss_uniform", "gaussian_uniform"]:
                return _gauss_uniform_crossover(p1, p2, prob=0.5)
            if ct == "one_point":
                return _one_point_crossover(p1, p2)
            if ct in ["n_point", "npoint", "multi_point"]:
                n = max(1, int(crossover_n_points))
                return _n_point_crossover(p1, p2, n)
            if ct == "mean":
                return _mean_crossover(p1, p2)
            return _gauss_uniform_crossover(p1, p2, prob=0.5)

        # rebase helper
        def _sub_ind(a: Dict[str, torch.Tensor], b: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
            return {kk: (a[kk] - b[kk]).detach().clone() for kk in a.keys()}

        # ============================================================
        # TOURNAMENT SELECTION
        # ============================================================
        def _tournament_selection(scored_population, k_tournament):
            tournament_size = min(int(k_tournament), len(scored_population))
            tournament_size = max(2, tournament_size)

            picks = torch.randint(
                0, len(scored_population),
                (tournament_size,),
                generator=g,
                device=device
            ).tolist()

            best_loss_local = float("inf")
            best_ind_local = None
            for j in picks:
                L, P, ind = scored_population[j]
                if L < best_loss_local:
                    best_loss_local = L
                    best_ind_local = ind
            return best_ind_local

        # ============================================================
        # PRINT START
        # ============================================================
        free_mem, alloc_mem, total_mem = _check_memory_available()
        print(f"\n🧬 GA Start:")
        print(f"   Variant: {str(ga_variant)}")
        print(f"   Generations: {int(ga_generations)}")
        print(f"   Selected Gaussians: {k}")
        print(f"   GPU: {alloc_mem:.2f}GB / {total_mem:.2f}GB")
        if _rotate_enabled:
            print(f"   Cam rotate: every {_rotate_every} gens")

        # ============================================================
        # HELPER: kamera setini generation indexine göre belirle
        # ============================================================
        def _get_cam_ids_for_gen(gen_idx: int):
            """
            ga_cam_rotate_every > 0 ise her 'ga_cam_rotate_every' gen'de
            yeni bir kamera seti döner; aksi halde başlangıçta seçilen
            sabit kamera seti kullanılır.
            """
            if not _rotate_enabled:
                return fixed_eval_cam_ids  # sabit, orijinal davranış

            slot_index = int(gen_idx) // _rotate_every
            slot_seed  = int(seed) + slot_index
            new_cams   = [int(c) for c in _pick_eval_cam_ids_for_slot(slot_seed)]

            # Slot sınırında log bas — gerçekten değişti mi kontrol et
            if int(gen_idx) % _rotate_every == 0:
                actually_changed = (new_cams != fixed_eval_cam_ids)
                if actually_changed:
                    print(f"\n🔄 [GA] Gen {gen_idx}: kamera seti değişti "
                          f"(slot={slot_index}, seed={slot_seed}) -> {new_cams}")
                else:
                    print(f"\n🔒 [GA] Gen {gen_idx}: slot={slot_index} ama kamera "
                          f"seti sabit (uniform mod) -> {new_cams}")

            return new_cams

        # ============================================================
        # VARIANT: GENETIC2 (NO POPULATION)
        # ============================================================
        if str(ga_variant).lower() in ["genetic2", "g2", "greedy2"]:
            committed_any = False
            best_loss = float("inf")
            best_psnr = 0.0
            best_ind = None

            gen_bar = tqdm(
                range(int(ga_generations)),
                desc=f"GA2 ({plot_tag})",
                total=int(ga_generations),
                leave=False,
                position=0,
                dynamic_ncols=True
            )

            for _gen in gen_bar:
                # ── Kamera setini al (rotate varsa dinamik, yoksa sabit) ──
                gen_cam_id = _get_cam_ids_for_gen(_gen)
                _save_guided_error_maps_if_needed(_gen, gen_cam_id)

                if use_piecewise_rates:
                    mut_rate_gen, cross_rate_gen = _piecewise_rates(_gen, int(ga_generations))
                else:
                    mut_rate_gen = float(mutation_rate)
                    cross_rate_gen = float(crossover_rate)

                # base (zero)
                base_ind = _make_zero_ind()
                base_loss, base_psnr = _compute_loss_psnr_for_cam(gen_cam_id, base_ind)
                del base_ind

                # mutant A
                candA = _make_zero_ind()
                _mutate_inplace_dict(candA, mut_rate_gen, std_mult=float(genetic2_std_mult))

                # mutant B
                candB = _make_zero_ind()
                _mutate_inplace_dict(candB, mut_rate_gen, std_mult=float(genetic2_std_mult))

                # crossover child (A,B)
                if float(torch.rand((), generator=g, device=device).item()) < float(cross_rate_gen):
                    candC, _ = _do_crossover(candA, candB)
                else:
                    candC = _clone_ind(candA)

                _mutate_inplace_dict(candC, mut_rate_gen, std_mult=float(genetic2_std_mult))

                # eval
                LA, PA = _compute_loss_psnr_for_cam(gen_cam_id, candA)
                LB, PB = _compute_loss_psnr_for_cam(gen_cam_id, candB)
                LC, PC = _compute_loss_psnr_for_cam(gen_cam_id, candC)

                bestL, bestP, bestCand = min(
                    (LA, PA, candA),
                    (LB, PB, candB),
                    (LC, PC, candC),
                    key=lambda x: x[0]
                )

                if bestL < base_loss:
                    _apply_deltas(bestCand)
                    committed_any = True
                    print(f"  ✅ GA2 Gen {_gen}: BEST_PSNR={bestP:.2f} | loss {base_loss:.6f} → {bestL:.6f}")

                    xyz0 = self._xyz[idx].detach().clone()
                    if s0 is not None:
                        s0 = self._scaling[idx].detach().clone()
                    if o0 is not None:
                        o0 = self._opacity[idx].detach().clone()

                    sigma_xyz_temp = _safe_std(xyz0, dim=0).view(1, 3).expand(k, 3)
                    sigma_xyz_scaled.copy_((sigma_xyz_temp * extent).detach())
                    del sigma_xyz_temp

                    if s0 is not None and sigma_s is not None:
                        sigma_s_temp = _safe_std(s0, dim=0).detach()
                        sigma_s.copy_(sigma_s_temp)
                        del sigma_s_temp

                    if o0 is not None and sigma_o is not None:
                        sigma_o_temp = _safe_std(o0, dim=0).detach()
                        sigma_o.copy_(sigma_o_temp)
                        del sigma_o_temp
                else:
                    print(f"  • GA2 Gen {_gen}: BEST_PSNR={bestP:.2f} | base_psnr={base_psnr:.2f}")

                if bestL < best_loss:
                    best_loss = float(bestL)
                    best_psnr = float(bestP)
                    best_ind = _clone_ind(bestCand)

                if wandb_run is not None:
                    ga_step = int(ga_step_base) + int(_gen)
                    wandb_run.log({
                        "ga2/step": ga_step,
                        "ga2/generation": int(_gen),
                        "ga2/base_loss": float(base_loss),
                        "ga2/base_psnr": float(base_psnr),
                        "ga2/best_loss": float(bestL),
                        "ga2/best_psnr": float(bestP),
                        "ga2/mut_rate": float(mut_rate_gen),
                        "ga2/cross_rate": float(cross_rate_gen),
                        "ga2/std_mult": float(genetic2_std_mult),
                        "ga2/cam_slot": int(_gen) // _rotate_every if _rotate_enabled else 0,
                    }, step=ga_step)

                if _gen > 0 and (_gen % 2 == 0):
                    _clear_cache_aggressive()
                    free, alloc, total = _check_memory_available()
                    print(f"\n📊 GA2 Gen {_gen} Memory: {alloc:.2f}GB / {total:.2f}GB")

                del candA, candB, candC

            _clear_cache_aggressive()

            applied = 0.0
            if best_ind is not None and (not committed_any):
                _apply_deltas(best_ind)
                applied = 1.0

            elapsed = None
            if do_timing:
                elapsed = time.time() - t0
                tag = f"[{plot_tag}] " if plot_tag else ""
                print(
                    f"\n{tag}✅ GA2 Complete:"
                    f"\n   Time: {elapsed:.3f}s"
                    f"\n   Best Loss: {best_loss:.6f}"
                    f"\n   Best PSNR: {best_psnr:.3f}"
                    f"\n   OOM Count: {oom_count}"
                )

            try:
                del best_ind
            except:
                pass
            try:
                del xyz0, s0, o0, idx, pool, perm
            except:
                pass

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
                torch.cuda.synchronize()
            gc.collect()

            return {
                "ga_best_loss": float(best_loss),
                "ga_best_psnr": float(best_psnr),
                "ga_applied": float(applied),
                "ga_k_selected": float(k),
                "ga_pop_size": 0.0,
                "ga_generations": float(int(ga_generations)),
                "ga_oom_count": float(oom_count),
                "ga_elapsed_sec": float(elapsed) if elapsed is not None else -1.0,
                "ga_variant": "genetic2",
            }

        # ============================================================
        # VARIANT: POPULATION GA
        # ============================================================
        ga_generations = int(ga_generations)

        def _elite_count(pop_n: int, frac: float) -> int:
            e = int(round(float(frac) * float(pop_n)))
            e = max(1, e)
            e = min(e, max(1, pop_n - 1))
            return e

        elite_n = _elite_count(current_pop_size, elite_frac)

        print(f"\n🧬 GA Variant: POPULATION")
        print(f"   Population: {current_pop_size}")
        print(f"   Elite: {elite_n} ({100.0*elite_n/current_pop_size:.1f}%)")
        print(f"   Tournament K: {current_tournament_k}")

        def _rand_individual() -> Dict[str, torch.Tensor]:
            d = _make_zero_ind()
            init_mr = 0.03
            _mutate_inplace_dict(d, init_mr, std_mult=1.0)
            return d

        # ============================================================
        # HISTORICAL SNAPSHOT → INDIVIDUAL DÖNÜŞÜMÜ
        # ============================================================
        # Snapshot absolute değerler saklıyor (xyz, s, o).
        # GA individual = delta, yani (snapshot - current_state).
        # idx aynı olmalı; snapshot train.py'de idx belirlendikten SONRA
        # kaydedildiği için burada idx ile indexliyoruz.
        def _snapshot_to_individual(snap: dict) -> Dict[str, torch.Tensor]:
            """
            snap: {"iter": int, "xyz": Tensor[N], "s": Tensor[N], "o": Tensor[N]}
            Sadece idx gaussian'larının değerlerini çekip delta'ya çevirir.
            """
            d = _make_zero_ind()
            try:
                snap_xyz = snap["xyz"][idx].to(device=device, dtype=xyz0.dtype)
                d["d_xyz"] = (snap_xyz - xyz0).detach().clone()
                d["d_xyz"] = torch.nan_to_num(d["d_xyz"], nan=0.0, posinf=0.0, neginf=0.0)
            except Exception as e:
                print(f"[HistPop] xyz delta hatası: {e}, sıfır kullanılıyor")

            if has_s and "s" in snap and snap["s"] is not None:
                try:
                    snap_s = snap["s"][idx].to(device=device, dtype=s0.dtype)
                    d["d_s"] = (snap_s - s0).detach().clone()
                    d["d_s"] = torch.nan_to_num(d["d_s"], nan=0.0, posinf=0.0, neginf=0.0)
                except Exception as e:
                    print(f"[HistPop] s delta hatası: {e}, sıfır kullanılıyor")

            if has_o and "o" in snap and snap["o"] is not None:
                try:
                    snap_o = snap["o"][idx].to(device=device, dtype=o0.dtype)
                    d["d_o"] = (snap_o - o0).detach().clone()
                    d["d_o"] = torch.nan_to_num(d["d_o"], nan=0.0, posinf=0.0, neginf=0.0)
                except Exception as e:
                    print(f"[HistPop] o delta hatası: {e}, sıfır kullanılıyor")

            return d

        # ============================================================
        # POPULATION OLUŞTUR
        # ============================================================
        print("🔧 Generating initial population...")

        use_hist = (
            historical_snapshots is not None
            and len(historical_snapshots) > 0
        )

        if use_hist:
            # Snapshot'ları en yeni → en eski sırayla sırala
            sorted_snaps = sorted(
                historical_snapshots,
                key=lambda s: s["iter"],
                reverse=True
            )
            n_snaps = len(sorted_snaps)
            print(f"[HistPop] {n_snaps} snapshot mevcut, "
                  f"pop_size={current_pop_size} için kullanılıyor.")
            print(f"[HistPop] Snapshot iter'ları: "
                  f"{[s['iter'] for s in sorted_snaps]}")

            population = []
            for i in range(current_pop_size):
                if i < n_snaps:
                    snap = sorted_snaps[i]
                    # Snapshot'ın boyutu mevcut N ile uyuşmayabilir
                    # (densify sonrası N büyümüş olabilir) — kontrol et
                    snap_n = snap["xyz"].shape[0] if snap["xyz"] is not None else 0
                    if snap_n != N:
                        print(f"[HistPop] ⚠️  Snap iter={snap['iter']} boyutu "
                              f"{snap_n} != mevcut N={N}, mutasyonla dolduruluyor")
                        population.append(_rand_individual())
                    else:
                        ind = _snapshot_to_individual(snap)
                        population.append(ind)
                        print(f"[HistPop] Slot {i} ← iter={snap['iter']}")
                else:
                    # Yeterli snapshot yok → mutasyonla doldur
                    population.append(_rand_individual())

            hist_used = min(n_snaps, current_pop_size)
            rand_used = current_pop_size - hist_used
            print(f"[HistPop] ✅ {hist_used} snapshot + {rand_used} mutasyon ile pop oluşturuldu")
        else:
            # Orijinal davranış: tamamen mutasyonla
            population = [_rand_individual() for _ in range(current_pop_size)]

        _clear_cache_aggressive()

        committed_any = False
        best_loss = float("inf")
        best_psnr = 0.0
        best_ind = None

        gen_bar = tqdm(
            range(ga_generations),
            desc=f"GA ({plot_tag})",
            total=ga_generations,
            leave=False,
            position=0,
            dynamic_ncols=True
        )

        for _gen in gen_bar:
            if len(population) != current_pop_size:
                population = population[:current_pop_size]

            # ── Kamera setini al (rotate varsa dinamik, yoksa sabit) ──
            gen_cam_id = _get_cam_ids_for_gen(_gen)
            _save_guided_error_maps_if_needed(_gen, gen_cam_id)

            if use_piecewise_rates:
                mut_rate_gen, cross_rate_gen = _piecewise_rates(_gen, ga_generations)
            else:
                mut_rate_gen = float(mutation_rate)
                cross_rate_gen = float(crossover_rate)

            # base (zero)
            try:
                base_ind = _make_zero_ind()
                base_loss, base_psnr = _compute_loss_psnr_for_cam(gen_cam_id, base_ind)
                del base_ind
                _clear_cache_aggressive()
            except RuntimeError as e:
                if "OOM_REDUCE_POP" in str(e):
                    continue
                raise

            # evaluate population
            scored = []
            try:
                for ind in population:
                    try:
                        L, P = _compute_loss_psnr_for_cam(gen_cam_id, ind)
                        scored.append((L, P, ind))

                        eval_counter += 1
                        if eval_counter % clear_cache_every_n_evals == 0:
                            _clear_cache_aggressive()
                    except RuntimeError as e:
                        if "OOM_REDUCE_POP" in str(e):
                            print(f"   Skipping gen {_gen} due to OOM")
                            break
                        raise

                if len(scored) == 0:
                    continue
            except Exception as e:
                print(f"❌ Fatal error: {e}")
                break

            scored.sort(key=lambda x: x[0])
            best_gen_loss, best_gen_psnr, best_gen_ref = scored[0]
            best_gen_ind = _clone_ind(best_gen_ref)

            # commit if better than base
            if best_gen_loss < base_loss:
                _apply_deltas(best_gen_ind)
                committed_any = True
                print(f"  ✅ Gen {_gen}: BEST_PSNR={best_gen_psnr:.2f} | loss {base_loss:.6f} → {best_gen_loss:.6f}")

                xyz0 = self._xyz[idx].detach().clone()
                if s0 is not None:
                    s0 = self._scaling[idx].detach().clone()
                if o0 is not None:
                    o0 = self._opacity[idx].detach().clone()

                sigma_xyz_temp = _safe_std(xyz0, dim=0).view(1, 3).expand(k, 3)
                sigma_xyz_scaled.copy_((sigma_xyz_temp * extent).detach())
                del sigma_xyz_temp

                if s0 is not None and sigma_s is not None:
                    sigma_s_temp = _safe_std(s0, dim=0).detach()
                    sigma_s.copy_(sigma_s_temp)
                    del sigma_s_temp

                if o0 is not None and sigma_o is not None:
                    sigma_o_temp = _safe_std(o0, dim=0).detach()
                    sigma_o.copy_(sigma_o_temp)
                    del sigma_o_temp

                population = [_sub_ind(_clone_ind(ind), best_gen_ind) for (_, _, ind) in scored]
                scored = [(L, P, population[i]) for i, (L, P, _) in enumerate(scored)]
            else:
                print(f"  • Gen {_gen}: BEST_PSNR={best_gen_psnr:.2f} | base_psnr={base_psnr:.2f}")

            # global best
            if scored[0][0] < best_loss:
                best_loss = float(scored[0][0])
                best_psnr = float(scored[0][1])
                best_ind = _clone_ind(scored[0][2])

            # wandb
            if wandb_run is not None and len(scored) > 0:
                ga_step = int(ga_step_base) + int(_gen)
                wandb_run.log({
                    "ga/step": ga_step,
                    "ga/generation": int(_gen),
                    "ga/best_loss": float(scored[0][0]),
                    "ga/best_psnr": float(scored[0][1]),
                    "ga/pop_size": float(len(population)),
                    "ga/elite_frac": float(elite_frac),
                    "ga/mut_rate": float(mut_rate_gen),
                    "ga/cross_rate": float(cross_rate_gen),
                    "ga/cam_slot": int(_gen) // _rotate_every if _rotate_enabled else 0,
                }, step=ga_step)

            # next generation (elitism)
            elite_count = int(round(float(elite_frac) * float(current_pop_size)))
            elite_count = max(1, min(elite_count, current_pop_size))
            elites = [_clone_ind(scored[i][2]) for i in range(elite_count)]

            next_population = []
            next_population.extend(elites)

            needed = current_pop_size - len(next_population)
            if needed > 0:
                pairs_needed = needed // 2
                for _ in range(pairs_needed):
                    parent_a = _tournament_selection(scored, current_tournament_k)
                    parent_b = _tournament_selection(scored, current_tournament_k)

                    if float(torch.rand((), generator=g, device=device).item()) < float(cross_rate_gen):
                        child1, child2 = _do_crossover(parent_a, parent_b)
                    else:
                        child1 = _clone_ind(parent_a)
                        child2 = _clone_ind(parent_b)

                    child1 = _mutate(child1, mut_rate_gen, std_mult=1.0)
                    child2 = _mutate(child2, mut_rate_gen, std_mult=1.0)

                    next_population.append(child1)
                    next_population.append(child2)

                if len(next_population) < current_pop_size:
                    parent = _tournament_selection(scored, current_tournament_k)
                    child = _clone_ind(parent)
                    child = _mutate(child, mut_rate_gen, std_mult=1.0)
                    next_population.append(child)

            population = next_population[:current_pop_size]
            del next_population

            if _gen > 0 and (_gen % 2 == 0):
                _clear_cache_aggressive()
                free, alloc, total = _check_memory_available()
                print(f"\n📊 Gen {_gen} Memory: {alloc:.2f}GB / {total:.2f}GB")

        _clear_cache_aggressive()

        applied = 0.0
        if best_ind is not None and (not committed_any):
            _apply_deltas(best_ind)
            applied = 1.0

        elapsed = None
        if do_timing:
            elapsed = time.time() - t0
            tag = f"[{plot_tag}] " if plot_tag else ""
            print(
                f"\n{tag}✅ GA Complete:"
                f"\n   Time: {elapsed:.3f}s"
                f"\n   Best Loss: {best_loss:.6f}"
                f"\n   Best PSNR: {best_psnr:.3f}"
                f"\n   OOM Count: {oom_count}"
            )

        # FINAL CLEANUP
        try:
            del population
        except:
            pass
        try:
            del best_ind
        except:
            pass
        try:
            del xyz0, s0, o0, idx, pool, perm
        except:
            pass

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            torch.cuda.synchronize()
        gc.collect()

        return {
            "ga_best_loss": float(best_loss),
            "ga_best_psnr": float(best_psnr),
            "ga_applied": float(applied),
            "ga_k_selected": float(k),
            "ga_pop_size": float(current_pop_size),
            "ga_generations": float(ga_generations),
            "ga_oom_count": float(oom_count),
            "ga_elapsed_sec": float(elapsed) if elapsed is not None else -1.0,
            "ga_variant": "population",
        }
