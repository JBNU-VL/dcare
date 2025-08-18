import sys, os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import torch.nn.functional as F

from optim_utils import *
from init_helpers import get_on_mesh_init_geo_values
import logging

from pytorch3d.transforms import (
    axis_angle_to_matrix,
    quaternion_to_matrix,
)
from model_utils import sph_order2nfeat
from pytorch3d.ops import knn_points
from scipy.spatial import cKDTree


class AdditionalBones(nn.Module):
    def __init__(
        self,
        num_bones: int = 0,
        total_t: int = 0,
        mode="",
        pose_dim=23 * 3,
        mlp_hidden_dims=[256, 256, 256, 256],
        mlp_act=nn.LeakyReLU,
    ):
        super().__init__()
        self.num_bones = num_bones
        if self.num_bones == 0:
            return
        self.total_t = total_t

        self.pose_dim = pose_dim
        self.mlp_layers = nn.ModuleList()
        c_in = self.pose_dim
        for c_out in mlp_hidden_dims:
            self.mlp_layers.append(nn.Sequential(nn.Linear(c_in, c_out), mlp_act()))
            c_in = c_out
        self.mlp_output_head = nn.Linear(c_in, 7 * self.num_bones, bias=False)
        with torch.no_grad():
            self.mlp_output_head.weight.data = (torch.randn_like(self.mlp_output_head.weight.data) * 1e-3)

        return

    def forward(self, pose=None, t=None, As=None):
        if self.num_bones == 0:
            return None
        if As is not None:
            return As
        assert pose is not None
        assert pose.ndim == 2 and pose.shape[1] == self.pose_dim
        B = len(pose)
        x = pose
        for layer in self.mlp_layers:
            x = layer(x)
        x = self.mlp_output_head(x).reshape(B, -1, 7)
        q, t = x[:, :, :4], x[:, :, 4:]
        q[..., 0] = q[..., 0] + 1.0
        q = F.normalize(q, dim=-1)
        R = quaternion_to_matrix(q)
        Rt = torch.cat([R, t[:, :, :, None]], dim=-1)
        bottom = torch.zeros_like(Rt[:, :, 0:1])
        bottom[:, :, :, -1] = 1.0
        As = torch.cat([Rt, bottom], dim=2)
        return As



    def _roll_out_continuous_T(self):
        R = axis_angle_to_matrix(self.dr_list)
        dT = (torch.eye(4).to(R.device)[None, None].repeat(self.total_t, R.shape[1], 1, 1))
        dT[:, :, :3, :3] = dT[:, :, :3, :3] * 0 + R
        dT[:, :, :3, 3] = dT[:, :, :3, 3] * 0 + self.dt_list
        T = [dT[0]]
        for i in range(1, self.total_t):
            T.append(torch.einsum("nij, njk->nik", T[-1], dT[i]))
        T = torch.stack(T, dim=0)
        return T

class GaussianTemplateModel(nn.Module):
    def __init__(self,
        template,
        add_bones: AdditionalBones,
        w_correction_flag=True,
        f_localcode_dim=0,
        max_sph_order=0,
        w_memory_type="point",
        max_scale=0.1,
        min_scale=0.0,
        opacity_init_value=0.9,
        onmesh_init_subdivide_num=0,
        onmesh_init_scale_factor=1.0,
        onmesh_init_thickness_factor=0.5,) -> None:
        super().__init__()

        self.template = template
        self.num_bones = template.voxel_deformer.num_bones
        self.add_bones = add_bones
        self.num_add_bones = add_bones.num_bones
        self.max_scale = max_scale
        self.min_scale = min_scale
        self._init_act(self.max_scale, self.min_scale)
        self.opacity_init_logit = self.o_inv_act(opacity_init_value)

        x, q, s, o = get_on_mesh_init_geo_values(
            template,
            on_mesh_subdivide=onmesh_init_subdivide_num,
            scale_init_factor=onmesh_init_scale_factor,
            thickness_init_factor=onmesh_init_thickness_factor,
            max_scale=max_scale,
            min_scale=min_scale,
            s_inv_act=self.s_inv_act,
            opacity_init_logit=self.opacity_init_logit,)

        self._xyz = nn.Parameter(x)
        self._rotation = nn.Parameter(q)
        self._scaling = nn.Parameter(s)
        self._opacity = nn.Parameter(o)


        self.w_memory_type = w_memory_type
        assert self.w_memory_type in ["point", "voxel"], f"Unknown {w_memory_type}"

        self.max_sph_order = max_sph_order
        self.w_dc_dim = self.template.dim if w_correction_flag else 0
        self.w_rest_dim = self.add_bones.num_bones
        self.f_localcode_dim = f_localcode_dim


        sph_rest_dim = 3 * (sph_order2nfeat(self.max_sph_order) - 1)

        self._features_dc = nn.Parameter(torch.zeros_like(self._xyz))

        self._features_rest = nn.Parameter(torch.zeros(self.N, sph_rest_dim))

        # todo ========================================================================
        # Load the numpy file
        # file_path = "/home//data/in_wild/ubc_91+bCFG1jOS/codebook_512_72.npy"
        # self.codebook_np = np.load(file_path)
        # # Convert numpy array to tensor
        # self.codebook = torch.tensor(self.codebook_np)
        # self._features_rest = nn.Parameter(torch.zeros(self.N, sph_rest_dim))
        # # self.codebook_transform = nn.Linear(128, sph_rest_dim)
        # self.alpha = nn.Parameter(torch.tensor(0.9))
        # # codebook_projected = self.codebook_transform(self.codebook)
        # codebook_expanded = self.codebook.repeat(self.N // 64 + 1, 1)[:self.N]
        # # print(codebook_expanded.shape)
        # self._features_rest = nn.Parameter(self.alpha * self._features_rest + (1 - self.alpha) * codebook_expanded)
        self.flatten = nn.Flatten(start_dim=0)

        self.mlp1 = nn.Sequential(
            nn.Linear(4 + 4 + 24 * 3 + 512 * 72, 256),
            nn.Tanh(),
            nn.Linear(256, 128),
            nn.Tanh(),
            nn.Linear(128, 4)
        )

        self.mlp2 = nn.Sequential(
            nn.Linear(4, 16),
            nn.Tanh(),
            nn.Linear(16, 8),
            nn.Tanh(),
            nn.Linear(8, 4)
        )

        if self.w_memory_type == "point":
            self._w_correction_dc = nn.Parameter(torch.zeros(self.N, self.w_dc_dim))
            self._w_correction_rest = nn.Parameter(torch.ones(self.N, self.w_rest_dim) * 1e-4)
        elif self.w_memory_type == "voxel":
            self._w_correction_dc = nn.Parameter(torch.zeros(self.N, 0))
            self._w_correction_rest = nn.Parameter(torch.zeros(self.N, 0))
            if self.w_dc_dim > 0:
                self.template.voxel_deformer.enable_voxel_correction()
            if self.w_rest_dim > 0:
                self.template.voxel_deformer.enable_additional_correction(self.w_rest_dim)

        elif self.w_memory_type == "hash":
            raise NotImplementedError("TODO")
        else:
            raise NotImplementedError(f"Unknown {w_memory_type}")

        self._features_localcode = nn.Parameter(torch.zeros(self.N, self.f_localcode_dim))

        assert self.f_localcode_dim == 0, "TODO, add local mlp ablation"

        self.register_buffer("xyz_gradient_accum", torch.zeros(self.N).float())
        self.register_buffer("xyz_gradient_denom", torch.zeros(self.N).long())
        self.register_buffer("max_radii2D", torch.zeros(self.N).float())

        self.op_update_exclude = ["add_bones"]
        if self.w_memory_type != "point":
            self.op_update_exclude.extend(["w_dc_vox", "w_rest_vox"])
        return

    def summary(self):
        msg = ""
        for name, param in self.named_parameters():
            if name.startswith("add_bones"):
                continue # compact print
            msg = msg + f"[{name}:{param.numel()/1e3:.1f}K] "
        logging.info(msg)
        return

    def _init_act(self, max_s_value, min_s_value):
        def s_act(x):
            if isinstance(x, float):
                x = torch.tensor(x).squeeze()
            return min_s_value + torch.sigmoid(x) * (max_s_value - min_s_value)
        def s_inv_act(x):
            if isinstance(x, float):
                x = torch.tensor(x).squeeze()
            y = (x - min_s_value) / (max_s_value - min_s_value) + 1e-5
            y = torch.logit(y)
            assert not torch.isnan(
                y
            ).any(), f"{x.min()}, {x.max()}, {y.min()}, {y.max()}"
            return y
        def o_act(x):
            if isinstance(x, float):
                x = torch.tensor(x).squeeze()
            return torch.sigmoid(x)

        def o_inv_act(x):
            if isinstance(x, float):
                x = torch.tensor(x).squeeze()
            return torch.logit(x)

        self.s_act = s_act
        self.s_inv_act = s_inv_act
        self.o_act = o_act
        self.o_inv_act = o_inv_act

        return

    @property
    def N(self):
        return len(self._xyz)

    @property
    def get_x(self):
        return self._xyz

    @property
    def get_R(self):
        return quaternion_to_matrix(self._rotation)

    @property
    def get_o(self):
        return self.o_act(self._opacity)

    @property
    def get_s(self):
        return self.s_act(self._scaling)

    @property
    def get_c(self): # todo add codebook --------------------------=======================================
        return torch.cat([self._features_dc, self._features_rest], dim=-1)

    def build_rotation(self, r):
        norm = torch.sqrt(r[:, 0] * r[:, 0] + r[:, 1] * r[:, 1] + r[:, 2] * r[:, 2] + r[:, 3] * r[:, 3])
        q = r / norm[:, None]
        R = torch.zeros((q.size(0), 3, 3), device='cuda')

        r = q[:, 0]
        x = q[:, 1]
        y = q[:, 2]
        z = q[:, 3]

        R[:, 0, 0] = 1 - 2 * (y * y + z * z)
        R[:, 0, 1] = 2 * (x * y - r * z)
        R[:, 0, 2] = 2 * (x * z + r * y)
        R[:, 1, 0] = 2 * (x * y + r * z)
        R[:, 1, 1] = 1 - 2 * (x * x + z * z)
        R[:, 1, 2] = 2 * (y * z - r * x)
        R[:, 2, 0] = 2 * (x * z - r * y)
        R[:, 2, 1] = 2 * (y * z + r * x)
        R[:, 2, 2] = 1 - 2 * (x * x + y * y)
        return R

    def build_scaling_rotation(self, s, r):
        L = torch.zeros((s.shape[0], 3, 3), dtype=torch.float, device="cuda")
        if r.shape[-1] == 4:
            R = self.build_rotation(r)
        else:
            R = r
        L[:, 0, 0] = s[:, 0]
        L[:, 1, 1] = s[:, 1]
        L[:, 2, 2] = s[:, 2]
        L = R @ L
        return L

    def strip_lowerdiag(self, L):
        uncertainty = torch.zeros((L.shape[0], 6), dtype=torch.float, device="cuda")
        uncertainty[:, 0] = L[:, 0, 0]
        uncertainty[:, 1] = L[:, 0, 1]
        uncertainty[:, 2] = L[:, 0, 2]
        uncertainty[:, 3] = L[:, 1, 1]
        uncertainty[:, 4] = L[:, 1, 2]
        uncertainty[:, 5] = L[:, 2, 2]
        return uncertainty
    def covariance_activation(self, scaling, scaling_modifier, rotation):
        L = self.build_scaling_rotation(scaling_modifier * scaling, rotation)
        actual_covariance = L @ L.transpose(1, 2)
        symm = self.strip_lowerdiag(actual_covariance)
        return symm
    def get_covariance(self, scaling_modifier = 1):
        return self.covariance_activation(self.get_s, scaling_modifier, self._rotation)


    def cache_for_fast(self):
        _cached_W, _ = self.template.forward(None, self._xyz)
        self._cached_W = _cached_W.detach().clone()
        return

    def forward(self, theta, trans, additional_dict={}, active_sph_order=None, fast=False):
        B = len(theta)
        if active_sph_order is None:
            active_sph_order = self.max_sph_order
        else:
            assert (active_sph_order <= self.max_sph_order), "active_sph_order should be smaller"

        sph_dim = 3 * sph_order2nfeat(active_sph_order)
        xyz = self.get_x
        mu_can = xyz
        frame_can = self.get_R
        s = self.get_s
        o = self.get_o
        sph = self.get_c[:, :sph_dim]

        mu_can = mu_can[None].expand(B, -1, -1)
        frame_can = frame_can[None].expand(B, -1, -1, -1)
        if fast:
            _, A = self.template.forward(theta, None)
            W = self._cached_W[None].expand(B, -1, -1)
        else:
            W, A = self.template.forward(theta, mu_can)

        if self._w_correction_dc.shape[-1] > 0:
            W = W + self._w_correction_dc[None]

        T = torch.einsum("bnj, bjrc -> bnrc", W[..., : self.num_bones], A)
        if "pose" not in additional_dict.keys():
            additional_dict["pose"] = theta.reshape(B, -1)[:, 3:]
        add_A = self.add_bones(**additional_dict)

        if add_A is not None:
            if theta.ndim == 2:
                global_axis_angle = theta[:, :3]
            else:
                global_axis_angle = theta[:, 0]
            global_orient_action = self.template.get_rot_action(global_axis_angle)
            add_A = torch.einsum("bij, bnjk -> bnik", global_orient_action, add_A)

            if self.w_memory_type == "point":
                assert self._w_correction_rest.shape[-1] > 0
                add_W = self._w_correction_rest[None].expand(B, -1, -1)
            elif self.w_memory_type == "voxel":
                add_W = W[..., self.num_bones :]

            add_T = torch.einsum("bnj, bjrc -> bnrc", add_W, add_A)
            T = T + add_T
            additional_dict["As"] = add_A

        R, t = T[:, :, :3, :3], T[:, :, :3, 3]

        mu = torch.einsum("bnij,bnj->bni", R, mu_can) + t
        frame = torch.einsum("bnij,bnjk->bnik", R, frame_can)

        s = s[None].expand(B, -1, -1)
        o = o[None].expand(B, -1, -1)
        sph = sph[:, :sph_dim][None].expand(B, -1, -1)
        mu = mu + trans[:, None, :]
        covariance = self.get_covariance()
        return mu, frame, s, o, sph, additional_dict, theta, covariance

    def compute_reg(self, K):
        if K > 0:
            xyz = self._xyz
            dist_sq, nn_ind, _ = knn_points(xyz[None], xyz[None], K=K, return_nn=False)
            nn_ind = nn_ind.squeeze(0)
            q = self._rotation[nn_ind, :]
            s = self.get_s[nn_ind, :]
            o = self.get_o[nn_ind, :]
            q_std = q.std(dim=1).mean()
            s_std = s.std(dim=1).mean()
            o_std = o.std(dim=1).mean()

            cd = self._features_dc[nn_ind, :]
            ch = self._features_rest[nn_ind, :]
            cd_std = cd.std(dim=1).mean()
            ch_std = ch.std(dim=1).mean()
            if ch.shape[-1] == 0:
                ch_std = torch.zeros_like(ch_std)

            w = self._w_correction_dc[nn_ind, :]
            w_rest = self._w_correction_rest[nn_ind, :]
            f = self._features_localcode[nn_ind, :]
            w_std = w.std(dim=1).mean()
            w_rest_std = w_rest.std(dim=1).mean()
            f_std = f.std(dim=1).mean()
            if w.shape[-1] == 0:
                w_std = torch.zeros_like(cd_std)
            if w_rest.shape[-1] == 0:
                w_rest_std = torch.zeros_like(cd_std)
            if f.shape[-1] == 0:
                f_std = torch.zeros_like(cd_std)
        else:
            dummy = torch.zeros(1).to(self._xyz).squeeze()
            q_std, s_std, o_std = dummy, dummy, dummy
            cd_std, ch_std = dummy, dummy
            w_std, w_rest_std, f_std = dummy, dummy, dummy
            dist_sq = dummy

        w_norm = self._w_correction_dc.norm(dim=-1).mean()
        w_rest_norm = self._w_correction_rest.norm(dim=-1).mean()

        if self.w_memory_type == "voxel":
            w_std = self.template.voxel_deformer.get_tv("dc")
            w_rest_std = self.template.voxel_deformer.get_tv("rest")
            w_norm = self.template.voxel_deformer.get_mag("dc")
            w_rest_norm = self.template.voxel_deformer.get_mag("rest")
        max_s_square = torch.mean((self.get_s.max(dim=1).values) ** 2)
        return (q_std, s_std, o_std, cd_std, ch_std, w_std, w_rest_std, f_std, w_norm, w_rest_norm, dist_sq.mean(), max_s_square,)

    def get_optimizable_list(self,lr_p=0.00016,lr_q=0.001,lr_s=0.005,lr_o=0.05,lr_sph=0.0025,
                            lr_sph_rest=None,lr_w=0.001,lr_w_rest=0.001,lr_f=0.0001,):
        lr_sph_rest = lr_sph / 20 if lr_sph_rest is None else lr_sph_rest
        l = [
            {"params": [self._xyz], "lr": lr_p, "name": "xyz"},
            {"params": [self._opacity], "lr": lr_o, "name": "opacity"},
            {"params": [self._scaling], "lr": lr_s, "name": "scaling"},
            {"params": [self._rotation], "lr": lr_q, "name": "rotation"},
            {"params": [self._features_dc], "lr": lr_sph, "name": "f_dc"},
            {"params": [self._features_rest], "lr": lr_sph_rest, "name": "f_rest"},
            {"params": [self._w_correction_dc], "lr": lr_w, "name": "w_dc"},
            {"params": [self._w_correction_rest], "lr": lr_w_rest, "name": "w_rest"},
            {"params": [self._features_localcode], "lr": lr_f, "name": "f_localcode"},
        ]
        if self.w_memory_type == "voxel":
            if self.w_dc_dim > 0:
                l.append({"params": [self.template.voxel_deformer.voxel_w_correction],
                        "lr": lr_w,
                        "name": "w_dc_vox",})
            if self.w_rest_dim > 0:
                l.append({"params": [self.template.voxel_deformer.additional_correction],
                        "lr": lr_w_rest,
                        "name": "w_rest_vox",})
        return l

    def record_xyz_grad_radii(self, viewspace_point_tensor, radii, update_filter):
        assert len(viewspace_point_tensor) == self.N
        self.xyz_gradient_accum[update_filter] += torch.norm(viewspace_point_tensor.grad[update_filter, :2], dim=-1, keepdim=False)
        self.xyz_gradient_denom[update_filter] += 1
        self.max_radii2D[update_filter] = torch.max(self.max_radii2D[update_filter], radii[update_filter])
        return
    def _densification_postprocess(self,optimizer,new_xyz,new_r,new_s,new_o,new_sph_dc,new_sph_rest,
                                    new_w_dc,new_w_rest,new_localcode,):
        d = {
            "xyz": new_xyz,
            "f_dc": new_sph_dc,
            "f_rest": new_sph_rest,
            "opacity": new_o,
            "scaling": new_s,
            "rotation": new_r,
            "w_dc": new_w_dc,
            "w_rest": new_w_rest,
            "f_localcode": new_localcode,
        }
        d = {k: v for k, v in d.items() if v is not None}
        optimizable_tensors = cat_tensors_to_optimizer(optimizer, d)

        self._xyz = optimizable_tensors["xyz"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._w_correction_dc = optimizable_tensors["w_dc"]
        self._w_correction_rest = optimizable_tensors["w_rest"]
        self._features_localcode = optimizable_tensors["f_localcode"]
        self.xyz_gradient_accum = torch.zeros(self._xyz.shape[0], device="cuda")
        self.xyz_gradient_denom = torch.zeros(self._xyz.shape[0], device="cuda")
        self.max_radii2D = torch.cat([self.max_radii2D, torch.zeros_like(new_xyz[:, 0])], dim=0)
        return

    def _densify_and_clone(self, optimizer, grad_norm, grad_threshold, scale_th):
        padded_grad = torch.zeros((self.N), device="cuda")
        padded_grad[: grad_norm.shape[0]] = grad_norm.squeeze()
        selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(
            selected_pts_mask,
            torch.max(self.get_s, dim=1).values <= scale_th,)
        if selected_pts_mask.sum() == 0:
            return 0
        new_xyz = self._xyz[selected_pts_mask]
        new_rotation = self._rotation[selected_pts_mask]
        new_scaling = self._scaling[selected_pts_mask]
        new_opacities = self._opacity[selected_pts_mask]
        new_features_dc = self._features_dc[selected_pts_mask]
        new_features_rest = self._features_rest[selected_pts_mask]
        new_w_dc = self._w_correction_dc[selected_pts_mask]
        new_w_rest = self._w_correction_rest[selected_pts_mask]
        new_localcode = self._features_localcode[selected_pts_mask]
        self._densification_postprocess(
            optimizer,
            new_xyz=new_xyz,
            new_r=new_rotation,
            new_s=new_scaling,
            new_o=new_opacities,
            new_sph_dc=new_features_dc,
            new_sph_rest=new_features_rest,
            new_w_dc=new_w_dc,
            new_w_rest=new_w_rest,
            new_localcode=new_localcode,
        )

        return len(new_xyz)

    def _densify_and_split(self, optimizer, grad_norm, grad_threshold, scale_th, N=2,):
        _scaling = self.get_s
        padded_grad = torch.zeros((self.N), device="cuda")
        padded_grad[: grad_norm.shape[0]] = grad_norm.squeeze()

        selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(
            selected_pts_mask,
            torch.max(_scaling, dim=1).values > scale_th,)
        if selected_pts_mask.sum() == 0:
            return 0
        stds = _scaling[selected_pts_mask].repeat(N, 1)
        means = torch.zeros((stds.size(0), 3), device="cuda")
        samples = torch.normal(mean=means, std=stds)
        rots = quaternion_to_matrix(self._rotation[selected_pts_mask]).repeat(N, 1, 1)
        new_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self._xyz[selected_pts_mask].repeat(N, 1)
        new_scaling = _scaling[selected_pts_mask].repeat(N, 1) / (0.8 * N)
        new_scaling = torch.clamp(new_scaling, max=self.max_scale, min=self.min_scale)
        new_scaling = self.s_inv_act(new_scaling)
        new_rotation = self._rotation[selected_pts_mask].repeat(N, 1)
        new_features_dc = self._features_dc[selected_pts_mask].repeat(N, 1)
        new_features_rest = self._features_rest[selected_pts_mask].repeat(N, 1)
        new_opacities = self._opacity[selected_pts_mask].repeat(N, 1)
        new_w_dc = self._w_correction_dc[selected_pts_mask].repeat(N, 1)
        new_w_rest = self._w_correction_rest[selected_pts_mask].repeat(N, 1)
        new_localcode = self._features_localcode[selected_pts_mask].repeat(N, 1)
        self._densification_postprocess(
            optimizer,
            new_xyz=new_xyz,
            new_r=new_rotation,
            new_s=new_scaling,
            new_o=new_opacities,
            new_sph_dc=new_features_dc,
            new_sph_rest=new_features_rest,
            new_w_dc=new_w_dc,
            new_w_rest=new_w_rest,
            new_localcode=new_localcode,
        )

        prune_filter = torch.cat((selected_pts_mask, torch.zeros(N * selected_pts_mask.sum(), device="cuda", dtype=bool),))
        self._prune_points(optimizer, prune_filter)
        return len(new_xyz)

    def densify(self, optimizer, max_grad, percent_dense, extent, verbose=True):
        grads = self.xyz_gradient_accum / self.xyz_gradient_denom
        grads[grads.isnan()] = 0.0
        n_clone = self._densify_and_clone(optimizer, grads, max_grad, percent_dense * extent)
        n_split = self._densify_and_split(optimizer, grads, max_grad, percent_dense * extent, N=2)
        if verbose:
            logging.info(f"Densify: Clone[+] {n_clone}, Split[+] {n_split}")
        return

    def extract_normals_from_normal_map(self, point_pixel, normal_map):
        u = point_pixel[:, 0].clamp(0, normal_map.shape[2] - 1)
        v = point_pixel[:, 1].clamp(0, normal_map.shape[3] - 1)
        normals = normal_map[0, :, v.long(), u.long()]
        return normals.T

    def compute_normal_gradient(self, point_pixel, normal_map):
        sobel_x = torch.Tensor([[1, 0, -1], [2, 0, -2], [1, 0, -1]]).unsqueeze(0).unsqueeze(0).cuda()
        sobel_y = torch.Tensor([[1, 2, 1], [0, 0, 0], [-1, -2, -1]]).unsqueeze(0).unsqueeze(0).cuda()
        grad_x_r = F.conv2d(normal_map[:, 0:1, :, :], sobel_x, padding=1)
        grad_y_r = F.conv2d(normal_map[:, 0:1, :, :], sobel_y, padding=1)
        grad_x_g = F.conv2d(normal_map[:, 1:2, :, :], sobel_x, padding=1)
        grad_y_g = F.conv2d(normal_map[:, 1:2, :, :], sobel_y, padding=1)
        grad_x_b = F.conv2d(normal_map[:, 2:3, :, :], sobel_x, padding=1)
        grad_y_b = F.conv2d(normal_map[:, 2:3, :, :], sobel_y, padding=1)

        grad_x = grad_x_r ** 2 + grad_x_g ** 2 + grad_x_b ** 2
        grad_y = grad_y_r ** 2 + grad_y_g ** 2 + grad_y_b ** 2
        grad_magnitude = torch.sqrt(grad_x + grad_y)

        u = point_pixel[:, 0].clamp(0, normal_map.shape[2] - 1)
        v = point_pixel[:, 1].clamp(0, normal_map.shape[3] - 1)
        normal_gradient = grad_magnitude[0, 0, v.long(), u.long()]  # (N,)

        return normal_gradient

    def compute_normal_map_curvature(self, point_pixel, normal_map):
        if normal_map.shape[0] != 1 or normal_map.shape[1] != 3:
            raise ValueError("normal_map 应该具有形状 (1, 3, W, H)")

        sobel_x = torch.Tensor([[1, 0, -1], [2, 0, -2], [1, 0, -1]]).unsqueeze(0).unsqueeze(0).cuda()
        sobel_y = torch.Tensor([[1, 2, 1], [0, 0, 0], [-1, -2, -1]]).unsqueeze(0).unsqueeze(0).cuda()

        N_x, N_y, N_z = normal_map[:, 0:1, :, :], normal_map[:, 1:2, :, :], normal_map[:, 2:3, :, :]

        grad_Nx_x = F.conv2d(N_x, sobel_x, padding=1)
        grad_Nx_y = F.conv2d(N_x, sobel_y, padding=1)
        grad_Ny_x = F.conv2d(N_y, sobel_x, padding=1)
        grad_Ny_y = F.conv2d(N_y, sobel_y, padding=1)
        grad_Nz_x = F.conv2d(N_z, sobel_x, padding=1)
        grad_Nz_y = F.conv2d(N_z, sobel_y, padding=1)

        epsilon = 1e-6
        H_xx = grad_Nx_x ** 2 + grad_Ny_x ** 2 + grad_Nz_x ** 2 + epsilon
        H_xy = grad_Nx_x * grad_Nx_y + grad_Ny_x * grad_Ny_y + grad_Nz_x * grad_Nz_y
        H_yy = grad_Nx_y ** 2 + grad_Ny_y ** 2 + grad_Nz_y ** 2 + epsilon

        curvature_map = torch.sqrt(H_xx + 2 * H_xy + H_yy)
        smoothed_curvature_map = F.avg_pool2d(curvature_map, kernel_size=5, stride=1, padding=2)
        u = point_pixel[:, 0].clamp(0, normal_map.shape[2] - 1)
        v = point_pixel[:, 1].clamp(0, normal_map.shape[3] - 1)
        normal_curvature = smoothed_curvature_map[0, 0, v.long(), u.long()]  # (N,)
        return normal_curvature


    def compute_density_within_radius(self, points, radius=0.05):
        tree = cKDTree(points.detach().cpu().numpy())
        densities = []
        for point in points:
            indices = tree.query_ball_point(point.detach().cpu().numpy(), radius)
            density = len(indices)
            densities.append(density)

        return torch.tensor(densities).cuda()

    def _normal_densify_and_split(self, optimizer, vis_idxs, point_pixel, normal_map, gradient_threshold=3, curvature_threshold=0.2, N=2,):

        normal_grad = self.compute_normal_gradient(point_pixel, normal_map)
        split_idxs = []
        no_data_idxs = []
        radius = 0.01
        density_threshold = 20
        densities = self.compute_density_within_radius(self._xyz[vis_idxs], radius=radius)

        for i in range(point_pixel.shape[0]):
            grad_value = normal_grad[i]
            density = densities[i]
            normal_at_point = normal_map[:, :, point_pixel[i, 1], point_pixel[i, 0]]

            if torch.all(normal_at_point == 0):
                no_data_idxs.append(vis_idxs[i].cpu().item())
            if grad_value > gradient_threshold and density < density_threshold:
                split_idxs.append(vis_idxs[i].cpu().item())

        split_idxs_tensor = torch.tensor(split_idxs, device='cuda')
        no_data_idxs_tensor = torch.tensor(no_data_idxs, device='cuda')
        _scaling = self.get_s
        selected_pts_mask = split_idxs_tensor

        if selected_pts_mask.numel() == 0:
            return 0

        stds = _scaling[selected_pts_mask].repeat(N, 1)
        means = torch.zeros((stds.size(0), 3), device="cuda")
        samples = torch.normal(mean=means, std=stds)
        rots = quaternion_to_matrix(self._rotation[selected_pts_mask]).repeat(N, 1, 1)
        new_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self._xyz[selected_pts_mask].repeat(N, 1)
        new_scaling = _scaling[selected_pts_mask].repeat(N, 1) / (0.8 * N)
        new_scaling = torch.clamp(new_scaling, max=self.max_scale, min=self.min_scale)
        new_scaling = self.s_inv_act(new_scaling)

        new_rotation = self._rotation[selected_pts_mask].repeat(N, 1)
        new_features_dc = self._features_dc[selected_pts_mask].repeat(N, 1)
        new_features_rest = self._features_rest[selected_pts_mask].repeat(N, 1)
        new_opacities = self._opacity[selected_pts_mask].repeat(N, 1)
        new_w_dc = self._w_correction_dc[selected_pts_mask].repeat(N, 1)
        new_w_rest = self._w_correction_rest[selected_pts_mask].repeat(N, 1)
        new_localcode = self._features_localcode[selected_pts_mask].repeat(N, 1)

        self._densification_postprocess(
            optimizer,
            new_xyz=new_xyz,
            new_r=new_rotation,
            new_s=new_scaling,
            new_o=new_opacities,
            new_sph_dc=new_features_dc,
            new_sph_rest=new_features_rest,
            new_w_dc=new_w_dc,
            new_w_rest=new_w_rest,
            new_localcode=new_localcode,
        )

        if no_data_idxs_tensor.numel() > 0:
            bool_tensor = torch.zeros(self._xyz.shape[0], dtype=torch.bool, device='cuda')
            bool_tensor[no_data_idxs_tensor] = True
            self._prune_points(optimizer, bool_tensor)
            logging.info(f"-------- Normal_Prune: {bool_tensor.sum()}")
        return len(new_xyz)

    def _curv_densify_and_split(self, optimizer, vis_idxs, point_pixel, normal_map, trans, op, N=2,):
        normal_curv = self.compute_normal_map_curvature(point_pixel, normal_map)
        normal_curv = (normal_curv - normal_curv.min()) / (normal_curv.max() - normal_curv.min())
        contri = (op ** normal_curv) * (trans ** (1 - normal_curv))

        split_idxs = []
        no_data_idxs = []
        radius = 0.01
        densities = self.compute_density_within_radius(self._xyz[vis_idxs], radius=radius)

        radius = 0.01
        tree = cKDTree(self._xyz[vis_idxs].detach().cpu().numpy())
        for i in range(vis_idxs.shape[0]):
            area_indices = torch.tensor(tree.query_ball_point(self._xyz[vis_idxs][i].detach().cpu().numpy(), radius)).cuda()
            contri_sum = contri[i] + contri[area_indices].sum()
            normal_at_point = normal_map[:, :, point_pixel[i, 1], point_pixel[i, 0]]
            if torch.all(normal_at_point == 0):
                no_data_idxs.append(vis_idxs[i].cpu().item())
            density = densities[i]

            if contri_sum < 0.0001 and density < 15:
                split_idxs.append(vis_idxs[i].cpu().item())

        split_idxs_tensor = torch.tensor(split_idxs, device='cuda')
        no_data_idxs_tensor = torch.tensor(no_data_idxs, device='cuda')

        _scaling = self.get_s
        selected_pts_mask = split_idxs_tensor
        if selected_pts_mask.numel() == 0:
            return 0

        stds = _scaling[selected_pts_mask].repeat(N, 1)
        means = torch.zeros((stds.size(0), 3), device="cuda")
        samples = torch.normal(mean=means, std=stds)
        rots = quaternion_to_matrix(self._rotation[selected_pts_mask]).repeat(N, 1, 1)
        new_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self._xyz[selected_pts_mask].repeat(N, 1)
        new_scaling = _scaling[selected_pts_mask].repeat(N, 1) / (0.8 * N)
        new_scaling = torch.clamp(new_scaling, max=self.max_scale, min=self.min_scale)
        new_scaling = self.s_inv_act(new_scaling)
        new_rotation = self._rotation[selected_pts_mask].repeat(N, 1)
        new_features_dc = self._features_dc[selected_pts_mask].repeat(N, 1)
        new_features_rest = self._features_rest[selected_pts_mask].repeat(N, 1)
        new_opacities = self._opacity[selected_pts_mask].repeat(N, 1)
        new_w_dc = self._w_correction_dc[selected_pts_mask].repeat(N, 1)
        new_w_rest = self._w_correction_rest[selected_pts_mask].repeat(N, 1)
        new_localcode = self._features_localcode[selected_pts_mask].repeat(N, 1)
        self._densification_postprocess(
            optimizer,
            new_xyz=new_xyz,
            new_r=new_rotation,
            new_s=new_scaling,
            new_o=new_opacities,
            new_sph_dc=new_features_dc,
            new_sph_rest=new_features_rest,
            new_w_dc=new_w_dc,
            new_w_rest=new_w_rest,
            new_localcode=new_localcode,
        )

        if no_data_idxs_tensor.numel() > 0:
            bool_tensor = torch.zeros(self._xyz.shape[0], dtype=torch.bool, device='cuda')
            bool_tensor[no_data_idxs_tensor] = True
            self._prune_points(optimizer, bool_tensor)
            logging.info(f"-------- Normal_Prune: {bool_tensor.sum()}")
        return len(new_xyz)

    def refine_gaussian_centers(self, optimizer, vis_idxs, point_pixel, normal_map, shift_amount=0.01, verbose=True):
        normals = self.extract_normals_from_normal_map(point_pixel, normal_map)
        refined_points = self._xyz[vis_idxs] + shift_amount * normals
        xyz_new = self._xyz.clone()
        xyz_new[vis_idxs] = refined_points

        optimizable_tensors = replace_xyz_to_optimizer(optimizer, xyz_new, "xyz")

        if verbose:
            logging.info(f"Updated {len(vis_idxs)} visible gaussian centers with shift amount {shift_amount}")

        self._xyz = optimizable_tensors["xyz"]

    def optimize_opacity(self, optimizer, vis_idxs, point_pixel, normal_map, gradient_threshold=0.1, verbose=True):
        normal_gradients = self.compute_normal_gradient(point_pixel, normal_map)
        opacities_new = self._opacity.clone()
        for i in range(vis_idxs.shape[0]):
            idx = vis_idxs[i].item()
            if normal_gradients[i] > gradient_threshold:
                opacities_new[idx] = min(1.0, self._opacity[idx] + 0.1)  # 增加透明度
            else:
                opacities_new[idx] = max(0.0, self._opacity[idx] - 0.1)  # 降低透明度

        optimizable_tensors = replace_tensor_to_optimizer(optimizer, opacities_new, "opacity")
        if verbose:
            logging.info(f"Updated opacity for {len(vis_idxs)} visible points based on normal gradients")

        self._opacity = optimizable_tensors["opacity"]

    def normal_opacity(self, optimizer, value=0.01, verbose=True):
        opacities_new = self.o_inv_act(torch.min(self.o_act(self._opacity), torch.ones_like(self._opacity) * value))
        optimizable_tensors = replace_tensor_to_optimizer(optimizer, opacities_new, "opacity")
        if verbose:
            logging.info(f"Updata opacity to {value}")
        self._opacity = optimizable_tensors["opacity"]

    def refine_gaussian_centers_opacity(self, optimizer, vis_idxs, point_pixel, normal_map, pose_theta, verbose=True):
        curv = self.compute_normal_map_curvature(point_pixel, normal_map).unsqueeze(1)
        normal = self.extract_normals_from_normal_map(point_pixel, normal_map)
        xyz_new = self._xyz.clone()
        opacities_new = self._opacity.clone()

        for i in range(vis_idxs.shape[0]):
            idx = vis_idxs[i].item()
            if xyz_new[vis_idxs].shape[0] == opacities_new[vis_idxs].shape[0]:
                xyz_op = torch.cat((xyz_new[idx], opacities_new[idx]), dim=0).float()
                normal_cur = torch.cat((normal[i], curv[i]), dim=0)
                theta = self.flatten(pose_theta)
                codebook = self.flatten(self.codebook)
                device = xyz_op.device
                normal_cur = normal_cur.to(device)
                theta = theta.to(device)
                codebook = codebook.to(device)
                concatenated = torch.cat((xyz_op, normal_cur, theta, codebook), dim=-1)
                mlp1_output = self.mlp1(concatenated)
                mlp2_output = self.mlp2(mlp1_output)
                a = 0.001
                xyz_new[idx] = xyz_new[idx] + a * mlp2_output[:3]
                opacities_new[idx] = opacities_new[idx] + a * mlp2_output[-1]
            else:
                continue

        optimizable_tensors_xyz = replace_xyz_to_optimizer(optimizer, xyz_new, "xyz")
        optimizable_tensors_op = replace_tensor_to_optimizer(optimizer, opacities_new, "opacity")
        if verbose:
            logging.info(f"Updated {len(vis_idxs)} visible gaussian centers and opacity")
        self._xyz = optimizable_tensors_xyz["xyz"]
        self._opacity = optimizable_tensors_op["opacity"]

    def loss_normal(self, vis_idxs, point_pixel, normal_map, frame):
        map_normals = self.extract_normals_from_normal_map(point_pixel, normal_map)
        points_normals = frame[:, :, 2][vis_idxs]
        epsilon = 1e-8
        map_normals = map_normals / (map_normals.norm(dim=1, keepdim=True) + epsilon)
        points_normals = points_normals / (points_normals.norm(dim=1, keepdim=True) + epsilon)
        dot_products = torch.sum(points_normals * map_normals, dim=1)
        valid_mask = (dot_products > 0)
        normal_loss = (1 - dot_products[valid_mask]).mean()

        return normal_loss

    def loss_scale(self, vis_idxs, point_pixel, normal_map, scale):
        curvature = self.compute_normal_map_curvature(point_pixel, normal_map)
        curvature = torch.clamp(curvature, min=1e-8)
        S_x = scale[vis_idxs][:, 0]
        S_y = scale[vis_idxs][:, 1]
        scale_loss = torch.exp(-1 / (curvature * (S_x + S_y) + 1e-8)).mean()
        return scale_loss

    def loss_flat(self, vis_idxs, point_pixel, normal_map, scale, theta):
        curvature = self.compute_normal_map_curvature(point_pixel, normal_map)
        curvature = torch.clamp(curvature, min=1e-8)
        diff = self._xyz[vis_idxs].unsqueeze(1) - theta
        distances = torch.norm(diff, dim=2)
        closest_joint_indices = torch.argmin(distances, dim=1)
        closest_distances = distances[torch.arange(self._xyz[vis_idxs].shape[0]), closest_joint_indices]
        closest_distances = torch.clamp(closest_distances, min=1e-8)
        S_z = scale[vis_idxs][:, 2]
        scale_flat = (0.01 * torch.exp(-1 / (curvature * S_z + 1e-8)) + 0.01 * torch.exp(-1 / (closest_distances * S_z + 1e-8))).mean()
        return scale_flat

    def prune_points(self, optimizer, min_opacity, max_screen_size, verbose=True):
        opacity = self.o_act(self._opacity)
        prune_mask = (opacity < min_opacity).squeeze()

        if max_screen_size:
            big_points_vs = self.max_radii2D > max_screen_size
            prune_mask = torch.logical_or(prune_mask, big_points_vs)
            self.max_radii2D = torch.zeros_like(self.max_radii2D)
        self._prune_points(optimizer, prune_mask)
        if verbose:
            logging.info(f"Prune: {prune_mask.sum()}")

    def _prune_points(self, optimizer, mask):
        valid_points_mask = ~mask
        optimizable_tensors = prune_optimizer(
            optimizer,
            valid_points_mask,
            exclude_names=self.op_update_exclude,)
        self._xyz = optimizable_tensors["xyz"]
        if getattr(self, "color_memory", None) is None:
            self._features_dc = optimizable_tensors["f_dc"]
            self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]
        self._w_correction_dc = optimizable_tensors["w_dc"]
        self._w_correction_rest = optimizable_tensors["w_rest"]
        self._features_localcode = optimizable_tensors["f_localcode"]
        self.xyz_gradient_accum = self.xyz_gradient_accum[valid_points_mask]
        self.xyz_gradient_denom = self.xyz_gradient_denom[valid_points_mask]
        self.max_radii2D = self.max_radii2D[valid_points_mask]
        return

    @torch.no_grad()
    def regaussian(self, optimizer, max_scale=0.03):
        _scaling = self.get_s
        selected_pts_mask = torch.max(_scaling, dim=1).values > max_scale
        step = 0
        before_num = self.N

        while selected_pts_mask.any():
            fg_xyz = self._xyz[selected_pts_mask]
            fg_scale = _scaling[selected_pts_mask]
            fg_frame = quaternion_to_matrix(self._rotation[selected_pts_mask])

            axis_ind = torch.argmax(fg_scale, dim=1)
            axis_scale = fg_scale.max(dim=1).values
            axis_dir = torch.gather(fg_frame, dim=2, index=axis_ind[:, None, None].expand(-1, 3, -1)).squeeze(-1)  # N,3

            new_x1 = fg_xyz + axis_dir.squeeze() * axis_scale[:, None] / 2.0
            new_x2 = fg_xyz - axis_dir.squeeze() * axis_scale[:, None] / 2.0
            new_xyz = torch.cat([new_x1, new_x2], dim=0).reshape(-1, 3)
            new_scaling = _scaling[selected_pts_mask]
            new_scaling = torch.scatter(new_scaling, dim=1, index=axis_ind[:, None], src=axis_scale[:, None] / 2.0,).repeat(2, 1)
            new_scaling = torch.clamp(new_scaling, max=self.max_scale, min=self.min_scale)
            new_scaling = self.s_inv_act(new_scaling)

            new_rotation = self._rotation[selected_pts_mask].repeat(2, 1)
            new_features_dc = self._features_dc[selected_pts_mask].repeat(2, 1)
            new_features_rest = self._features_rest[selected_pts_mask].repeat(2, 1)
            new_opacities = self._opacity[selected_pts_mask].repeat(2, 1)
            new_w_dc = self._w_correction_dc[selected_pts_mask].repeat(2, 1)
            new_w_rest = self._w_correction_rest[selected_pts_mask].repeat(2, 1)
            new_localcode = self._features_localcode[selected_pts_mask].repeat(2, 1)

            self._densification_postprocess(
                optimizer,
                new_xyz=new_xyz.float(),
                new_r=new_rotation.float(),
                new_s=new_scaling.float(),
                new_o=new_opacities.float(),
                new_sph_dc=new_features_dc.float(),
                new_sph_rest=new_features_rest.float(),
                new_w_dc=new_w_dc.float(),
                new_w_rest=new_w_rest.float(),
                new_localcode=new_localcode.float(),)
            prune_filter = torch.cat((selected_pts_mask,torch.zeros(2 * selected_pts_mask.sum(), device="cuda", dtype=bool),))
            self._prune_points(optimizer, prune_filter)

            step += 1
            logging.info(f"Regaussian-[{step}], {selected_pts_mask.sum()} ({selected_pts_mask.float().mean()*100}% pts-scale>{max_scale})")
            _scaling = self.get_s
            selected_pts_mask = torch.max(_scaling, dim=1).values > max_scale

        logging.info(f"Re-gaussian: {before_num} -> {self.N}")
        return

    def reset_opacity(self, optimizer, value=0.01, verbose=True):
        opacities_new = self.o_inv_act(torch.min(self.o_act(self._opacity), torch.ones_like(self._opacity) * value))
        optimizable_tensors = replace_tensor_to_optimizer(optimizer, opacities_new, "opacity")
        if verbose:
            logging.info(f"Reset opacity to {value}")
        self._opacity = optimizable_tensors["opacity"]

    def load(self, ckpt):
        self._xyz = nn.Parameter(torch.as_tensor(ckpt["_xyz"], dtype=torch.float32))
        self._features_dc = nn.Parameter(torch.as_tensor(ckpt["_features_dc"], dtype=torch.float32))
        self._features_rest = nn.Parameter(torch.as_tensor(ckpt["_features_rest"], dtype=torch.float32))
        self._opacity = nn.Parameter(torch.as_tensor(ckpt["_opacity"], dtype=torch.float32))
        self._scaling = nn.Parameter(torch.as_tensor(ckpt["_scaling"], dtype=torch.float32))
        self._rotation = nn.Parameter(torch.as_tensor(ckpt["_rotation"], dtype=torch.float32))
        self._w_correction_dc = nn.Parameter(torch.as_tensor(ckpt["_w_correction_dc"], dtype=torch.float32))
        self._w_correction_rest = nn.Parameter(torch.as_tensor(ckpt["_w_correction_rest"], dtype=torch.float32))
        self._features_localcode = nn.Parameter(torch.as_tensor(ckpt["_features_localcode"], dtype=torch.float32))

        self.xyz_gradient_accum = torch.as_tensor(ckpt["xyz_gradient_accum"], dtype=torch.float32)
        self.xyz_gradient_denom = torch.as_tensor(ckpt["xyz_gradient_denom"], dtype=torch.int64)
        self.max_radii2D = torch.as_tensor(ckpt["max_radii2D"], dtype=torch.float32)

        if "add_bones.dt_list" in ckpt.keys():
            self.add_bones.total_t = ckpt["add_bones.dt_list"].shape[0]
            self.add_bones.dt_list = nn.Parameter(torch.as_tensor(ckpt["add_bones.dt_list"], dtype=torch.float32))
            self.add_bones.dr_list = nn.Parameter(torch.as_tensor(ckpt["add_bones.dr_list"], dtype=torch.float32))
        self.load_state_dict(ckpt, strict=True)
        self._init_act(self.max_scale, self.min_scale)
        return