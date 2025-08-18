from utils.solver import TGFitter
import torch
from utils import test

torch.cuda.empty_cache()
dataset_mode = "zju"
seq_name = "my_377"

profile_fn = "./settings/zju.yaml"
log_dir = f"./output/{seq_name}"

solver = TGFitter(
    log_dir=log_dir,
    profile_fn=profile_fn,
    template_model_path="./data/smpl-meta/SMPL_NEUTRAL.pkl",
    device=torch.device("cuda:0"),
)

data_provider, trainset = solver.prepare_real_seq(seq_name, dataset_mode, split="train")
_, optimized_seq = solver.run(data_provider)
solver.eval_fps(solver.load_saved_model(), optimized_seq, rounds=10)

test(
    solver,
    seq_name=seq_name,
    tto_flag=True,
    tto_step=50,
    tto_decay=10,
    dataset_mode=dataset_mode,
    pose_base_lr=3e-3,
    pose_rest_lr=3e-3,
    trans_lr=3e-3,
)