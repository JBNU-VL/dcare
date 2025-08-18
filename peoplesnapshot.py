from utils.solver import TGFitter
import torch
from utils import test

torch.cuda.empty_cache()
dataset_mode = "people_snapshot"
seq_name = "female-3-casual"

profile_fn = "./settings/people.yaml"
log_dir = f"./output/{seq_name}"

solver = TGFitter(
    log_dir=log_dir,
    profile_fn=profile_fn,
    mode="human",
    template_model_path="./data/smpl_model/SMPL_MALE.pkl",
    device=torch.device("cuda:0"),
    FAST_TRAINING=False,
)

data_provider, trainset = solver.prepare_real_seq(seq_name, dataset_mode, split="train")
_, optimized_seq = solver.run(data_provider)
solver.eval_fps(solver.load_saved_model(), optimized_seq, rounds=10)

test(
    solver,
    seq_name=seq_name,
    tto_flag=True,
    tto_step=160,
    tto_decay=50,
    dataset_mode=dataset_mode,
    pose_base_lr=3e-3,
    pose_rest_lr=3e-3,
    trans_lr=3e-3,
)

