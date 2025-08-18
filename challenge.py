from utils.solver import TGFitter
import torch
from utils import test

torch.cuda.empty_cache()
dataset_mode = "in_wild"
seq_name = "youtube_10"

profile_fn = "./settings/in_wild.yaml"
log_dir = f"./output/{seq_name}"

solver = TGFitter(
    log_dir=log_dir,
    profile_fn=profile_fn,
    template_model_path="./data/smpl_model/SMPL_NEUTRAL.pkl",
    device=torch.device("cuda:0"),
)

data_provider, trainset = solver.prepare_real_seq(seq_name, dataset_mode, split="train", ins_avt_wild_start_end_skip=(0, 1000000, 4))
_, optimized_seq = solver.run(data_provider)
solver.eval_fps(solver.load_saved_model(), optimized_seq, rounds=10)

test(
    solver,
    seq_name=seq_name,
    tto_flag=True,
    tto_step=50,
    tto_decay=20,
    dataset_mode=dataset_mode,
    pose_base_lr=4e-3,
    pose_rest_lr=4e-3,
    trans_lr=4e-3,
    training_optimized_seq=optimized_seq,
)