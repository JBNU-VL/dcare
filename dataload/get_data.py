from dataload.people_snapshot import Dataset as InstantAvatarDataset
from dataload.zju_mocap import Dataset as ZJUDataset
from dataload.data_provider import RealDataOptimizablePoseProviderPose
from dataload.in_wild import Dataset as InstantAvatarWildDataset
import logging

def prepare_real_seq(seq_name, dataset_mode, split="train", image_zoom_ratio=0.5, balance=False, ins_avt_wild_start_end_skip=None,):
    logging.info("Prepare real seq: {}".format(seq_name))
    if dataset_mode == "people_snapshot":
        dataset = InstantAvatarDataset(
            noisy_flag=False,
            data_root="./data/people_snapshot/",
            video_name=seq_name,
            split=split,
            image_zoom_ratio=image_zoom_ratio,
        )
    elif dataset_mode == "zju":
        dataset = ZJUDataset(
            data_root="./data/zju_mocap",
            video_name=seq_name,
            split=split,
            image_zoom_ratio=image_zoom_ratio,
        )
    elif dataset_mode == "in_wild":
        if image_zoom_ratio != 1.0:
            logging.warning(f"Check! in the wild data should use 1.0, but got {image_zoom_ratio}")
        dataset = InstantAvatarWildDataset(
            data_root="./data/in_wild",
            video_name=seq_name,
            split=split,
            image_zoom_ratio=image_zoom_ratio,
            start_end_skip=ins_avt_wild_start_end_skip,
        )
    else:
        raise NotImplementedError("Unknown mode: {}".format(dataset_mode))
    optimizable_data_provider = RealDataOptimizablePoseProviderPose(dataset, balance=balance,)
    return optimizable_data_provider, dataset
