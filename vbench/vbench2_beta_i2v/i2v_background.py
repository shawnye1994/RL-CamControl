import io
import os
import cv2
import json
import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from vbench.distributed import get_world_size, distribute_list_to_rank, gather_list_of_dict  # ADD

from dreamsim import dreamsim
from vbench2_beta_i2v.utils import load_video, load_i2v_dimension_info, dreamsim_transform, dreamsim_transform_Image
import logging
logging.basicConfig(level = logging.INFO,format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def i2v_background(dream_model, video_pair_list, device):
    video_results = []
    sim_list = []

    max_weight = 0.4
    mean_weight = 0.3
    min_weight = 0.3

    image_transform = dreamsim_transform_Image(224)
    frames_transform = dreamsim_transform(224)

    for image_path, video_path in tqdm(video_pair_list):
        # input image preprocess & extract feature
        input_image = image_transform(Image.open(image_path))
        input_image = input_image.unsqueeze(0)
        input_image = input_image.to(device)
        input_image_features = dream_model.embed(input_image)
        input_image_features = F.normalize(input_image_features, dim=-1, p=2)

        # get frames from video
        images = load_video(video_path)
        images = frames_transform(images)

        # calculate sim between input image and frames in generated video
        conformity_scores = []
        consec_scores = []
        for i in range(len(images)):
            with torch.no_grad():
                image = images[i].unsqueeze(0)
                image = image.to(device)
                image_features = dream_model.embed(image)
                image_features = F.normalize(image_features, dim=-1, p=2)
                if i != 0:
                    sim_consec = max(0.0, F.cosine_similarity(former_image_features, image_features).item())
                    consec_scores.append(sim_consec)
                sim_to_input = max(0.0, F.cosine_similarity(input_image_features, image_features).item())
                conformity_scores.append(sim_to_input)
                former_image_features = image_features

        video_score = max_weight * np.max(conformity_scores) + \
            mean_weight * np.mean(consec_scores) + \
            min_weight * np.min(consec_scores)

        sim_list.append(video_score)
        video_results.append({'image_path': image_path, 'video_path': video_path, 'video_results': video_score})
    return np.mean(sim_list), video_results


def compute_i2v_background(json_dir, device, submodules_list, **kwargs):
    # Decide where DreamSim should cache its models
    cache_root = os.environ.get('VBENCH_CACHE_DIR',
                                os.path.join(os.path.expanduser('~'), '.cache', 'vbench'))
    dreamsim_cache_dir = os.path.join(cache_root, 'dreamsim')

    # This will store/load all DreamSim + DINO weights from dreamsim_cache_dir
    # Add delay to avoid CUDA peer mapping exhaustion in multi-process environment
    import time
    import torch.distributed as dist
    if dist.is_initialized():
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        # Stagger model loading across ranks to avoid memory contention
        time.sleep(rank * 2.0)  # 2 second delay per rank

    try:
        dream_model, preprocess = dreamsim(pretrained=True, cache_dir=dreamsim_cache_dir)
    except RuntimeError as e:
        if "peer mapping resources exhausted" in str(e):
            # If CUDA peer mapping fails, try with CPU fallback or reduced memory usage
            print(f"CUDA peer mapping exhausted for rank {dist.get_rank() if dist.is_initialized() else 'N/A'}, retrying with delay...")
            time.sleep(5.0)
            dream_model, preprocess = dreamsim(pretrained=True, cache_dir=dreamsim_cache_dir)
        else:
            raise

    resolution = submodules_list['resolution']
    logger.info("Initialize DreamSim success")

    video_pair_list, _ = load_i2v_dimension_info(json_dir, dimension='i2v_background', lang='en', resolution=resolution)

    # ADD: shard work across ranks
    video_pair_list = distribute_list_to_rank(video_pair_list)

    all_results, video_results = i2v_background(dream_model, video_pair_list, device)

    # ADD: gather and compute global mean
    if get_world_size() > 1:
        video_results = gather_list_of_dict(video_results)
        all_results = sum(d["video_results"] for d in video_results) / len(video_results)

    return all_results, video_results
