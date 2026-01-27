import torch
import torch.nn as nn
import cv2
import os
from pathlib import Path
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri

def extract_all_frames(video_path, output_folder='frames'):
    # Create output folder if it doesn't exist
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    # Open the video file
    cap = cv2.VideoCapture(video_path)
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"FPS: {fps}")
    print(f"Total frames: {total_frames}")
    
    frame_count = 0
    
    while True:
        # Read frame
        success, frame = cap.read()
        
        if not success:
            break
        
        # Save frame as image
        frame_filename = os.path.join(output_folder, f'frame_{frame_count:04d}.jpg')
        cv2.imwrite(frame_filename, frame)
        
        frame_count += 1
        
        if frame_count % 100 == 0:
            print(f"Extracted {frame_count} frames...")
    
    cap.release()
    print(f"Extraction complete! Total frames extracted: {frame_count}")

def preprocess_video(vid_path, pretrained_vggt_path='facebook/VGGT-1B'):
    if vid_path.endswith('.mp4'):
        vid_name = os.path.splitext(os.path.basename(vid_path))[0]
        frame_path = f'./{vid_name}_frames'
        extract_all_frames(vid_path, output_folder=frame_path)
        frame_list = [str(p) for p in list(Path(frame_path).glob('*.jpg'))]
    else:
        frame_list = [str(p) for p in list(Path(vid_path).glob('*.jpg'))]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    model = VGGT.from_pretrained(pretrained_vggt_path).to(device)

    images = load_and_preprocess_images(frame_list).to(device)

    with torch.no_grad():
        with torch.cuda.amp.autocast(dtype=dtype):
            if len(images.shape) == 4:
                images = images.unsqueeze(0)
            aggregated_tokens_list, patch_start_idx = model.aggregator(images)
        # Predict Cameras
        pose_enc = model.camera_head(aggregated_tokens_list)[-1]
        # Extrinsic and intrinsic matrices, following OpenCV convention (camera from world)
        extrinsics, intrinsics = pose_encoding_to_extri_intri(pose_enc, images.shape[-2:])
        depth, depth_conf = model.depth_head(aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx)

    return extrinsics, intrinsics, depth, depth_conf

class CamWarpReward(nn.Module):
    def __init__(self) -> None:
        """
        pixel mse contributes to the multiview consistency.
        pose angle similarity contributes to the camera control.
        """
        super().__init__()

    def forward(self, src_vid, tgt_pose, pred_vid, reward_type='pixel_mse'):
        """
        Args:
            src_vid: source video, (B, T, C, H, W), pixel value in range of [0, 1]
            tgt_pose: target camera pose, (B, T, 4, 4), target camera pose of each target video frame
            reward_type: "pixel_mse" for pixel-mse between warped video and current pred_vid
                         "pose_angle" for consine similarity (or other angle metrics) between target pose and predicted pose
        Return:
            reward: scalar reward, (B,), with value in range of [0, 1]
        """
        # warp the src_vid given tgt_pos, then compute the reward
        assert reward_type in ["pixel_mse", "pose_angle"], "invalid reward type for camera warp reward"
        if self.reward_type == "pixel_mse":
            warp_vid, warp_mask = warp_video(src_vid, tgt_pose)
            reward = torch.square(warp_vid - pred_vid) * warp_mask
            # normalize
            reward = reward.sum() / warp_mask.sum()
        elif self.reward_type == "pose_angle":
            pred_pose = cam_pose_detection(pred_vid)
            # TODO: Compute similarity of two pose angle
            ## !!! If we use model-detected pose for the real video, investigate if it is beneficial for eliminating the
            # systematic detection error introduced by the pose detection model !!!!
            reward = pred_pose * tgt_pose / (torch.norm(tgt_pose) * torch.norm(pred_pose))

        return reward

# TODO: Camera warpping and camera pose detection related util functions

def warp_video(src_vid, tgt_pos):
    """
    Args:
        src_vid: source video, (B, T, C, H, W), pixel value in range of [0, 1]
        tgt_pos: target camera pose: (B, T, 4, 4), target camera pose of each target video frame
    Return:
        out_vid: warpped video, (B, T, C, H, W), pixel value in range of [0, 1]
        warp_mask: the corresponding binary visibility mask of out_vid, with shape (B, T, C, H, W)
                   warp_mask[i] = 0 -> invisible pixel point; warp_mask[i] = 1 -> visible pixel point
    """
    # TODO
    out_vid, warp_mask = None
    return out_vid, warp_mask

# TODO: Random video camera pose sampling
def rand_cam_pose_sampling(init_pose):
    """
    Randomly sample target video camera pose
    Args:
        init_pose: (B, T, 4, 4)
    Return:
        tgt_pose: (B, T, 4, 4)
    """
    tgt_pose = None
    return tgt_pose