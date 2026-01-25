import torch
import torch.nn as nn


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

def cam_pose_detection(vid):
    """
    Args:
        vid: source video, (B, T, C, H, W), pixel value in range of [0, 1]
    Return:
        out_pose: detected camera pose: (B, T, 4, 4), target camera pose of each target video frame
    """
    # TODO
    out_pose = None
    return out_pose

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