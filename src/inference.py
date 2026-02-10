#!/usr/bin/env python3
"""
WAN2.2 I2V 推理脚本 —— 支持逐步保存采样中间结果视频。

使用方法:
    python inference_with_sde_pipe.py \
        --model_path "Wan-AI/Wan2.2-TI2V-5B" \
        --image_path "/gpfs-flash/junlab/yexi24-postdoc/xiaoyang/Track4GenData/correct/result/t4g/epoch_000_step_148/standard_test_generated_videos/init_frames/a bald eagle flying over a tree filled forest.png" \
        --prompt "a bald eagle flying over a tree filled forest" \
        --output_dir ./output \
        --num_inference_steps 40 \
        --save_every_n_steps 5 \
        --use_sde

参数说明:
    --noise_path    可选，预先生成的噪声 .pt 文件路径
    --use_sde       启用 SDE 随机采样（使用 sde_step_with_logprob）
    --deterministic 使用确定性 ODE 步（sde_step_with_logprob 中 determistic=True）
    --save_every_n_steps  每隔 N 步解码并保存一次中间视频（默认 5）
    --save_latents  额外保存每一步的 latent tensor（可用于后续分析）
"""

import os
import sys
import argparse
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm

# ---- 确保本地模块可被 import ----
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from diffusers import WanImageToVideoPipeline, AutoencoderKLWan
from wan_pipeline_with_logprob import sde_step_with_logprob
from wan22_flow_match_utils import FlowMatchSchedulerWan


# ==============================================================================
# 工具函数
# ==============================================================================

def load_pipeline(model_path: str, scheduler=None, device: str = "cuda", dtype=torch.bfloat16):
    """加载 WAN2.2 I2V pipeline，替换 scheduler 为自定义 scheduler。"""
    print(f"[INFO] Loading VAE from {model_path} ...")
    vae = AutoencoderKLWan.from_pretrained(model_path, subfolder="vae", torch_dtype=torch.float32)

    print(f"[INFO] Loading pipeline from {model_path} ...")
    pipe = WanImageToVideoPipeline.from_pretrained(
        model_path, vae=vae, torch_dtype=dtype,
    )

    # 替换为 FlowMatchSchedulerWan（sde_step_with_logprob 依赖其 sigmas 属性）
    if scheduler is None:
        print(f" Using default scheduler: FlowMatchSchedulerWan")
        pipe.scheduler = FlowMatchSchedulerWan()
    else:
        pipe.scheduler = scheduler
        print(f"[INFO!!!!] Replaced scheduler with {scheduler.__class__.__name__}.")

    pipe = pipe.to(device)
    return pipe


def decode_latents_to_video(pipe, latents: torch.Tensor, device: str):
    """
    将 latent tensor 解码为视频帧 (B, T, C, H, W), 取值范围 [0,1]。
    """
    latents = latents.to(dtype=pipe.vae.dtype, device=device)
    z_dim = int(pipe.vae.config.z_dim)

    latents_mean = (
        torch.tensor(pipe.vae.config.latents_mean, device=device, dtype=latents.dtype)
        .view(1, z_dim, 1, 1, 1)
    )
    latents_std_inv = (
        1.0
        / torch.tensor(pipe.vae.config.latents_std, device=device, dtype=latents.dtype)
    ).view(1, z_dim, 1, 1, 1)

    # 反归一化
    latents_unnorm = latents / latents_std_inv + latents_mean

    # VAE 解码
    video_bcthw = pipe.vae.decode(latents_unnorm, return_dict=False)[0]
    video_btchw = pipe.video_processor.postprocess_video(video_bcthw, output_type="pt")
    return video_btchw  # (B, T, C, H, W) in [0,1]


def save_video_mp4(video_tensor: torch.Tensor, path: str, fps: int = 24):
    """
    将 (T, C, H, W) 视频 tensor 保存为 mp4。
    """
    import imageio

    if video_tensor.ndim == 4 and video_tensor.shape[1] == 3:
        video_tensor = video_tensor.permute(0, 2, 3, 1)  # (T,H,W,C)
    video_np = (video_tensor.clamp(0, 1).cpu().float().numpy() * 255).astype(np.uint8)
    frames = [frame for frame in video_np]
    imageio.mimsave(path, frames, fps=fps, codec="libx264", format="FFMPEG")


def encode_first_frame(pipe, image_tensor, device):
    """
    将首帧图像通过 VAE 编码并归一化为 latent condition。

    Args:
        pipe: WanImageToVideoPipeline
        image_tensor: (1, C, H, W) in [0,1], float32
        device: 目标设备

    Returns:
        condition: (1, z, 1, h, w) 归一化后的 latent condition
    """
    z_dim = int(pipe.vae.config.z_dim)

    video_condition = image_tensor.unsqueeze(2)  # (1, C, 1, H, W)
    enc = pipe.vae.encode(video_condition.to(device=device, dtype=pipe.vae.dtype))
    if hasattr(enc, "latent_dist"):
        latent_condition = enc.latent_dist.mode()
    elif hasattr(enc, "latents"):
        latent_condition = enc.latents
    else:
        raise AttributeError("Cannot access latents from VAE encoder output.")

    latents_mean = (
        torch.tensor(pipe.vae.config.latents_mean, device=device, dtype=latent_condition.dtype)
        .view(1, z_dim, 1, 1, 1)
    )
    latents_std_inv = (
        1.0
        / torch.tensor(pipe.vae.config.latents_std, device=device, dtype=latent_condition.dtype)
    ).view(1, z_dim, 1, 1, 1)

    condition = (latent_condition - latents_mean) * latents_std_inv  # (1, z, 1, h, w)
    return condition


# ==============================================================================
# 主推理函数
# ==============================================================================

@torch.no_grad()
def inference_with_sde_pipe(
    pipe,
    image: Image.Image,
    prompt: str,
    negative_prompt: str = "",
    num_frames: int = 49,
    height: int = 704,
    width: int = 1280,
    num_inference_steps: int = 40,
    guidance_scale: float = 5.0,
    seed: int = 42,
    use_sde: bool = True,
    deterministic: bool = False,
    fps: int = 24,
    latents: torch.Tensor = None,
    save_latents: bool = False,
    output_dir: str = None,
):
    """
    WAN2.2 I2V 推理，支持在采样过程中保存中间视频。

    Args:
        pipe:               已加载的 WanImageToVideoPipeline
        image:              首帧 PIL Image
        prompt:             文本 prompt
        negative_prompt:    负面 prompt
        num_frames:         生成视频帧数
        height, width:      输出分辨率
        num_inference_steps: 去噪步数
        guidance_scale:     CFG 系数
        seed:               随机种子
        output_dir:         输出目录
        use_sde:            是否使用 SDE 采样 (sde_step_with_logprob)
        deterministic:      True = ODE 步 (无随机噪声); 仅在 use_sde=True 时生效
        fps:                保存视频帧率
        latents:            预先生成的噪声 tensor (可选)
        save_latents:       是否额外保存每步 latent
    """
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    device = pipe._execution_device
    do_cfg = guidance_scale > 1.0

    # ===================== 1. 编码 prompt =====================
    print("[1/6] Encoding prompt ...")
    prompt_embeds, negative_prompt_embeds = pipe.encode_prompt(
        prompt=prompt,
        negative_prompt=negative_prompt,
        do_classifier_free_guidance=do_cfg,
        num_videos_per_prompt=1,
        max_sequence_length=512,
        device=device,
    )
    transformer_dtype = pipe.transformer.dtype
    prompt_embeds = prompt_embeds.to(transformer_dtype)
    if negative_prompt_embeds is not None:
        negative_prompt_embeds = negative_prompt_embeds.to(transformer_dtype)

    # ===================== 2. 编码首帧图像 =====================
    print("[2/6] Encoding first frame ...")
    img_tensor = pipe.video_processor.preprocess(image, height=height, width=width)
    img_tensor = img_tensor.to(device, dtype=torch.float32)  # (1, C, H, W)

    condition = encode_first_frame(pipe, img_tensor, device)  # (1, z, 1, h, w)

    z_dim = int(pipe.vae.config.z_dim)

    # ===================== 3. 设置 timesteps =====================
    print("[3/6] Setting up timesteps ...")
    pipe.scheduler.set_timesteps(num_inference_steps=num_inference_steps, shift=5)
    timesteps = pipe.scheduler.timesteps

    # ===================== 4. 准备 latents (噪声) =====================
    print("[4/6] Preparing latents ...")
    num_latent_frames = (num_frames - 1) // int(pipe.vae_scale_factor_temporal) + 1
    latent_h = height // int(pipe.vae_scale_factor_spatial)
    latent_w = width // int(pipe.vae_scale_factor_spatial)

    if latents is None:
        generator = torch.Generator(device=device).manual_seed(seed)
        latents = torch.randn(
            (1, z_dim, num_latent_frames, latent_h, latent_w),
            device=device,
            dtype=torch.float32,
            generator=generator,
        )
    else:
        latents = latents.to(device=device, dtype=torch.float32)
        assert latents.shape == (1, z_dim, num_latent_frames, latent_h, latent_w), (
            f"Noise shape mismatch: expected {(1, z_dim, num_latent_frames, latent_h, latent_w)}, "
            f"got {latents.shape}"
        )
    print(f" Initial Latent shape: {latents.shape}")

    # ===================== 5. I2V 首帧 mask =====================
    # mask=0 表示该帧是首帧条件（不参与去噪），mask=1 表示参与去噪
    first_frame_mask = torch.ones(
        1, 1, num_latent_frames, latent_h, latent_w,
        dtype=torch.float32, device=device,
    )
    first_frame_mask[:, :, 0] = 0

    # transformer 的 patch size，用于构造 expand_timesteps
    ps = int(pipe.transformer.config.patch_size[1])  # 通常为 2

    # ===================== 6. 去噪循环 =====================
    print(f"[5/6] Denoising ({len(timesteps)} steps, "
          f"{'SDE' if use_sde else 'ODE (scheduler.step)'}"
          f"{', deterministic' if (use_sde and deterministic) else ''}) ...")

    all_latents_list = []
    all_log_probs = []
    step_mode = "sde" if use_sde else "scheduler"

    for i, t in enumerate(tqdm(timesteps, desc="Sampling")):
        # --- 构建 transformer 输入 ---
        # 首帧替换为 condition，其余帧使用当前 latents
        latent_model_input = (1.0 - first_frame_mask) * condition + first_frame_mask * latents
        latent_model_input = latent_model_input.to(transformer_dtype)

        # expand_timesteps: 首帧 patch 的 timestep=0，其余 patch 使用当前 t
        temp_ts = (first_frame_mask[0, 0][:, ::ps, ::ps] * t).flatten()  # (seq_len,)
        timestep_expanded = temp_ts.unsqueeze(0).to(device=device, dtype=transformer_dtype)  # (1, seq_len)

        # --- 前向预测 ---
        noise_pred = pipe.transformer(
            hidden_states=latent_model_input,
            timestep=timestep_expanded,
            encoder_hidden_states=prompt_embeds,
            encoder_hidden_states_image=None,
            attention_kwargs=None,
            return_dict=False,
        )[0]

        # --- Classifier-Free Guidance ---
        if do_cfg:
            noise_uncond = pipe.transformer(
                hidden_states=latent_model_input,
                timestep=timestep_expanded,
                encoder_hidden_states=negative_prompt_embeds,
                encoder_hidden_states_image=None,
                attention_kwargs=None,
                return_dict=False,
            )[0]
            noise_pred = noise_uncond + guidance_scale * (noise_pred - noise_uncond)

        # --- 采样步 ---
        if use_sde:
            latents, log_prob, prev_mean, std_dev = sde_step_with_logprob(
                pipe.scheduler,
                noise_pred.float(),
                t.unsqueeze(0),     # scalar timestep for sigma lookup
                latents.float(),
            )
            all_log_probs.append(log_prob.cpu())
        else:
            # 使用 scheduler 的标准 step（ODE）
            latents = pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

        # 记录 latent
        if save_latents:
            all_latents_list.append(latents.cpu().clone())


    # ===================== 7. 最终输出 =====================
    print("[6/6] Generating final video ...")
    # 确保 transformer 在 CPU（释放显存给 VAE）
    if next(pipe.transformer.parameters()).device != torch.device("cpu"):
        pipe.transformer.to("cpu")
        torch.cuda.empty_cache()

    final_latents = (1.0 - first_frame_mask) * condition + first_frame_mask * latents
    
    # --- DEBUG: 检查 latent 统计信息 ---
    print(f"[DEBUG] Final Latents stats:")
    print(f"  Mean: {final_latents.mean().item():.4f}")
    print(f"  Std:  {final_latents.std().item():.4f}")
    print(f"  Min:  {final_latents.min().item():.4f}")
    print(f"  Max:  {final_latents.max().item():.4f}")
    if torch.isnan(final_latents).any():
        print("  [WARNING] Latents contain NaNs!")
    

    final_video = decode_latents_to_video(pipe, final_latents, device)

    # --- DEBUG: 检查 Condition（首帧）统计 ---
    print(f"[DEBUG] Condition stats:")
    print(f"  Mean: {condition.mean().item():.4f}")
    print(f"  Std:  {condition.std().item():.4f}")
    # --- DEBUG: 检查 Video 统计信息 ---
    print(f"[DEBUG] Decoded Video stats (before saving):")
    print(f"  Mean: {final_video.float().mean().item():.4f}")
    print(f"  Min:  {final_video.min().item():.4f}")
    print(f"  Max:  {final_video.max().item():.4f}")

    if output_dir:
        try:
            import re
            # 将 prompt 转为合法文件名: 去除特殊字符, 空格转下划线, 截断长度
            safe_prompt = re.sub(r'[\\/*?:"<>|]', "", prompt).strip().replace(" ", "_")
            # 限制文件名长度，避免过长
            safe_prompt = safe_prompt[:100]
            if not safe_prompt:
                safe_prompt = "final"
            final_path = os.path.join(output_dir, f"{safe_prompt}.mp4")
        except Exception as e:
            print(f"[WARNING] Error generating final path: {e}, using default path")
            final_path = os.path.join(output_dir, "final.mp4")
        save_video_mp4(final_video[0], final_path, fps=fps)
        print(f"  -> Final video: {final_path}")

        # 保存所有 latents（如果开启）
        if save_latents and all_latents_list:
            latent_save_path = os.path.join(output_dir, "all_latents.pt")
            torch.save(all_latents_list, latent_save_path)
            print(f"  -> Saved latents: {latent_save_path}")

        if all_log_probs:
            logprob_path = os.path.join(output_dir, "log_probs.pt")
            torch.save(all_log_probs, logprob_path)
            print(f"  -> Saved log probs: {logprob_path}")

        print(f"\n[DONE] All results saved to: {output_dir}")
    return final_video


@torch.no_grad()
def inference_with_sde_modelpath(
    model_path: str,
    image: Image.Image,
    prompt: str,
    scheduler: None,
    negative_prompt: str = "",
    num_frames: int = 49,
    height: int = 704,
    width: int = 1280,
    num_inference_steps: int = 40,
    guidance_scale: float = 5.0,
    seed: int = 42,
    use_sde: bool = True,
    deterministic: bool = False,
    fps: int = 24,
    latents: torch.Tensor = None,
    save_latents: bool = False,
    output_dir: str = None,
):
    """
    WAN2.2 I2V 推理，支持在采样过程中保存中间视频。

    Args:
        model_path:         模型路径
        image:              首帧 PIL Image
        prompt:             文本 prompt
        scheduler:          自定义 scheduler (可选，默认为 FlowMatchSchedulerWan)
        negative_prompt:    负面 prompt
        num_frames:         生成视频帧数
        height, width:      输出分辨率
        num_inference_steps: 去噪步数
        guidance_scale:     CFG 系数
        seed:               随机种子
        output_dir:         输出目录
        use_sde:            是否使用 SDE 采样 (sde_step_with_logprob)
        deterministic:      True = ODE 步 (无随机噪声); 仅在 use_sde=True 时生效
        fps:                保存视频帧率
        latents:            预先生成的噪声 tensor (可选)
        save_latents:       是否额外保存每步 latent
    """
    pipe = load_pipeline(model_path, scheduler)
    final_video = inference_with_sde_pipe(
        pipe=pipe,
        image=image,
        prompt=prompt,
        negative_prompt=negative_prompt,
        num_frames=num_frames,
        height=height,
        width=width,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        seed=seed,
        use_sde=use_sde,
        deterministic=deterministic,
        fps=fps,
        latents=latents,
        save_latents=save_latents,
        output_dir=output_dir,
    )
    return final_video


# ==============================================================================
# CLI 入口
# ==============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="WAN2.2 I2V Inference with intermediate video saving"
    )
    # 模型
    parser.add_argument(
        "--model_path", type=str, default="/gpfs-flash/junlab/yexi24-postdoc/xiaoyang/RL-C/RL-CamControl/models/Wan2.2-TI2V-5B-Diffusers",
        help="HuggingFace model id or local path",
    )

    # 输入
    parser.add_argument("--image_path", type=str, required=True, help="首帧图像路径")
    parser.add_argument("--prompt", type=str, required=True, help="文本描述")
    parser.add_argument(
        "--negative_prompt", type=str,
        default=(
            "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，"
            "整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，"
            "画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，"
            "静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
        ),
        help="负面 prompt",
    )
    parser.add_argument(
        "--noise_path", type=str, default=None,
        help="预生成噪声 .pt 文件路径（不传则随机生成）",
    )

    # 生成参数
    parser.add_argument("--num_frames", type=int, default=49, help="视频帧数")
    parser.add_argument("--height", type=int, default=704, help="输出高度")
    parser.add_argument("--width", type=int, default=1280, help="输出宽度")
    parser.add_argument("--num_inference_steps", type=int, default=40, help="去噪步数")
    parser.add_argument("--guidance_scale", type=float, default=5.0, help="CFG 系数")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")

    # 采样方式
    parser.add_argument("--use_sde", type=bool, default=True,help="使用 SDE 随机采样 (sde_step_with_logprob)，默认使用 scheduler.step",
    )
    parser.add_argument(
        "--deterministic", type=bool, default=False,
        help="SDE 模式下使用确定性 ODE 步（等价于 Euler 步）",
    )
    parser.add_argument("--scheduler", type=str, default="FlowMatchSchedulerWan", help="自定义 scheduler")

    # 输出
    parser.add_argument("--output_dir", type=str, default="./output", help="输出目录")
    parser.add_argument("--save_latents", action="store_true", help="保存每步 latent tensor")
    parser.add_argument("--fps", type=int, default=24, help="保存视频帧率")

    args = parser.parse_args()

    # ---- 关键：建立映射关系 ----
    SCHEDULER_MAPPING = {"FlowMatchSchedulerWan": FlowMatchSchedulerWan} # "DDIM": DDIMScheduler, # 举例：如果有其他选项}
    scheduler_cls = SCHEDULER_MAPPING.get(args.scheduler)
    scheduler = scheduler_cls() if scheduler_cls else None

    # # ---- 加载模型 ----
    # pipe = load_pipeline(args.model_path, scheduler=scheduler)
    # print(f"[INFO] Loaded scheduler: {args.scheduler}")

    # # ---- 加载首帧图像 ----
    # image = Image.open(args.image_path).convert("RGB")
    # print(f"[INFO] First frame: {args.image_path} ({image.size[0]}x{image.size[1]})")

    # # ---- 加载噪声（可选）----
    # latents = None
    # if args.noise_path is not None:
    #     latents = torch.load(args.noise_path, map_location="cpu")
    #     print(f"[INFO] Loaded noise from {args.noise_path}, shape={latents.shape}")

    # # ---- 推理 ----
    # inference_with_sde_pipe(
    #     pipe=pipe,
    #     image=image,
    #     prompt=args.prompt,
    #     negative_prompt=args.negative_prompt,
    #     num_frames=args.num_frames,
    #     height=args.height,
    #     width=args.width,
    #     num_inference_steps=args.num_inference_steps,
    #     guidance_scale=args.guidance_scale,
    #     seed=args.seed,
    #     output_dir=args.output_dir,
    #     use_sde=args.use_sde,
    #     deterministic=args.deterministic,
    #     fps=args.fps,
    #     latents=latents,
    #     save_latents=args.save_latents,
    # )
    inference_with_sde_modelpath(
        model_path=args.model_path,
        image=Image.open(args.image_path).convert("RGB"),
        prompt=args.prompt,
        scheduler=scheduler, # 需要传入 FlowMatchSchedulerWan 实例
        negative_prompt=args.negative_prompt,
        num_frames=args.num_frames,
        height=args.height,
        width=args.width,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        seed=args.seed,
        output_dir=args.output_dir,
        use_sde=args.use_sde,
        deterministic=args.deterministic,
        fps=args.fps,
        latents=None,
        save_latents=args.save_latents,
    )
