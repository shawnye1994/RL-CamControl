CUDA_VISIBLE_DEVICES=9 python src/inference.py \
    --model_path "/gpfs-flash/junlab/yexi24-postdoc/xiaoyang/RL-C/RL-CamControl/models/Wan2.2-TI2V-5B-Diffusers" \
    --image_path "/gpfs-flash/junlab/yexi24-postdoc/xiaoyang/Track4GenData/correct/result/t4g/epoch_000_step_148/standard_test_generated_videos/init_frames/a bald eagle flying over a tree filled forest.png" \
    --prompt "a bald eagle flying over a tree filled forest" \
    --output_dir ./output \
    --num_inference_steps 5 \
    --use_sde True