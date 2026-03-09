dataset=afhq_cat ## or celebahq or afhq_cat
model=ot  ## rectified for celebahq, gradient_step for method=pnp_gs (Hurault) or diffusion for method=pnp_diff (Zhu), ot otherwise.
eval_split=test
max_batch=1 # 25
batch_size_ip=4

method=pnp_flow
problem=denoising
CUDA_VISIBLE_DEVICES=0 python main_salt.py --opts dataset ${dataset} eval_split ${eval_split} model ${model} problem ${problem} method ${method} lr_pnp 9000.0 alpha 0.8 num_samples 5 max_batch ${max_batch} batch_size_ip ${batch_size_ip} steps_pnp 100 sp_rate 0.5 p_value 0.5
problem=gaussian_deblurring_FFT
CUDA_VISIBLE_DEVICES=0 python main_salt.py --opts dataset ${dataset} eval_split ${eval_split} model ${model} problem ${problem} method ${method} lr_pnp 9000.0 alpha 2.0 num_samples 5 max_batch ${max_batch} batch_size_ip ${batch_size_ip} steps_pnp 200 sp_rate 0.5 p_value 0.5
problem=superresolution
CUDA_VISIBLE_DEVICES=0 python main_salt.py --opts dataset ${dataset} eval_split ${eval_split} model ${model} problem ${problem} method ${method} lr_pnp 60000.0 alpha 2.5 num_samples 5 max_batch ${max_batch} batch_size_ip ${batch_size_ip} steps_pnp 100 sp_rate 0.5 p_value 0.5
problem=random_inpainting
CUDA_VISIBLE_DEVICES=0 python main_salt.py --opts dataset ${dataset} eval_split ${eval_split} model ${model} problem ${problem} method ${method} lr_pnp 6000.0 alpha 0.8 num_samples 5 max_batch ${max_batch} batch_size_ip ${batch_size_ip} steps_pnp 100 sp_rate 0.5 p_value 0.5
