dataset=ffhq 
model=diffusion
eval_split=test  
max_batch=1
batch_size_ip=4

### PNP DIFFUSION
method=pnp_diff
problem=denoising
CUDA_VISIBLE_DEVICES=0 python main_salt_diff.py --opts dataset ${dataset} eval_split ${eval_split} model ${model} problem ${problem} method ${method} lmbda 1.0 zeta 1.0 max_batch ${max_batch} batch_size_ip ${batch_size_ip} sp_rate 0.5 p_value 0.5 lr 400.0 save_title result_salt_diff_sp_0.5
problem=gaussian_deblurring_FFT
CUDA_VISIBLE_DEVICES=0 python main_salt_diff.py --opts dataset ${dataset} eval_split ${eval_split} model ${model} problem ${problem} method ${method} lmbda 1.0 zeta 1.0 max_batch ${max_batch} batch_size_ip ${batch_size_ip} sp_rate 0.5 p_value 0.5 lr 120.0 save_title result_salt_diff_sp_0.5
problem=superresolution
CUDA_VISIBLE_DEVICES=0 python main_salt_diff.py --opts dataset ${dataset} eval_split ${eval_split} model ${model} problem ${problem} method ${method} lmbda 1.0 zeta 1.0 max_batch ${max_batch} batch_size_ip ${batch_size_ip} sp_rate 0.5 p_value 0.5 lr 220.0 save_title result_salt_diff_sp_0.5
problem=random_inpainting
CUDA_VISIBLE_DEVICES=0 python main_salt_diff.py --opts dataset ${dataset} eval_split ${eval_split} model ${model} problem ${problem} method ${method} lmbda 0.01 zeta 1.0 max_batch ${max_batch} batch_size_ip ${batch_size_ip} sp_rate 0.5 p_value 0.5 lr 200.0 save_title result_salt_diff_sp_0.5

dataset=imagenet 
model=diffusion
eval_split=test
max_batch=1
batch_size_ip=2

### PNP DIFFUSION
method=pnp_diff
problem=denoising
CUDA_VISIBLE_DEVICES=0 python main_salt_diff.py --opts dataset ${dataset} eval_split ${eval_split} model ${model} problem ${problem} method ${method} lmbda 1.0 zeta 1.0 max_batch ${max_batch} batch_size_ip ${batch_size_ip} sp_rate 0.5 p_value 0.5 lr 300.0 save_title result_salt_diff_sp_0.5
problem=gaussian_deblurring_FFT
CUDA_VISIBLE_DEVICES=0 python main_salt_diff.py --opts dataset ${dataset} eval_split ${eval_split} model ${model} problem ${problem} method ${method} lmbda 1.0 zeta 1.0 max_batch ${max_batch} batch_size_ip ${batch_size_ip} sp_rate 0.5 p_value 0.5 lr 50.0 save_title result_salt_diff_sp_0.5
problem=superresolution
CUDA_VISIBLE_DEVICES=0 python main_salt_diff.py --opts dataset ${dataset} eval_split ${eval_split} model ${model} problem ${problem} method ${method} lmbda 1.0 zeta 1.0 max_batch ${max_batch} batch_size_ip ${batch_size_ip} sp_rate 0.5 p_value 0.5 lr 100.0 save_title result_salt_diff_sp_0.5
problem=random_inpainting
CUDA_VISIBLE_DEVICES=0 python main_salt_diff.py --opts dataset ${dataset} eval_split ${eval_split} model ${model} problem ${problem} method ${method} lmbda 0.01 zeta 1.0 max_batch ${max_batch} batch_size_ip ${batch_size_ip} sp_rate 0.5 p_value 0.5 lr 180.0 save_title result_salt_diff_sp_0.5