import torch
import torch
import utils as utils
import os
import torch.nn.functional as F
import torch.nn as nn
import numpy as np
import deepinv as dinv
from deepinv.physics import GaussianNoise
from deepinv.optim.data_fidelity import DataFidelity
from deepinv.physics.forward import DecomposablePhysics

class DiffPIR(nn.Module):
    r"""
    Diffusion PnP Image Restoration (DiffPIR).

    This class implements the Diffusion PnP image restoration algorithm (DiffPIR) described
    in https://arxiv.org/abs/2305.08995.

    The DiffPIR algorithm is inspired on a half-quadratic splitting (HQS) plug-and-play algorithm, where the denoiser
    is a conditional diffusion denoiser, combined with a diffusion process. The algorithm writes as follows,
    for :math:`t` decreasing from :math:`T` to :math:`1`:

     .. math::
             \begin{equation*}
             \begin{aligned}
             x_{0}^{t} &= D_{\theta}(x_t, \frac{\sqrt{1-\overline{\alpha}_t}}{\sqrt{\overline{\alpha}_t}}) \\
             \widehat{x}_{0}^{t} &= \operatorname{prox}_{2 f(y, \cdot) /{\rho_t}}(x_{0}^{t}) \\
             \widehat{\varepsilon} &= \left(x_t - \sqrt{\overline{\alpha}_t} \,\,
             \widehat{x}_{0}^t\right)/\sqrt{1-\overline{\alpha}_t} \\
             \varepsilon_t &= \mathcal{N}(0, \mathbf{I}) \\
             x_{t-1} &= \sqrt{\overline{\alpha}_t} \,\, \widehat{x}_{0}^t + \sqrt{1-\overline{\alpha}_t}
             \left(\sqrt{1-\zeta} \,\, \widehat{\varepsilon} + \sqrt{\zeta} \,\, \varepsilon_t\right),
             \end{aligned}
             \end{equation*}

    where :math:`D_\theta(\cdot,\sigma)` is a Gaussian denoiser network with noise level :math:`\sigma`
    and :math:`f(y, \cdot)` is the data fidelity
    term.

    .. note::

            The algorithm might require careful tunning of the hyperparameters :math:`\lambda` and :math:`\zeta` to
            obtain optimal results.

    :param torch.nn.Module model: a conditional noise estimation model
    :param float sigma: the noise level of the data
    :param deepinv.optim.DataFidelity data_fidelity: the data fidelity operator
    :param int max_iter: the number of iterations to run the algorithm (default: 100)
    :param float zeta: hyperparameter :math:`\zeta` for the sampling step (must be between 0 and 1). Default: 1.0.
    :param float lambda_: hyperparameter :math:`\lambda` for the data fidelity step
        (:math:`\rho_t = \lambda \frac{\sigma_n^2}{\bar{\sigma}_t^2}` in the paper where the optimal value range
        between 3.0 and 25.0 depending on the problem). Default: ``7.0``.
    :param bool verbose: if ``True``, print progress
    :param str device: the device to use for the computations
    
    |sep|

    :Examples:

        Denoising diffusion restoration model using a pretrained DRUNet denoiser:

        >>> import deepinv as dinv
        >>> device = dinv.utils.get_freer_gpu(verbose=False) if torch.cuda.is_available() else 'cpu' 
        >>> x = 0.5 * torch.ones(1, 3, 32, 32, device=device) # Define a plain gray 32x32 image
        >>> physics = dinv.physics.Inpainting(
        ...   mask=0.5, tensor_size=(3, 32, 32),
        ...   noise_model=dinv.physics.GaussianNoise(0.1),
        ...   device=device
        ... )
        >>> y = physics(x) # Measurements
        >>> denoiser = dinv.models.DRUNet(pretrained="download").to(device)
        >>> model = DiffPIR(
        ...   model=denoiser,
        ...   data_fidelity=dinv.optim.L2()
        ... ) # Define the DiffPIR model
        >>> xhat = model(y, physics) # Run the DiffPIR algorithm
        >>> dinv.utils.cal_psnr(xhat, x) > dinv.utils.cal_psnr(y, x) # Should be closer to the original
        True
        
    """

    def __init__(
        self,
        model,
        data_fidelity,
        sigma=0.05,
        max_iter=100,
        zeta=1.0,
        lambda_=7.0,
        verbose=False,
        device="cpu",
        noise_type ='none',
        args = 'none',
    ):
        super(DiffPIR, self).__init__()
        self.model = model
        self.lambda_ = lambda_
        self.data_fidelity = data_fidelity
        self.max_iter = max_iter
        self.zeta = zeta
        self.verbose = verbose
        self.device = device
        self.beta_start, self.beta_end = 0.1 / 1000, 20 / 1000
        self.num_train_timesteps = 1000
        self.noise_type =noise_type
        self.args = args

        (
            self.sqrt_1m_alphas_cumprod,
            self.reduced_alpha_cumprod,
            self.sqrt_alphas_cumprod,
            self.sqrt_recip_alphas_cumprod,
            self.sqrt_recipm1_alphas_cumprod,
            self.betas,
        ) = self.get_alpha_beta()

        self.rhos, self.sigmas, self.seq = self.get_noise_schedule(sigma=sigma)

    def get_alpha_beta(self):
        """
        Get the alpha and beta sequences for the algorithm. This is necessary for mapping noise levels to timesteps.
        """
        betas = np.linspace(
            self.beta_start, self.beta_end, self.num_train_timesteps, dtype=np.float32
        )
        betas = torch.from_numpy(betas).to(self.device)
        alphas = 1.0 - betas
        alphas_cumprod = np.cumprod(alphas.cpu(), axis=0)  # This is \overline{\alpha}_t

        # Useful sequences deriving from alphas_cumprod
        sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        sqrt_1m_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)
        reduced_alpha_cumprod = torch.div(
            sqrt_1m_alphas_cumprod, sqrt_alphas_cumprod
        )  # equivalent noise sigma on image
        sqrt_recip_alphas_cumprod = torch.sqrt(1.0 / alphas_cumprod)
        sqrt_recipm1_alphas_cumprod = torch.sqrt(1.0 / alphas_cumprod - 1)

        return (
            sqrt_1m_alphas_cumprod,
            reduced_alpha_cumprod,
            sqrt_alphas_cumprod,
            sqrt_recip_alphas_cumprod,
            sqrt_recipm1_alphas_cumprod,
            betas,
        )

    def get_noise_schedule(self, sigma):
        """
        Get the noise schedule for the algorithm.
        """
        lambda_ = self.lambda_
        sigmas = []
        sigma_ks = []
        rhos = []
        for i in range(self.num_train_timesteps):
            sigmas.append(self.reduced_alpha_cumprod[self.num_train_timesteps - 1 - i])
            sigma_ks.append(
                (self.sqrt_1m_alphas_cumprod[i] / self.sqrt_alphas_cumprod[i])
            )
            rhos.append(lambda_ * (sigma**2) / (sigma_ks[i] ** 2))
        rhos, sigmas = torch.tensor(rhos).to(self.device), torch.tensor(sigmas).to(
            self.device
        )

        seq = np.sqrt(np.linspace(0, self.num_train_timesteps**2, self.max_iter))
        seq = [int(s) for s in list(seq)]
        seq[-1] = seq[-1] - 1

        return rhos, sigmas, seq

    def find_nearest(self, array, value):
        """
        Find the argmin of the nearest value in an array.
        """
        array = np.asarray(array)
        idx = (np.abs(array - value)).argmin()
        return idx

    def get_alpha_prod(
        self, beta_start=0.1 / 1000, beta_end=20 / 1000, num_train_timesteps=1000
    ):
        """
        Get the alpha sequences; this is necessary for mapping noise levels to timesteps when performing pure denoising.
        """
        betas = np.linspace(beta_start, beta_end, num_train_timesteps, dtype=np.float32)
        betas = torch.from_numpy(
            betas
        )  # .to(self.device) Removing this for now, can be done outside
        alphas = 1.0 - betas
        alphas_cumprod = np.cumprod(alphas.cpu(), axis=0)  # This is \overline{\alpha}_t

        # Useful sequences deriving from alphas_cumprod
        sqrt_recip_alphas_cumprod = torch.sqrt(1.0 / alphas_cumprod)
        sqrt_recipm1_alphas_cumprod = torch.sqrt(1.0 / alphas_cumprod - 1)
        return (
            sqrt_recip_alphas_cumprod,
            sqrt_recipm1_alphas_cumprod,
        )

    def forward(
        self,
        y,
        physics: dinv.physics.LinearPhysics,
        seed=None,
        x_init=None,
    ):
        r"""
        Runs the diffusion to obtain a random sample of the posterior distribution.

        :param torch.Tensor y: the measurements.
        :param deepinv.physics.LinearPhysics physics: the physics operator.
        :param float sigma: the noise level of the data.
        :param int seed: the seed for the random number generator.
        :param torch.Tensor x_init: the initial guess for the reconstruction.
        """

        if seed:
            torch.manual_seed(seed)

        if hasattr(physics.noise_model, "sigma"):
            sigma = physics.noise_model.sigma  # Then we overwrite the default values
            self.rhos, self.sigmas, self.seq = self.get_noise_schedule(sigma=sigma)

        # Initialization
        x_init = torch.randn_like(physics.A_adjoint(y))
        if x_init is None:  # Necessary when x and y don't live in the same space
            x = 2 * physics.A_adjoint(y) - 1
        else:
            x = 2 * x_init - 1

        sqrt_recip_alphas_cumprod, sqrt_recipm1_alphas_cumprod = self.get_alpha_prod()

        i=0
        # Current noise level
        curr_sigma = self.sigmas[self.seq[i]].cpu().numpy()

        # time step associated with the noise level sigmas[i]
        t_i = self.find_nearest(self.reduced_alpha_cumprod, curr_sigma)

        # Denoising step
        x_aux = x / 2 + 0.5
        denoised = 2 * self.model(x_aux, curr_sigma / 2) - 1
        noise_est = (
            sqrt_recip_alphas_cumprod[t_i] * x - denoised
        ) / sqrt_recipm1_alphas_cumprod[t_i]

        x0 = (
            self.sqrt_recip_alphas_cumprod[t_i] * x
            - self.sqrt_recipm1_alphas_cumprod[t_i] * noise_est
        )
        x0 = x0.clamp(-1, 1)

        # suppose this is the initialization
        z0 = torch.zeros_like(y)
        with torch.no_grad():
            for i in range(len(self.seq)):
                


                if not self.seq[i] == self.seq[-1]:
                    
                    # set the learning rate # 120
                    lr_t = self.args.lr*(self.sqrt_1m_alphas_cumprod[t_i])**2/self.sqrt_alphas_cumprod[t_i]**2
                    grad_t = self.data_fidelity.H_adj((self.data_fidelity.H(x0) - y)/torch.sqrt(((self.data_fidelity.H(x0) - y)**2 + (1-(1.0/len(self.seq))*i)*1)**(2.0-self.args.p_value)))
                    x0_p_t = x0 - lr_t*grad_t/torch.norm(grad_t)

                    # Sampling step
                    t_im1 = self.find_nearest(
                        self.reduced_alpha_cumprod,
                        self.sigmas[self.seq[i + 1]].cpu().numpy(),
                    )  # time step associated with the next noise level
                    x = (
                        self.sqrt_alphas_cumprod[t_im1] * x0_p_t
                        + self.sqrt_1m_alphas_cumprod[t_im1]
                        * torch.randn_like(x0_p_t)
                    )  # sampling

                        # Current noise level
                    curr_sigma = self.sigmas[self.seq[i]].cpu().numpy()

                    # time step associated with the noise level sigmas[i]
                    t_i = self.find_nearest(self.reduced_alpha_cumprod, curr_sigma)

                    # Denoising step
                    x_aux = x / 2 + 0.5
                    denoised = 2 * self.model(x_aux, curr_sigma / 2) - 1
                    noise_est = (
                        sqrt_recip_alphas_cumprod[t_i] * x - denoised
                    ) / sqrt_recipm1_alphas_cumprod[t_i]

                    x1 = (
                        self.sqrt_recip_alphas_cumprod[t_i] * x
                        - self.sqrt_recipm1_alphas_cumprod[t_i] * noise_est
                    )
                    x1 = x1.clamp(-1, 1)
                    x0 = x1


                    

        out = x0 / 2 + 0.5  # back to [0, 1] range

        return out
    
class PNP_DIFF(object):

    def __init__(self, model, device, args):
        self.device = device
        self.args = args
        self.method = args.method
        self.lmbda = self.args.lmbda
        self.zeta = self.args.zeta
        self.max_iter = self.args.max_iter
        self.model = model.to(device)

    def solve_ip(self, test_loader, degradation, sigma_noise, H_funcs=None):
        H = degradation.H
        H_adj = degradation.H_adj

        loader = iter(test_loader)
        for batch in range(self.args.max_batch):

            (clean_img, labels) = next(loader)
            self.args.batch = batch
            sp_rate = self.args.sp_rate
            p_v = self.args.p_value

            physics = ForwardOperator(GaussianNoise(
                sigma=sigma_noise), H, H_adj)
            
            # physics = ForwardOperator(GaussianNoise(
            #     sigma=0.0), H, H_adj)
            

            if self.args.noise_type == 'gaussian':
                noisy_img = H(clean_img.clone().to(self.device))
                # noisy_img = ((physics(clean_img) + 1) / 2)
                torch.manual_seed(batch)
                noisy_img += torch.randn_like(noisy_img) * sigma_noise
                noisy_img = ((noisy_img + 1) / 2).to(self.device)
            elif self.args.noise_type == 'poisson':
                import numpy as np
                rate = sigma_noise
                noisy_img = H(clean_img.clone().to(self.device))
                torch.manual_seed(batch)
                noisy_img = (noisy_img + 1.0) / 2.0
                noisy_img = noisy_img.clamp(0, 1)
                device = noisy_img.device
                noisy_img = noisy_img.detach().cpu()
                noisy_img = torch.from_numpy(np.random.poisson(noisy_img * 255.0 * rate) / 255.0 / rate).type(torch.cuda.FloatTensor)
                noisy_img = noisy_img * 2.0 - 1.0
                noisy_img = noisy_img.clamp(-1, 1)
                noisy_img = ((noisy_img + 1) / 2).to(self.device)
                # return data.to(device)
            elif self.args.noise_type == 'salt':
                rate = sp_rate #0.9 #1
                import numpy as np
                import skimage
                noisy_img = H(clean_img.clone().to(self.device))
                torch.manual_seed(batch)
                noisy_img = (noisy_img + 1.0) / 2.0
                noisy_img = noisy_img.clamp(0, 1)
                device = noisy_img.device
                noisy_img = noisy_img.detach().cpu().numpy()
                noisy_img = skimage.util.random_noise(noisy_img, mode='s&p',seed=batch, amount=rate)
                noisy_img = torch.from_numpy(noisy_img).type(torch.cuda.FloatTensor)
                noisy_img = noisy_img * 2.0 - 1.0
                noisy_img = noisy_img.clamp(-1, 1)
            else:
                raise ValueError('Noise type not supported')
            
            
            # noisy_img = ((physics(clean_img) + 1) / 2).to(self.device)


            if self.args.problem == 'denoising':
                data_fidelity = DataFidelity_Denoising(
                    sigma_noise, H, H_adj, degradation)
            elif self.args.problem == 'inpainting' or self.args.problem == 'random_inpainting' or self.args.problem == 'paintbrush_inpainting':
                data_fidelity = DataFidelity_Inpainting(
                    sigma_noise, H, H_adj, degradation)
            elif self.args.problem == 'gaussian_deblurring_FFT':
                data_fidelity = DataFidelity_GaussianDeblurring(
                    sigma_noise, H, H_adj, degradation)
            elif self.args.problem == 'superresolution':
                data_fidelity = DataFidelity_SuperResolution(
                    sigma_noise, H, H_adj, degradation)

            # model = dinv.sampling.DiffPIR(
            #     self.model, data_fidelity=data_fidelity, sigma=sigma_noise, zeta=self.zeta, lambda_=self.lmbda, device=self.device)
            model = DiffPIR(
                self.model, data_fidelity=data_fidelity, sigma=sigma_noise, zeta=self.zeta, lambda_=self.lmbda, device=self.device,noise_type = self.args.noise_type,args=self.args)
            x = 2 * model(noisy_img, physics) - 1

            restored_img = x.detach()
            # noisy_img = 2 * noisy_img - 1
            utils.save_images_my(clean_img, noisy_img, restored_img,
                              self.args, H_adj, iter='final',labels=labels)
            utils.compute_psnr(clean_img, noisy_img,
                               restored_img, self.args, H_adj, iter=100)
            utils.compute_ssim(clean_img, noisy_img,
                               restored_img, self.args, H_adj, iter=100)

        utils.compute_average_psnr(self.args)
        utils.compute_average_ssim(self.args)

    def run_method(self, data_loaders, degradation, sigma_noise, H_funcs=None):

        # Construct the save path for results
        folder = utils.get_save_path_ip(self.args.dict_cfg_method)
        self.args.save_path_ip = os.path.join(self.args.save_path, folder)

        # Create the directory if it doesn't exist
        os.makedirs(self.args.save_path_ip, exist_ok=True)

        # Solve the inverse problem
        self.solve_ip(
            data_loaders[self.args.eval_split], degradation, sigma_noise, H_funcs)

class DataFidelity_Denoising(DataFidelity):

    def __init__(self, sigma, H, H_adj, degradation):
        super().__init__()
        self.norm = 1 / sigma**2
        self.sigma = sigma
        self.H = H
        self.H_adj = H_adj
        self.degradation = degradation

    
class DataFidelity_SuperResolution(DataFidelity):

    def __init__(self, sigma, H, H_adj, degradation):
        super().__init__()
        self.norm = 1 / sigma**2
        self.sigma = sigma
        self.H = H
        self.H_adj = H_adj
        self.degradation = degradation



class DataFidelity_GaussianDeblurring(DataFidelity):

    def __init__(self, sigma, H, H_adj, degradation):
        super().__init__()
        self.norm = 1 / sigma**2
        self.sigma = sigma
        self.degradation = degradation
        self.H = H
        self.H_adj = H_adj
        self.device = 'cuda'
        


class DataFidelity_Inpainting(DataFidelity):

    def __init__(self, sigma, H, H_adj, degradation):
        super().__init__()
        self.norm = 1 / sigma**2
        self.sigma = sigma
        self.H = H
        self.H_adj = H_adj


class ForwardOperator(DecomposablePhysics):

    def __init__(self, noise_model, H, H_adj):
        super().__init__(noise_model=noise_model)
        self.H = H
        self.H_adj = H_adj

    def A(self, x, filter=None, **kwargs):
        return self.H(x)

    def A_adjoint(self, y, filter=None, **kwargs):
        return self.H_adj(y)
