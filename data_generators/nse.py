import os
import time

import numpy as np
from numpy.fft import fftn, ifftn, ifftshift
from tqdm import tqdm


# Simulation parameters. Keep N modest on Mac; 512 is possible but slow on CPU.
N = 128
L = 1.0
dt = 0.001
tEnd = 0.2
nu_min, nu_max = 0.01, 0.05

# Dataset split
num_datasets = 100
train_ratio = 0.7
valid_ratio = 0.2
seed = 1234
GENERATOR_VERSION = "nse_divfree_v2"

train_folder = "nse_train_data"
valid_folder = "nse_valid_data"
test_folder = "nse_test_data"


def poisson_solve(rho, k_sq_inv):
    pressure_hat = -fftn(rho) * k_sq_inv
    return np.real(ifftn(pressure_hat))


def diffusion_solve(field, dt_value, nu_value, k_sq):
    field_hat = fftn(field)
    field_hat = field_hat / (1.0 + dt_value * nu_value * k_sq)
    return np.real(ifftn(field_hat))


def grad(field, kx, ky):
    field_hat = fftn(field)
    dfdx = np.real(ifftn(1j * kx * field_hat))
    dfdy = np.real(ifftn(1j * ky * field_hat))
    return dfdx, dfdy


def div(vx, vy, kx, ky):
    return np.real(ifftn(1j * kx * fftn(vx))) + np.real(ifftn(1j * ky * fftn(vy)))


def curl(vx, vy, kx, ky):
    return np.real(ifftn(1j * kx * fftn(vy))) - np.real(ifftn(1j * ky * fftn(vx)))


def apply_dealias(field, dealias):
    field_hat = fftn(field)
    field_hat = dealias * field_hat
    return np.real(ifftn(field_hat))


def save_simulation_npz(path, init_u, init_v, last_u, last_v, pressure_field, nx, ny, nu_value):
    np.savez(
        path,
        init_value_u=init_u.reshape(-1).astype(np.float32),
        init_value_v=init_v.reshape(-1).astype(np.float32),
        last_value_u=last_u.reshape(-1).astype(np.float32),
        last_value_v=last_v.reshape(-1).astype(np.float32),
        pressure_field=pressure_field.reshape(-1).astype(np.float32),
        nx=np.int64(nx),
        ny=np.int64(ny),
        L=float(L),
        dt=float(dt),
        tEnd=float(tEnd),
        diffusivity=float(nu_value),
        label=np.int64(2),
        pde_name="navier_stokes_incompressible_2d",
        generator_version=GENERATOR_VERSION,
        saved_at=time.strftime("%Y-%m-%d %H:%M:%S"),
    )


def make_initial_condition(xx, yy, sample_rng):
    phase_x = sample_rng.uniform(0.0, 2.0 * np.pi)
    phase_y = sample_rng.uniform(0.0, 2.0 * np.pi)
    amp1 = sample_rng.uniform(0.8, 1.2)
    amp2 = sample_rng.uniform(0.8, 1.2)
    amp3 = sample_rng.uniform(-0.25, 0.25)

    vx = -amp1 * np.sin(2.0 * np.pi * yy + phase_y)
    vy = amp2 * np.sin(4.0 * np.pi * xx + phase_x)

    # Small coherent perturbation creates sample diversity beyond viscosity.
    vx = vx + amp3 * np.sin(2.0 * np.pi * xx) * np.sin(2.0 * np.pi * yy)
    # The plus sign makes the perturbation solenoidal:
    # d_x[sin(2 pi x) sin(2 pi y)]
    # + d_y[cos(2 pi x) cos(2 pi y)] = 0.
    vy = vy + amp3 * np.cos(2.0 * np.pi * xx) * np.cos(2.0 * np.pi * yy)
    return vx.astype(np.float64), vy.astype(np.float64)


def project_velocity(vx, vy, kx, ky, k_sq_inv):
    """Return the periodic Helmholtz projection of a velocity field."""
    divergence = div(vx, vy, kx, ky)
    potential = poisson_solve(divergence, k_sq_inv)
    dphi_x, dphi_y = grad(potential, kx, ky)
    return vx - dphi_x, vy - dphi_y


def run_simulation_case(nu_value, sample_rng, xx, yy, kx, ky, k_sq, k_sq_inv, dealias):
    vx, vy = make_initial_condition(xx, yy, sample_rng)
    # Project explicitly so incompressibility does not depend on cancellation
    # in the analytic initial-condition formula.
    vx, vy = project_velocity(vx, vy, kx, ky, k_sq_inv)
    init_u = vx.copy()
    init_v = vy.copy()
    pressure = np.zeros_like(vx)
    nt = int(np.ceil(tEnd / dt))

    for _ in range(nt):
        dvx_x, dvx_y = grad(vx, kx, ky)
        dvy_x, dvy_y = grad(vy, kx, ky)
        rhs_x = apply_dealias(-vx * dvx_x - vy * dvx_y, dealias)
        rhs_y = apply_dealias(-vx * dvy_x - vy * dvy_y, dealias)

        vx_star = vx + dt * rhs_x
        vy_star = vy + dt * rhs_y

        # Standard pressure projection of the tentative velocity.  Projecting
        # the full tentative field also removes accumulated roundoff-level
        # divergence rather than assuming the previous field is exact.
        div_star = div(vx_star, vy_star, kx, ky)
        pressure = poisson_solve(div_star / dt, k_sq_inv)
        dpx, dpy = grad(pressure, kx, ky)
        vx = vx_star - dt * dpx
        vy = vy_star - dt * dpy

        vx = diffusion_solve(vx, dt, nu_value, k_sq)
        vy = diffusion_solve(vy, dt, nu_value, k_sq)

    return init_u, init_v, vx, vy, pressure


xlin = np.linspace(0.0, L, num=N + 1, dtype=np.float64)[:N]
xx, yy = np.meshgrid(xlin, xlin, indexing="xy")
klin = (2.0 * np.pi / L) * np.arange(-N / 2, N / 2)
kmax = np.max(klin)
kx, ky = np.meshgrid(klin, klin, indexing="xy")
kx = ifftshift(kx)
ky = ifftshift(ky)
k_sq = kx ** 2 + ky ** 2
k_sq_inv = np.zeros_like(k_sq)
np.divide(1.0, k_sq, out=k_sq_inv, where=k_sq != 0)
dealias = (np.abs(kx) < (2.0 / 3.0) * kmax) & (np.abs(ky) < (2.0 / 3.0) * kmax)

def generate_default_dataset():
    """Generate the original 70/20/10 layout when run as a script."""
    for folder in (train_folder, valid_folder, test_folder):
        os.makedirs(folder, exist_ok=True)
        for filename in os.listdir(folder):
            if filename.endswith(".npz"):
                os.remove(os.path.join(folder, filename))

    rng = np.random.default_rng(seed)
    n_train = int(round(train_ratio * num_datasets))
    n_valid = int(round(valid_ratio * num_datasets))
    train_cutoff = n_train
    valid_cutoff = n_train + n_valid

    for idx in tqdm(range(num_datasets), desc="generating NSE datasets"):
        nu = float(rng.uniform(nu_min, nu_max))
        sample_rng = np.random.default_rng(seed + idx)
        init_u, init_v, last_u, last_v, pressure = run_simulation_case(
            nu,
            sample_rng,
            xx,
            yy,
            kx,
            ky,
            k_sq,
            k_sq_inv,
            dealias,
        )

        if idx < train_cutoff:
            folder = train_folder
        elif idx < valid_cutoff:
            folder = valid_folder
        else:
            folder = test_folder

        path = os.path.join(
            folder,
            f"nse2d_N{N}_dt{dt}_t{tEnd}_nu{nu:.5f}_{idx:05d}.npz",
        )
        save_simulation_npz(
            path, init_u, init_v, last_u, last_v, pressure, N, N, nu)


if __name__ == "__main__":
    generate_default_dataset()
