from typing import Callable

import torch
import numpy as np

from BIBgen.training.dataloaders import BaseDataLoader

def log_per_layer_grads(model):
    for name, p in model.named_parameters():
        if p.grad is not None:
            print(f"  {name:45s} grad={p.grad.norm().item():.3e}  param={p.norm().item():.3e}")

def train(
    dataloader : BaseDataLoader,
    model : torch.nn.Module,
    loss_fn : Callable,
    optimizer : torch.optim.Optimizer,
    device : torch.device,
    amp_dtype : torch.dtype | None = None,
    max_steps_diagnostics : int = 0
):
    """
    Trains the model for one epoch.

    Parameters
    ----------
    dataloader : DataLoader
        dataloader for training data
    model : torch.nn.Module
        Denoising model
    loss_fn : Callable
        loss function to be called directly on model output, i.e. loss_fn(pred, X, y, tau, x_0) instead of loss_fn(mu, std, y)
    optimizer : torch.optim.Optimizer
        Optimizer for gradient descent
    device : torch.device
        device on which to perform, usually torch.device("cuda") or torch.device("cpu")
    amp_dtype : torch.dtype, optional
        If given (torch.bfloat16 or torch.float16), run the forward pass under autocast with this dtype.
        float16 also uses a GradScaler; bfloat16 has float32's range and needs none
    max_steps_diagnostics : int
        Maximum number of steps to print diagnostics

    Returns
    -------
    loss : float
        Training loss on the final iteration
    """
    scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype == torch.float16)
    model.train()
    for istep in range(dataloader.nsteps):
        X, y, tau, x_0 = next(dataloader)
        X, y, tau, x_0 = X.to(device), y.to(device), tau.to(device), x_0.to(device)
        optimizer.zero_grad(set_to_none=True)

        # Compute prediction error; the loss itself stays in float32
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            pred = model(X, tau)
        loss = loss_fn(pred, X, y, tau, x_0)

        # Backpropagation
        try:
            scaler.scale(loss).backward()
            if istep < max_steps_diagnostics:
                scaler.unscale_(optimizer)
                log_per_layer_grads(model)
            scaler.step(optimizer)
            scaler.update()
        except torch.cuda.OutOfMemoryError:
            print("Failed step {}, cuda out of memory".format(istep))
            print("X.size() : {}, y.size() : {}".format(X.size(), y.size()))
            if isinstance(pred, tuple):
                print("pred[0].size() (mu) : {}, pred[1].size() (var) : {}".format(pred[0].size(), pred[1].size()))
            else:
                print("pred.size() : {}".format(pred.size()))
            raise RuntimeError("Intentional exit")

    return loss.item()

def evaluate(dataloader : BaseDataLoader, model : torch.nn.Module, loss_fn : Callable, device : torch.device, amp_dtype : torch.dtype | None = None):
    """
    Parameters
    ----------
    dataloader : DataLoader
        dataloader for training data
    model : torch.nn.Module
        Denoising model
    loss_fn : Callable
        loss function to be called directly on model output, i.e. loss_fn(pred, X, y, tau, x_0) instead of loss_fn(mu, std, y)
    device : torch.device
        device on which to perform, usually torch.device("cuda") or torch.device("cpu")
    amp_dtype : torch.dtype, optional
        If given, run the forward pass under autocast with this dtype

    Returns
    -------
    test_loss : float
        Average loss over all validation events
    """

    model.eval()
    test_loss = 0
    with torch.no_grad():
        for istep in range(dataloader.nsteps):
            X, y, tau, x_0 = next(dataloader)
            X, y, tau, x_0 = X.to(device), y.to(device), tau.to(device), x_0.to(device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                pred = model(X, tau)
            test_loss += loss_fn(pred, X, y, tau, x_0).item()

            if not np.isfinite(test_loss):
                print("test_loss:", test_loss)
                print("X:", X)
                print("y:", y)
                print("pred:", pred)
                raise RuntimeError("Nonfinite test loss")

    return test_loss / dataloader.nsteps
