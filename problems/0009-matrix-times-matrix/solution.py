import torch

def matrixmul(a, b) -> torch.Tensor:
    """
    Multiply two matrices using PyTorch.
    Inputs can be Python lists, NumPy arrays, or torch Tensors.
    Returns a 2D tensor of shape (m, n) or a scalar tensor -1 if dimensions mismatch.
    """
    a_t = torch.as_tensor(a)
    b_t = torch.as_tensor(b)

    if a_t.ndim != 2 or b_t.ndim != 2 or a_t.shape[1] != b_t.shape[0]:
        return torch.tensor(-1)

    common_dtype = torch.promote_types(a_t.dtype, b_t.dtype)
    return torch.matmul(a_t.to(common_dtype), b_t.to(common_dtype))