import torch
import torch.nn.functional as F

from ..net import MEAN, STD

GRAY = (0.299, 0.587, 0.114)


def normalise(image):
    """uint8 or [0, 255] float (B, 3, H, W) to the network's input."""
    mean, std = (255 * torch.tensor(v, device=image.device).view(3, 1, 1) for v in (MEAN, STD))
    return (image.float() - mean) / std


def _draw(gen, shape, low, high):
    return low + (high - low) * torch.rand(shape, generator=gen, device=gen.device)


def _some(gen, b, p):
    return (torch.rand((b, 1, 1, 1), generator=gen, device=gen.device) < p).float()


def colour(x, gen):
    """Hue, saturation, contrast and brightness, each with its own strength per image; x in [0, 1]."""
    b = len(x)
    gray = torch.tensor(GRAY, device=x.device)
    angle = _draw(gen, (b, 1, 1), -0.35, 0.35)
    grey_axis = torch.full((3, 3), 1 / 3, device=x.device)
    skew = torch.tensor([[0.0, -1, 1], [1, 0, -1], [-1, 1, 0]], device=x.device) / 3 ** 0.5
    eye = torch.eye(3, device=x.device)
    hue = angle.cos() * eye + (1 - angle.cos()) * grey_axis + angle.sin() * skew
    s = _draw(gen, (b, 1, 1), 0.4, 1.6)
    saturation = s * eye + (1 - s) * gray.expand(3, 3)
    x = torch.einsum("bij,bjhw->bihw", saturation @ hue, x)
    mean = x.mean((2, 3), keepdim=True)
    x = mean + (x - mean) * _draw(gen, (b, 1, 1, 1), 0.5, 1.6)
    gain = _draw(gen, (b, 1, 1, 1), 0.6, 1.4) * _draw(gen, (b, 3, 1, 1), 0.85, 1.15)
    return x * gain + _draw(gen, (b, 1, 1, 1), -0.1, 0.1)


def blur(x, gen, p=0.4, top=2.0, radius=4):
    b, c, h, w = x.shape
    sigma = _draw(gen, (b, 1), 0.3, top)
    t = torch.arange(-radius, radius + 1, device=x.device)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = torch.where(_some(gen, b, p)[:, 0, 0] > 0, k / k.sum(1, keepdim=True), (t == 0).float()).repeat_interleave(c, 0)
    y = F.pad(x, (radius,) * 4, mode="replicate").reshape(1, b * c, h + 2 * radius, w + 2 * radius)
    y = F.conv2d(F.conv2d(y, k[:, None, None], groups=b * c), k[:, None, :, None], groups=b * c)
    return y.reshape(b, c, h, w)


def erase(x, gen, p=0.5, n=3):
    """One to n rectangles of coloured noise. They stand for occluders the network has not been told about, so the targets stay."""
    b, _, h, w = x.shape
    size = _draw(gen, (b, n, 2), 0.1, 0.4)
    low = _draw(gen, (b, n, 2), -0.05, 1.05) - size / 2
    used = (torch.rand((b, 1), generator=gen, device=gen.device) < p) & (torch.arange(n, device=x.device) < torch.randint(1, n + 1, (b, 1), generator=gen, device=gen.device))
    v, u = ((torch.arange(m, device=x.device) + 0.5) / m for m in (h, w))
    for i in range(n):
        inside = ((v >= low[:, i, :1]) & (v < (low + size)[:, i, :1]))[:, :, None] & ((u >= low[:, i, 1:]) & (u < (low + size)[:, i, 1:]))[:, None]
        noise = _draw(gen, (b, 3, 1, 1), 0, 1) + _draw(gen, (b, 1, 1, 1), 0, 0.3) * torch.randn(x.shape, generator=gen, device=gen.device)
        x = torch.where((inside & used[:, i, None, None])[:, None], noise, x)
    return x


@torch.no_grad()
def augment(image, gen):
    """uint8 (B, 3, H, W) on the generator's device to the augmented, normalised network input."""
    b = len(image)
    x = image.float() / 255
    x = torch.lerp(x, colour(x, gen), _some(gen, b, 0.8))
    x = blur(x, gen)
    x = erase(x, gen)
    x = x + _some(gen, b, 0.5) * _draw(gen, (b, 1, 1, 1), 0, 0.06) * torch.randn(x.shape, generator=gen, device=gen.device)
    return normalise(255 * x.clamp(0, 1))
