import jax
import jax.numpy as jnp
from hqrnn.config.base import Config

# --- 1. Shared time-series handler ---

class TimeSeriesDataHandler:
    def __init__(self, config: Config):
        self.config = config
        self.n_D = config.model_cfg.n_D
        self.exp = config.dataset_cfg.normalize_exponent
        self.M = 2 ** (self.n_D - 1)  # half of the 2**n_D classes
        self.S = jnp.sum(1 / 2 ** jnp.arange(self.exp, self.exp + self.n_D - 1))  # largest representable abs rate
        self.X = None
        self.Y = None

    def _clip_rate(self, x):
        return jnp.clip(x, -self.S + 1e-8, self.S - 1e-8)

    def _normalize(self, x):
        x_clipped = self._clip_rate(jnp.asarray(x))
        idx_bin = jnp.rint((x_clipped / self.S + 1) * (self.M - 0.5)).astype(jnp.int32)  # rate to class index
        powers = 2 ** jnp.arange(self.n_D - 1, -1, -1)
        return (jnp.floor_divide(idx_bin, powers) % 2).astype(jnp.int32)  # class index to n_D bits

    def _denormalize(self, bits):
        idx = jnp.sum(bits * (2 ** jnp.arange(self.n_D - 1, -1, -1)), axis=-1)
        x = ((idx / (self.M - 0.5)) - 1) * self.S
        return x.astype(jnp.float32)

    def _value_to_int(self, bits):
        powers = 2 ** jnp.arange(bits.shape[-1] - 1, -1, -1)
        return jnp.sum(bits * powers).astype(jnp.int32)