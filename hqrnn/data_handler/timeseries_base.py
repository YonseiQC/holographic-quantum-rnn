import jax
import jax.numpy as jnp
from hqrnn.config.base import Config

# binary decomposition encoding: sign bit, then round(|x| / 2**-nu) in binary; MSB first (data wire 0)

class TimeSeriesDataHandler:
    def __init__(self, config: Config):
        self.config = config
        self.n_D = config.model_cfg.n_D
        self.nu = config.dataset_cfg.resolution_exponent
        self.delta = 2.0 ** (-self.nu)
        self.M = 2 ** (self.n_D - 1)  # magnitude levels 0 to M-1
        self.S = (self.M - 1) * self.delta  # largest representable magnitude
        self.X = None
        self.Y = None

    def _clip_rate(self, x):
        return jnp.clip(x, -self.S, self.S)

    def _normalize(self, x):
        x_clipped = self._clip_rate(jnp.asarray(x))
        sign_bit = (x_clipped < 0).astype(jnp.int32)
        magnitude = jnp.clip(jnp.rint(jnp.abs(x_clipped) / self.delta), 0, self.M - 1).astype(jnp.int32)
        powers = 2 ** jnp.arange(self.n_D - 2, -1, -1)
        magnitude_bits = (jnp.floor_divide(magnitude[..., None], powers) % 2).astype(jnp.int32)
        return jnp.concatenate([sign_bit[..., None], magnitude_bits], axis=-1)  # bits: sign, magnitude

    def _denormalize(self, bits):
        bits = jnp.asarray(bits)
        powers = 2 ** jnp.arange(self.n_D - 2, -1, -1)
        magnitude = jnp.sum(bits[..., 1:] * powers, axis=-1)
        sign = 1.0 - 2.0 * bits[..., 0]
        return (sign * magnitude * self.delta).astype(jnp.float32)

    def _value_to_int(self, bits):
        powers = 2 ** jnp.arange(bits.shape[-1] - 1, -1, -1)
        return jnp.sum(bits * powers).astype(jnp.int32)  # basis-state index

    def rate_levels(self):
        """Rate of every basis state of Reg.D, indexed by integer label."""
        K = 2 ** self.n_D
        all_bits = jnp.array([[(i >> (self.n_D - 1 - j)) & 1 for j in range(self.n_D)] for i in range(K)])
        return self._denormalize(all_bits)
