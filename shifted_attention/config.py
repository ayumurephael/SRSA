"""Serialized architecture and execution settings for the SRSA family."""
from dataclasses import asdict, dataclass

ARCHITECTURE_ID = "dual-stream-srsa-v1"
SYSTEMS = ("F", "B", "A", "H192", "H512", "Kmerge")


@dataclass(frozen=True)
class ModelConfig:
    architecture_id: str = ARCHITECTURE_ID
    system: str = "F"
    patch_width: int = 8
    blocks: int = 8
    stream_width: int = 512
    temporal_heads: int = 8
    relation_heads: int = 8
    readout_heads: int = 8
    route_slots: int = 2
    route_dim: int = 64
    lag_radius: int = 8
    tau_min: float = 0.05
    root_seeds: int = 4
    point_seeds: int = 2
    aux_reconstruction: bool = True
    channel_chunk_size: int = 16
    source_chunk_size: int = 64
    time_chunk_size: int = 64
    patch_chunk_size: int = 8
    checkpoint_blocks: bool = True
    checkpoint_decoder: bool = True

    def __post_init__(self):
        if self.architecture_id != ARCHITECTURE_ID or self.system not in SYSTEMS:
            raise ValueError("Unrecognized architecture or comparison system")
        sizes = (self.patch_width, self.blocks, self.stream_width, self.temporal_heads,
                 self.relation_heads, self.readout_heads, self.route_slots, self.route_dim,
                 self.root_seeds, self.point_seeds, self.patch_chunk_size, self.time_chunk_size,
                 self.channel_chunk_size, self.source_chunk_size)
        if any(type(n) is not int or n < 1 for n in sizes):
            raise ValueError("Model dimensions and tile sizes must be positive integers")
        if (self.stream_width % 2 or self.stream_width % self.temporal_heads
                or self.stream_width % self.relation_heads or self.final_width % self.readout_heads):
            raise ValueError("Incompatible feature and attention head dimensions")
        if type(self.lag_radius) is not int or self.lag_radius < 0 or not 0 < self.tau_min < 0.1:
            raise ValueError("Invalid lag radius or inverse-temperature floor")
        if self.route_slots == 1 and self.route_dim != self.stream_width // self.relation_heads:
            raise ValueError("Single-slot routing reuses the matching Q/K projections")
        if self.merge_slots and self.route_slots != 2:
            raise ValueError("Kmerge requires two independently constructed slots")
        if self.shifted_control and self.relation_heads not in (6, 8):
            raise ValueError("The matched shifted controls use six or eight fixed offsets")

    @property
    def final_width(self):
        return 2 * self.stream_width

    @property
    def merge_slots(self):
        return self.system == "Kmerge"

    @property
    def shifted_control(self):
        return self.system in ("B", "H192", "H512")

    @property
    def shifts(self):
        return (0, -1, 1, -2, 2, -4, 4, -8)[:self.relation_heads]

    @classmethod
    def for_system(cls, name, *, stream_width=None):
        """Production preset. Routing and matching use the same per-head width."""
        width = stream_width if stream_width is not None else (192 if name == "H192" else 512)
        heads = 6 if name == "H192" else 8
        if type(width) is not int or width <= 0 or width % heads:
            raise ValueError(f"stream_width must be positive and divisible by {heads}")
        if name in ("H192", "H512") and width != int(name[1:]):
            raise ValueError(f"{name} has a fixed historical stream width")
        return cls(system=name, stream_width=width, temporal_heads=heads, relation_heads=heads,
                   readout_heads=heads, route_dim=width // heads,
                   aux_reconstruction=name not in ("A", "H192", "H512"))

    @classmethod
    def fixture(cls):
        return cls(stream_width=16, temporal_heads=2, relation_heads=2, readout_heads=2,
                   route_dim=8, blocks=1, patch_chunk_size=2)

    @classmethod
    def from_checkpoint(cls, config):
        if not isinstance(config, dict) or config.get("architecture_id") != ARCHITECTURE_ID:
            raise ValueError("Checkpoint must declare the SRSA architecture")
        missing = asdict(cls()).keys() - config.keys()
        if missing:
            raise ValueError(f"Incomplete SRSA model_config: {sorted(missing)}")
        return cls(**config)
