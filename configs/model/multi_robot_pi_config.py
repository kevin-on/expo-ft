"""EXPO online settings; model and preprocessing come from the SFT checkpoint."""
from configs.model import expo_ft_pi_config


def get_config():
    config = expo_ft_pi_config.get_config()
    for key in ("pi05_config_name", "pi05_resize_size", "pi05_weight_loader_path",
                "pi05_assets_dir", "pi05_asset_id"):
        del config[key]
    config.initial_sft_checkpoint = ""  # Full SFT step directory or compact SFT .safetensors file.
    config.pi05_learning_rate = 2.5e-5  # Separate from the EXPO edit actor_lr.
    config.pi05_adam_b1 = 0.9
    config.pi05_adam_b2 = 0.95
    config.pi05_adam_eps = 1e-8
    config.pi05_weight_decay = 1e-10
    config.pi05_clip_gradient_norm = 1.0
    return config
