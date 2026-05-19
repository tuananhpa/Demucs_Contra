model_config = {
    "expected_sr": 22050,
    "mono_downmix": False,
    "num_frames": 16384,

    "num_layers": 8,
    "num_initial_filters": 24,
    "filter_size": 15,
    "merge_filter_size": 5,

    "context": True,
    "output_type": "difference",

    "upsampling": "linear",
    "output_activation": "tanh",

    "task": "voice",

    "batch_size": 8,
    "init_sup_sep_lr": 1e-4,
    "epoch_it": 1500,

    "augmentation": True,

    "num_workers": 4,
    "cache_size": 3000,

    "input_filter_size": 15,
    "output_filter_size": 1,

    "source_names": ["bass", "drums", "other", "vocals"],
    "normalize": True
}