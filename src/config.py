import torch
from modeling.demucs_v2 import Demucs
from modeling.demucs_hta import Demucs_v2
from modeling.waveunet import UnetAudioSeparator
from modeling.tasnet import ConvTasNet
from config_unet import model_config

print("Start import done")

MODEL_VERSION = 'v2'

DATA_ROOT = 'data/'
SOURCES = ['drums', 'bass', 'other', 'vocals']
SEGMENT = 4
STRIDE = 1
MAX_TRACKS_TRAIN = None
MAX_TRACKS_TEST = None
GROUP_SIZE = 4
BATCH_SIZE = 1
NUM_WORKERS = 4
PERSISTENT_WORKERS = False

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("DEVICE =", DEVICE)

LR = 5e-5
WARMUP_STEPS = 5000
NUM_EPOCHS = 90
TOTAL_STEPS = 136400
CHECKPOINT_DIR_DEMUCS_V1 = "checkpoints"
CHECKPOINT_DIR_DEMUCS_V2 = "checkpointsv2"
CHECKPOINT_DIR_UNET = "checkpointwave"
CHECKPOINT_TASNET = "checkpointtasnet"
RESUME = True

AUGMENT_PARAMS = {
    "shift": 1,
    "min_val": 0.25,
    "max_val": 1.25,
    "proba": 0.5,
    "same": True
}
# AUGMENT_PARAMS = None

print("Config loaded")


def load_model():

    if MODEL_VERSION == "v2":
        model = Demucs(sources=SOURCES, normalize=True)
        model = model.to(DEVICE)
        ckpt_dir = CHECKPOINT_DIR_DEMUCS_V1

    elif MODEL_VERSION == "hta":
        model = Demucs_v2(normalize=True)
        model = model.to(DEVICE)
        ckpt_dir = CHECKPOINT_DIR_DEMUCS_V2
        
    elif MODEL_VERSION == "unet":
        model = UnetAudioSeparator(model_config)
        model = model.to(DEVICE)
        ckpt_dir = CHECKPOINT_DIR_UNET
    
    elif MODEL_VERSION == "tas":
        model = ConvTasNet(sources=SOURCES)
        model = model.to(DEVICE)
        ckpt_dir = CHECKPOINT_TASNET
        
    else:
        print("Invalid MODEL_VERSION")
        raise ValueError("Invalid MODEL_VERSION")

    return model, ckpt_dir


