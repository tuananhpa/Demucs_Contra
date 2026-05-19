from pathlib import Path
import sys

current_dir = Path(__file__).parent.resolve()
parent_dir = current_dir.parent
sys.path.append(str(parent_dir))
from inference import load_contra_checkpoint, evaluate_contra_model, export_test_results, plot_metrics_per_metric
import config
from data_loader.loader import test_loader
import argparse
from modeling.contragan import DemucsContra
import os
parser = argparse.ArgumentParser()
parser.add_argument('--model', type=str, default='v1', choices=['v1', 'v2', 'DeCon'])
parser.add_argument('--gpu', type=str, default='0')

args = parser.parse_args()
model = DemucsContra()
model = load_contra_checkpoint(model, f"/workspace/music_demucs_contra/models/demucs_contra_latest.pt", device=config.DEVICE)

evaluate_model_metrics = evaluate_contra_model(model, test_loader, sources_names=config.SOURCES, device=config.DEVICE)

plot_dir = f"/workspace/music_demucs_contra/results/demucs_contra"
os.makedirs(plot_dir, exist_ok=True)
plot_metrics_per_metric(evaluate_model_metrics, output_dir=plot_dir, model_name=f"Demucs {args.model}")

output_dir = f"/workspace/music_demucs_contra/outputs/demucs_contra"
test_dir = "/workspace/music_demucs_contra/data/test"
export_test_results(model=model, test_root=test_dir, output_dir=plot_dir, device=config.DEVICE, contra=True)
