from inference import load_model_checkpoint, evaluate_model, export_test_results, plot_metrics_per_metric
import config
from data_loader.loader import test_loader
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--model', type=str, default='v2', choices=['hta', 'v2', 'unet'])
parser.add_argument('--gpu', type=str, default='0')

args = parser.parse_args()
config.MODEL_VERSION = args.model
model, _ = config.load_model()
model = load_model_checkpoint(model, f"models/demucs_{args.model}.pt", device=config.DEVICE)
# model = load_model_checkpoint(model, f"models/waveunet.pt", device=config.DEVICE)

# evaluate_model_metrics = evaluate_model(model, test_loader, sources_names=config.SOURCES, device=config.DEVICE)

# # plot_dir = f"results/demucs_{args.model}"
# plot_dir = f"results/waveunet"
# # plot_metrics_per_metric(evaluate_model_metrics, output_dir=plot_dir, model_name=f"Demucs v2")
# plot_metrics_per_metric(evaluate_model_metrics, output_dir=plot_dir, model_name=f"WaveUNet")

plot_dir = f"outputs/demucs_{args.model}"
# plot_dir = f"outputs/waveunet"
test_dir = "data/test"
export_test_results(model=model, test_root=test_dir, output_dir=plot_dir, device=config.DEVICE)
