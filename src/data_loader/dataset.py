import random, torch, torch.nn.functional as F
from torch.utils.data import Dataset
import warnings
if not hasattr(warnings, "warning"): warnings.warning = warnings.warn
import os
import soundfile as sf
import random
import torch
import torchaudio
import torch.nn.functional as F
from torch.utils.data import Dataset


class AudioDatasetMusDB(Dataset):
    def __init__(
        self,
        augment=None,
        sources=("drums", "bass", "other", "vocals"),
        root_dir="/content/musdb18",
        subset="train",
        segment=11,
        stride=1,
        normalize=True,
        max_tracks=None,
        shuffle_tracks=False
    ):
        self.augment = augment
        self.sources = list(sources)
        self.segment = segment
        self.stride = stride
        self.normalize = normalize

        self.tracks = self._scan_tracks(root_dir, subset)
        if shuffle_tracks:
            random.shuffle(self.tracks)
        if max_tracks is not None:
            self.tracks = self.tracks[:max_tracks]

        self.metadata = self._build_metadata()
        print(f"Dataset ready: {len(self)} segments")

    def _scan_tracks(self, root_dir, subset):
        base = os.path.join(root_dir, subset)
        tracks = []

        for name in sorted(os.listdir(base)):
            track_dir = os.path.join(base, name)
            if not os.path.isdir(track_dir):
                continue

            mix_path = os.path.join(track_dir, "mixture.wav")
            src_paths = {
                s: os.path.join(track_dir, f"{s}.wav")
                for s in self.sources
            }

            if not os.path.exists(mix_path):
                continue
            if not all(os.path.exists(p) for p in src_paths.values()):
                continue

            tracks.append({
                "name": name,
                "mix": mix_path,
                "sources": src_paths
            })

        return tracks

    def _build_metadata(self):
        md = []
        self.cumulative_segments = [0]

        for tr in self.tracks:
            info = sf.info(tr["mix"])
            sr = info.samplerate
            dur = info.frames / sr

            if dur <= self.segment:
                n_seg = 1
            else:
                n_seg = int(dur - self.segment) + 1

            md.append({
                "rate": sr,
                "n_segments": n_seg
            })
            self.cumulative_segments.append(
                self.cumulative_segments[-1] + n_seg
            )

        return md

    def _find_track_idx(self, idx):
        L, R = 0, len(self.cumulative_segments) - 1
        while L < R:
            m = (L + R) // 2
            if self.cumulative_segments[m] <= idx:
                L = m + 1
            else:
                R = m
        t = L - 1
        return t, idx - self.cumulative_segments[t]

    def __len__(self):
        return self.cumulative_segments[-1]

    def _load_segment(self, path, sr, start, length):
        offset = int(start * sr)
        num_frames = int(length * sr)

        wav, file_sr = sf.read(
            path,
            start=offset,
            frames=num_frames,
            dtype="float32",
            always_2d=True
        )
        wav = torch.from_numpy(wav.T)

        if file_sr != sr:
            wav = torchaudio.functional.resample(wav, file_sr, sr)

        if wav.shape[-1] < num_frames:
            wav = F.pad(wav, (0, num_frames - wav.shape[-1]))

        return wav
    
    def __getitem__(self, idx):
        t, s = self._find_track_idx(idx)
        tr = self.tracks[t]
        meta = self.metadata[t]
        sr = meta["rate"]

        start_time = float(s)
        target_len = int(self.segment * sr)

        # Load mixture
        mix = self._load_segment(
            tr["mix"], sr, start_time, self.segment
        )

        # Load sources
        stems = []
        for src in self.sources:
            wav = self._load_segment(
                tr["sources"][src], sr, start_time, self.segment
            )
            stems.append(wav)

        stems = torch.stack(stems, dim=0)  # (4, C, T)

        if self.augment:
            stems = self.augment(stems.unsqueeze(0)).squeeze(0)
            mix = stems.sum(dim=0)

        if self.normalize:
            rms = mix.pow(2).mean(dim=(-1, -2), keepdim=True).sqrt()
            mix = mix / (rms + 1e-9)
            stems = stems / (rms.unsqueeze(0) + 1e-9)

        return mix, stems



class CollateRemix:
    def __init__(self, remix=None, normalize=True):
        self.remix = remix
        self.normalize = normalize

    def __call__(self, batch):
        m, s = zip(*batch)
        m, s = torch.stack(m), torch.stack(s)
        if self.remix:
            s = self.remix(s)
            m = s.sum(dim=1)
        if self.normalize:
            rms = (m.pow(2).mean(dim=(-1,-2), keepdim=True)).sqrt()
            m = m / (rms + 1e-9)
            s = s / (rms.unsqueeze(1) + 1e-9)
        return m, s
