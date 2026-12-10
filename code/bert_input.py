import torch
import librosa
import librosa.display
import numpy as np
from transformers import AutoFeatureExtractor


import matplotlib.pylab as plt
pd_file = "F:/programare/project code/data/PC-GITA_per_task_44100Hz/vowels_and_ddk/DDK analysis/pataka/con normalizar/80-20 split/train/AVPEPUDEA0001_pataka_augmented_1.wav"
hc_file = "F:/programare/project code/data/PC-GITA_per_task_44100Hz/vowels_and_ddk/DDK analysis/pataka/con normalizar/80-20 split/train/AVPEPUDEAC0057_pataka.wav"
# pd_file = "F:/programare/project code/data/PC-GITA_per_task_44100Hz/vowels_and_ddk/DDK analysis/ka-ka-ka/con normalizar/80-20 split/train/AVPEPUDEA0023_ka_augmented_9.wav"
# hc_file = "F:/programare/project code/data/PC-GITA_per_task_44100Hz/vowels_and_ddk/DDK analysis/ka-ka-ka/con normalizar/80-20 split/train/AVPEPUDEAC0044_ka.wav"
# pd_file = "F:/programare/project code/data/PC-GITA_per_task_44100Hz/vowels_and_ddk/DDK analysis/pakata/con normalizar/80-20 split/train/AVPEPUDEA0037_pakata.wav"
audio, sr = librosa.load(pd_file, sr=16000, duration=1.0)

feature_extractor = AutoFeatureExtractor.from_pretrained("facebook/w2v-bert-2.0")
extracted_features = feature_extractor(audio, sampling_rate=sr, return_tensors="pt", padding=True)

modified_features = extracted_features.input_features.squeeze().cpu().detach().numpy()
modified_features = modified_features.T
odd_feats  = modified_features[:80, :]
even_feats = modified_features[80:, :]
x = modified_features.shape[1]
rebuilt1 = np.empty((80, 2*x), dtype=modified_features.dtype)
rebuilt1[:, 0::2] = even_feats
rebuilt1[:, 1::2] = odd_feats
librosa.display.specshow(rebuilt1)
plt.gca().set_aspect("auto")
plt.colorbar(label="Magnitude")
plt.xlabel("Time (s)")
plt.ylabel("Mel")
plt.show()

audio, sr = librosa.load(hc_file, sr=16000, duration=1.0)

feature_extractor = AutoFeatureExtractor.from_pretrained("facebook/w2v-bert-2.0")
extracted_features = feature_extractor(audio, sampling_rate=sr, return_tensors="pt", padding=True)

modified_features = extracted_features.input_features.squeeze().cpu().detach().numpy()
modified_features = modified_features.T
odd_feats  = modified_features[:80, :]
even_feats = modified_features[80:, :]
x = modified_features.shape[1]
rebuilt2 = np.empty((80, 2*x), dtype=modified_features.dtype)
rebuilt2[:, 0::2] = even_feats
rebuilt2[:, 1::2] = odd_feats
librosa.display.specshow(rebuilt2)
plt.gca().set_aspect("auto")
plt.colorbar(label="Magnitude")
plt.xlabel("Time (s)")
plt.ylabel("Mel")
plt.show()

vmin = min(rebuilt1.min(), rebuilt2.min())
vmax = max(rebuilt1.max(), rebuilt2.max())

duration = 1.0

for data in (rebuilt1, rebuilt2):
    times = np.linspace(0, duration, data.shape[1])
    
    librosa.display.specshow(
        data,
        x_coords=times,
        y_coords=np.arange(80),
        vmin=vmin,
        vmax=vmax,
    )
    ax = plt.gca()
    ax.set_aspect("auto")

    # Time axis (seconds)
    ax.set_xticks([0, 0.25, 0.50, 0.75, 1.00])
    ax.set_xticklabels(["0", "0.25", "0.50", "0.75", "1.00"])

    plt.colorbar(label="Magnitude")
    plt.xlabel("Time (s)")
    plt.ylabel("Mel-frequency bin")

    plt.show()
# mel_spec = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=80, fmax=8000)
# mel_spec_db = librosa.amplitude_to_db(mel_spec, ref=np.max)

# plt.figure(figsize=(12, 6))
# librosa.display.specshow(mel_spec_db, sr=sr, x_axis="time", y_axis="mel", cmap="viridis")
# plt.colorbar(label="dB")
# plt.title("Mel Spectrogram")
# plt.show()