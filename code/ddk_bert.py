import torch
import librosa
import os
from tqdm import tqdm
import numpy as np
from transformers import AutoFeatureExtractor, Wav2Vec2BertModel
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

class HuggingFaceFeatureExtractor:
    def __init__(self, model_class, name):
        self.device = "cuda"
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(name)
        self.model = model_class.from_pretrained(name, output_hidden_states=True)
        self.model.eval()
        self.model.to(self.device)

    def __call__(self, audio, sr):
        inputs = self.feature_extractor(
            audio,
            sampling_rate=sr,
            return_tensors="pt",
            padding=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self.model(
                **inputs,
            )
        return outputs.last_hidden_state, outputs.hidden_states
    
FEATURE_EXTRACTORS = {
    "w2v-bert-2.0": lambda: HuggingFaceFeatureExtractor(
        Wav2Vec2BertModel, "facebook/w2v-bert-2.0"
    )
}

model_w2v2_bert = FEATURE_EXTRACTORS['w2v-bert-2.0']()

train_dir = 'F:/programare/project code/data/PC-GITA_per_task_44100Hz/vowels_and_ddk/DDK analysis/ta-ta-ta/con normalizar/80-20 split/train'
test_dir = 'F:/programare/project code/data/PC-GITA_per_task_44100Hz/vowels_and_ddk/DDK analysis/ta-ta-ta/con normalizar/80-20 split/test'
train_files = [k for k in sorted(os.listdir(train_dir))]
test_files = [k for k in sorted(os.listdir(test_dir))]
print("Training on %d files, holding out %d for testing" % (len(train_files), len(test_files)))

# shuffle files to ensure randomness
np.random.seed(42) # for reproducibility
np.random.shuffle(train_files)
np.random.shuffle(test_files)

sample_audio, sr = librosa.load(os.path.join(train_dir, train_files[0]), sr=16_000)
last_hidden_state, hidden_states = model_w2v2_bert(sample_audio, sr)
num_layers = len(hidden_states)

# Allocate feature arrays for training data
w2v2_bert_train_feats = np.zeros((len(train_files), num_layers + 1, 1024))
labels_train = np.zeros(len(train_files))

# # Process only training files
# for i, fi in enumerate(tqdm(train_files)):
#     audio, sr = librosa.load(os.path.join(train_dir, fi), sr=16_000)
#     last_hidden_state, hidden_states = model_w2v2_bert(audio, sr)
#     all_states = list(hidden_states) + [last_hidden_state]
#     mean_train_feats = [np.mean(h.squeeze().cpu().detach().numpy(), axis=0) for h in all_states]
#     w2v2_bert_train_feats[i] = np.stack(mean_train_feats)
#     labels_train[i] = 0 if 'C' in fi else 1

# # Save training features
# np.save('F:/programare/project code/data/PC-GITA_per_task_44100Hz/vowels_and_ddk/features/pd_w2v2_bert_petaka_80-20_split_train_features.npy', {'X': w2v2_bert_train_feats, 'y': labels_train, 'files': train_files})

# print("Testing on %d files" % (len(test_files)))

# # Allocate feature arrays for test data
# w2v2_bert_test_feats = np.zeros((len(test_files), num_layers + 1, 1024))
# labels_test = np.zeros(len(test_files))

# # Process only test files
# for i, fi in enumerate(tqdm(test_files)):
#     audio, sr = librosa.load(os.path.join(test_dir, fi), sr=16_000)
#     last_hidden_state, hidden_states = model_w2v2_bert(audio, sr)
#     all_states = list(hidden_states) + [last_hidden_state]
#     mean_test_feats = [np.mean(h.squeeze().cpu().detach().numpy(), axis=0) for h in all_states]
#     w2v2_bert_test_feats[i] = np.stack(mean_test_feats)
#     labels_test[i] = 0 if 'C' in fi else 1

# # Save test features
# np.save('F:/programare/project code/data/PC-GITA_per_task_44100Hz/vowels_and_ddk/features/pd_w2v2_bert_petaka_80-20_split_test_features.npy', {'X': w2v2_bert_test_feats, 'y': labels_test, 'files': test_files})

data_train = np.load('F:/programare/project code/data/PC-GITA_per_task_44100Hz/vowels_and_ddk/features/pd_w2v2_bert_ta-ta-ta_80-20_split_train_features.npy', allow_pickle=True).item()
X_train = data_train['X']
y_train = data_train['y']

data_test = np.load('F:/programare/project code/data/PC-GITA_per_task_44100Hz/vowels_and_ddk/features/pd_w2v2_bert_ta-ta-ta_80-20_split_test_features.npy', allow_pickle=True).item()
X_test = data_test['X']
y_test = data_test['y']

best_acc = 0
best_layer = 0

for layer in range(w2v2_bert_train_feats.shape[1]):
    X_train_layer = X_train[:, layer, :]
    X_test_layer = X_test[:, layer, :]

    clf = LogisticRegression(random_state=0).fit(X_train_layer, y_train)
    y_pred = clf.predict(X_test_layer)
    acc = np.mean(y_pred == y_test)

    print(f"Layer {layer}: Accuracy = {acc:.4f}")
    if acc > best_acc:
        best_acc = acc
        best_layer = layer

print(f"\nBest layer: {best_layer} with accuracy: {best_acc:.4f}")

# Train final classifier
clf_final = LogisticRegression(random_state=0).fit(X_train[:, best_layer, :], y_train)

print(f"Data shape (train): {X_train.shape}")
print(f"Data shape (test): {X_test.shape}")

print(f"TRAIN set: Number of PD samples: {np.where(y_train==1)[0].shape[0]} | Number of healthy control samples: {np.where(y_train==0)[0].shape[0]}")
print(f"TEST set: Number of PD samples: {np.where(y_test==1)[0].shape[0]} | Number of healthy control samples: {np.where(y_test==0)[0].shape[0]}")

y_hat_train = clf_final.predict(X_train[:, best_layer, :])
cm = confusion_matrix(y_train, y_hat_train, normalize='true')
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", cbar=False,
            xticklabels=['Predicted 0', 'Predicted 1'],
            yticklabels=['Target 0', 'Target 1'])
plt.title("Confusion Matrix for the TRAINING set")
plt.xlabel("Predicted Label")
plt.ylabel("True Label");

y_hat_test = clf_final.predict(X_test[:, best_layer, :])
cm = confusion_matrix(y_test, y_hat_test, normalize='true')
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", cbar=False,
            xticklabels=['Predicted 0', 'Predicted 1'],
            yticklabels=['Target 0', 'Target 1'])
plt.title("Confusion Matrix for TEST set")
plt.xlabel("Predicted Label")
plt.ylabel("True Label");

test_file = "F:/programare/project code/data/PC-GITA_per_task_44100Hz/vowels_and_ddk/samples/ta.wav"

audio, sr = librosa.load(test_file, sr=sr)
last_hidden_state, hidden_states = model_w2v2_bert(audio, sr)
all_states = list(hidden_states) + [last_hidden_state]
mean_feats = [np.mean(h.squeeze().cpu().detach().numpy(), axis=0) for h in all_states]

x_input = mean_feats[best_layer].reshape(1, -1)
pred = clf_final.predict(x_input)
label = "HC" if pred[0] == 0 else "PD"
print(label)