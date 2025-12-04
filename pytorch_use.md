# PyTorch Usage Documentation
## Speech-to-Text Transcriptor with PyTorch QuartzNet

---

## Table of Contents
1. [Overview](#overview)
2. [Project Architecture](#project-architecture)
3. [PyTorch Files Extracted](#pytorch-files-extracted)
4. [Detailed Component Breakdown](#detailed-component-breakdown)
5. [Key PyTorch Features Used](#key-pytorch-features-used)
6. [Dependencies](#dependencies)
7. [Usage Examples](#usage-examples)

---

## Overview

This project implements a Speech-to-Text (ASR) system using PyTorch and the QuartzNet architecture. The codebase leverages PyTorch for:
- Deep learning model training with CTC (Connectionist Temporal Classification) loss
- Audio processing and feature extraction using torchaudio
- Model inference and evaluation
- Checkpoint management and model persistence

**PyTorch Version**: Compatible with PyTorch 1.x/2.x
**Primary Use Case**: Automatic Speech Recognition (ASR) with QuartzNet model

---

## Project Architecture

```
pytorch_code/
├── train.py        # Training pipeline with CTCLoss and optimizer
├── test.py         # Inference, evaluation, WER/CER metrics
└── my_utils.py     # Audio processing, mel-spectrogram, CTC decoding
```

### Data Flow
```
Audio File → AudioProcessor → Mel-Spectrogram → QuartzNet Model → CTC Logits → Greedy Decode → Text
```

---

## PyTorch Files Extracted

All PyTorch-related code has been extracted to the `pytorch_code/` directory:

1. **train.py** - 48 lines, Training infrastructure
2. **test.py** - 185 lines, Testing and evaluation
3. **my_utils.py** - 232 lines, Audio utilities and CTC processing

---

## Detailed Component Breakdown

### 1. train.py - Training Pipeline

**Purpose**: Implements the QuartzNet training loop with CTC loss

**Key Classes**:
- `QuartzNetTrainer`: Main training orchestrator

**PyTorch Components**:

#### Initialization (Lines 9-17)
```python
def __init__(self, model: QuartzNet, config: dict):
    self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    self.model.to(self.device)
    self.criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)
    self.writer = SummaryWriter(config['training'].get('log_dir','logs'))
```

**Features**:
- **Device Management**: Automatic CUDA detection and model placement
- **Loss Function**: CTC Loss with blank token at index 0
- **Optimizer**: Adam optimizer with configurable learning rate
- **Logging**: TensorBoard integration via `SummaryWriter`

#### Training Loop (Lines 19-30)
```python
def train_epoch(self, dataloader, epoch: int):
    self.model.train()
    total_loss = 0.0
    for batch_idx, batch in enumerate(tqdm(dataloader, desc=f'Epoch {epoch}')):
        mel_spec, targets, target_lengths = batch['mel_spec'].to(self.device), ...
        output = self.model(mel_spec)
        output_lengths = torch.full((mel_spec.size(0),), output.size(2), ...)
        loss = self.criterion(output.permute(2,0,1), targets, output_lengths, target_lengths)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
```

**Training Process**:
1. Move batch data to device
2. Forward pass through QuartzNet model
3. Calculate CTC loss (with permutation for correct shape)
4. Backpropagation and optimizer step
5. Log metrics to TensorBoard

#### Checkpoint Saving (Lines 32-38)
```python
def save_checkpoint(self, epoch: int, loss: float):
    torch.save({
        'epoch': epoch,
        'model_state_dict': self.model.state_dict(),
        'optimizer_state_dict': self.optimizer.state_dict(),
        'loss': loss
    }, path)
```

**Saved Components**:
- Model weights (state_dict)
- Optimizer state (for resuming training)
- Training metadata (epoch, loss)

---

### 2. test.py - Testing & Evaluation

**Purpose**: Load trained models and perform inference with metrics calculation

**Key Classes**:
- `QuartzNetTester`: Handles model loading and transcription

**PyTorch Components**:

#### Flexible Checkpoint Loading (Lines 27-64)
```python
def _extract_state_dict(ckpt: Any) -> Dict[str, torch.Tensor]:
    """Handle common PyTorch checkpoint layouts and strip prefixes."""
    if isinstance(ckpt, dict):
        if "model_state_dict" in ckpt:
            sd = ckpt["model_state_dict"]
        elif "state_dict" in ckpt:
            sd = ckpt["state_dict"]
    # Strip 'module.' and 'model.' prefixes
    for k, v in sd.items():
        if k.startswith("module."):
            nk = k[7:]  # Remove DataParallel wrapper prefix
        if k.startswith("model."):
            nk = k[6:]
```

**Features**:
- Handles multiple checkpoint formats (`.pt`, `.pth`, `.nemo`)
- Automatically strips common prefixes (`module.`, `model.`)
- Flexible state dict extraction
- Non-strict loading with missing/unexpected key reporting

#### Model Initialization (Lines 75-100)
```python
def __init__(self, model_path: str, processor: AudioProcessor, device: Optional[str] = None):
    self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))

    if model_path.lower().endswith(".nemo"):
        # NeMo model loading
        self.nemo_model = ASRModel.restore_from(model_path, map_location=str(self.device))
        self.nemo_model.eval()
    else:
        # PyTorch QuartzNet loading
        self.model = QuartzNet()
        missing, unexpected = _load_weights_flex(self.model, model_path, self.device)
        self.model.eval()
```

**Supports Two Inference Modes**:
1. **NeMo Models** (`.nemo` files): Uses NeMo toolkit
2. **PyTorch Models** (`.pt`/`.pth` files): Direct PyTorch inference

#### Transcription Pipeline (Lines 102-118)
```python
def transcribe(self, audio_path: str) -> str:
    waveform = self.processor.load_audio(audio_path)  # torch.Tensor [T]

    if self.use_nemo:
        preds = self.nemo_model.transcribe([audio_path])
        return preds[0]
    else:
        mel = self.processor.audio_to_mel_spectrogram(waveform)  # [n_mels, T]
        mel = mel.unsqueeze(0).to(self.device)  # [1, n_mels, T]
        with torch.no_grad():
            logits = self.model(mel)  # [1, vocab, T]
        return self.processor.decode_predictions(logits[0])
```

**Inference Steps**:
1. Load audio file to waveform tensor
2. Convert to mel-spectrogram features
3. Add batch dimension and move to device
4. Run inference with `torch.no_grad()` (no gradient calculation)
5. Decode CTC logits to text

#### Metrics Computation (Lines 128-165)
- WER (Word Error Rate) - raw and normalized
- CER (Character Error Rate) - raw and normalized
- JSON output with timestamps and metadata
- CSV summary for batch evaluation

---

### 3. my_utils.py - Audio Processing & CTC Utilities

**Purpose**: Audio preprocessing, feature extraction, and CTC decoding

**Key Classes**:
- `AudioProcessor`: Core audio processing with PyTorch/torchaudio

**PyTorch Components**:

#### Text Processing for CTC (Lines 28-57)
```python
# Vocabulary: <blank>, space, apostrophe, a-z (29 tokens total)
IDX_TO_CHAR = ["<blank>", " ", "'"] + [chr(c) for c in range(ord("a"), ord("z") + 1)]
CHAR_TO_IDX = {ch: i for i, ch in enumerate(IDX_TO_CHAR)}

def text_to_indices(s: str) -> List[int]:
    s = normalize_text(s)  # lowercase, remove punctuation
    return [CHAR_TO_IDX[ch] for ch in s if ch in CHAR_TO_IDX]

def indices_to_text(idxs: List[int]) -> str:
    chars = [IDX_TO_CHAR[i] for i in idxs if 0 < i < len(IDX_TO_CHAR)]
    return "".join(chars)
```

**CTC Character Set**:
- Index 0: `<blank>` (CTC blank token)
- Index 1: `<space>`
- Index 2: `'` (apostrophe)
- Index 3-28: `a-z`

#### Audio Loading with torchaudio (Lines 98-114)
```python
def load_audio(self, path: str) -> torch.Tensor:
    """Returns a 1D float32 tensor (T,) at self.sample_rate."""
    if HAVE_TORCHAUDIO:
        wav, sr = torchaudio.load(path)  # (C, T)
        if wav.dim() == 2 and wav.size(0) > 1:
            wav = wav.mean(dim=0, keepdim=True)  # Convert to mono
        if sr != self.sample_rate:
            wav = torchaudio.functional.resample(wav, sr, self.sample_rate)
        return wav.squeeze(0).to(torch.float32)
```

**Audio Processing Steps**:
1. Load audio file (multi-format support)
2. Convert stereo to mono (average channels)
3. Resample to 16kHz if needed
4. Return as 1D float32 tensor

#### Mel-Spectrogram Extraction (Lines 117-153)
```python
def audio_to_mel_spectrogram(self, waveform: torch.Tensor) -> torch.Tensor:
    """
    Input: waveform (T,) float32
    Output: log-Mel spectrogram (n_mels, time) float32
    """
    if HAVE_TORCHAUDIO:
        spec = self._mel_transform(waveform.unsqueeze(0))  # (1, n_mels, time)
        spec = spec.squeeze(0)  # (n_mels, time)
        spec = torch.log(spec.clamp_min(self.mel.eps))

    # Normalization
    spec = spec - spec.mean(dim=1, keepdim=True)
    std = spec.std(dim=1, keepdim=True).clamp_min(1e-5)
    spec = spec / std
    return spec
```

**Mel-Spectrogram Configuration**:
- **Sample Rate**: 16kHz
- **n_fft**: 512 (~32ms window)
- **win_length**: 400 (25ms)
- **hop_length**: 160 (10ms)
- **n_mels**: 64 mel-frequency bins
- **Normalization**: HTK scale, Slaney norm
- **Post-processing**: Log compression + mean/std normalization

#### CTC Greedy Decoding (Lines 156-189)
```python
def greedy_ctc_decode(self, logits: torch.Tensor) -> List[int]:
    """
    Greedy decode from frame-wise logits.
    logits: (C, T) or (T, C). Returns label indices after collapsing.
    """
    path = torch.argmax(logits, dim=0).tolist()  # Argmax per frame

    # Collapse repeats, remove blanks
    collapsed = []
    prev = None
    for p in path:
        if p == 0:  # blank token
            prev = p
            continue
        if p != prev:
            collapsed.append(p)
        prev = p
    return collapsed

def decode_predictions(self, logits: torch.Tensor) -> str:
    """logits: (C,T) or (T,C). Returns decoded string."""
    ids = self.greedy_ctc_decode(logits)
    return indices_to_text(ids)
```

**CTC Decoding Algorithm**:
1. Take argmax at each time step
2. Collapse consecutive repeated labels
3. Remove blank tokens (index 0)
4. Convert indices to characters

#### DataLoader Collation (Lines 200-231)
```python
def pad_collate(self, batch: List[dict]):
    """
    Collate function for DataLoader.
    Input: List of {'mel_spec': Tensor[n_mels, T], 'text': str}
    Output: Padded batch for CTC training
    """
    # Pad spectrograms to max length
    lengths = [b["mel_spec"].shape[1] for b in batch]
    T_max = max(lengths)
    mel_specs = torch.zeros((B, n_mels, T_max), dtype=torch.float32)
    for i, b in enumerate(batch):
        t = b["mel_spec"].shape[1]
        mel_specs[i, :, :t] = b["mel_spec"]

    # Flatten text targets for CTC
    targets_list = [self.encode_text(b["text"]) for b in batch]
    target_lengths = torch.tensor([t.numel() for t in targets_list], dtype=torch.long)
    text_targets = torch.cat(targets_list)

    return {
        "mel_spec": mel_specs,           # [B, n_mels, T_max]
        "text": text_targets,            # [sum(target_lengths)]
        "target_lengths": target_lengths # [B]
    }
```

**Batch Preparation**:
- Pads mel-spectrograms to same length
- Flattens text targets (CTC requirement)
- Returns target lengths for CTC loss calculation

---

## Key PyTorch Features Used

### Core PyTorch (`torch`)
| Feature | Location | Purpose |
|---------|----------|---------|
| `torch.device()` | train.py:12, test.py:76 | Device management (CPU/CUDA) |
| `torch.cuda.is_available()` | train.py:12, test.py:76 | Check GPU availability |
| `torch.save()` | train.py:36 | Save model checkpoints |
| `torch.load()` | test.py:61 | Load model checkpoints |
| `torch.no_grad()` | test.py:116 | Disable gradient computation for inference |
| `torch.tensor()` | my_utils.py:198, 224 | Create tensors from data |
| `torch.zeros()` | my_utils.py:217 | Create zero-initialized tensors |
| `torch.cat()` | my_utils.py:225 | Concatenate tensors |
| `torch.full()` | train.py:25 | Create tensor filled with scalar value |
| `torch.argmax()` | my_utils.py:171 | Get index of maximum value |

### Neural Network (`torch.nn`)
| Feature | Location | Purpose |
|---------|----------|---------|
| `nn.CTCLoss` | train.py:14 | Connectionist Temporal Classification loss |
| `nn.Module` | test.py:60 | Base class for models |
| `.to(device)` | train.py:13, test.py:87 | Move model/tensors to device |
| `.train()` / `.eval()` | train.py:20, test.py:88 | Set training/evaluation mode |
| `.state_dict()` | train.py:36 | Get model parameters |
| `.load_state_dict()` | test.py:63 | Load model parameters |

### Optimization (`torch.optim`)
| Feature | Location | Purpose |
|---------|----------|---------|
| `torch.optim.Adam` | train.py:15 | Adam optimizer |
| `.zero_grad()` | train.py:27 | Clear gradients |
| `.backward()` | train.py:27 | Compute gradients |
| `.step()` | train.py:27 | Update parameters |

### Audio Processing (`torchaudio`)
| Feature | Location | Purpose |
|---------|----------|---------|
| `torchaudio.load()` | my_utils.py:103 | Load audio files |
| `torchaudio.functional.resample()` | my_utils.py:109 | Resample audio to target sample rate |
| `torchaudio.transforms.MelSpectrogram` | my_utils.py:82-94 | Mel-spectrogram feature extraction |

### Tensor Operations
| Operation | Location | Purpose |
|-----------|----------|---------|
| `.mean()` | my_utils.py:105, 150 | Calculate mean |
| `.std()` | my_utils.py:151 | Calculate standard deviation |
| `.clamp_min()` | my_utils.py:130, 151 | Clamp values to minimum |
| `.permute()` | train.py:26 | Rearrange tensor dimensions |
| `.unsqueeze()` | test.py:115, my_utils.py:127 | Add dimension |
| `.squeeze()` | my_utils.py:110, 128 | Remove dimension |
| `.size()` / `.shape` | train.py:25, my_utils.py:213 | Get tensor dimensions |
| `.view()` / `.reshape()` | my_utils.py:123, 107 | Reshape tensor |
| `.to(dtype)` | my_utils.py:110, 114 | Convert data type |

### Logging & Monitoring
| Feature | Location | Purpose |
|---------|----------|---------|
| `SummaryWriter` | train.py:3, 17 | TensorBoard logging |
| `.add_scalar()` | train.py:29 | Log scalar metrics |

---

## Dependencies

### Required PyTorch Packages
```
torch>=1.13.0
torchaudio>=0.13.0
```

### Alternative Audio Backend (if torchaudio unavailable)
```
librosa>=0.10.0
soundfile>=0.12.0
```

### Additional Dependencies
```
numpy>=1.24.0
jiwer>=2.5.0          # WER/CER metrics
tqdm>=4.65.0          # Progress bars
tensorboard>=2.12.0   # Training logging
```

### Optional Dependencies
```
nemo_toolkit[asr]     # For .nemo checkpoint support (NeMo models)
```

---

## Usage Examples

### 1. Training a Model

```python
import yaml
from models import QuartzNet
from train import QuartzNetTrainer

# Load configuration
config = yaml.safe_load(open("config.yml", "r"))

# Initialize model and trainer
model = QuartzNet()
trainer = QuartzNetTrainer(model, config)

print(f"Training on device: {trainer.device}")

# Training loop (you need to provide your DataLoader)
for epoch in range(config['training']['num_epochs']):
    avg_loss = trainer.train_epoch(train_dataloader, epoch)
    print(f"Epoch {epoch}: Loss = {avg_loss:.4f}")

    # Save checkpoint every N epochs
    if epoch % 5 == 0:
        trainer.save_checkpoint(epoch, avg_loss)
```

### 2. Running Inference

```python
from test import QuartzNetTester
from my_utils import AudioProcessor

# Initialize processor and tester
processor = AudioProcessor(sample_rate=16000)
tester = QuartzNetTester(
    model_path="checkpoints/quartznet_epoch_20.pt",
    processor=processor,
    device="cuda"  # or "cpu"
)

# Transcribe a single audio file
audio_path = "audio_samples/sample.wav"
reference_text = "hello world this is a test"

transcript = tester.transcribe(audio_path)
print(f"Transcription: {transcript}")

# Save results with metrics
from test import save_result
out_json, metrics = save_result(audio_path, reference_text, transcript)
print(f"WER: {metrics['WER_norm']:.2%}")
print(f"CER: {metrics['CER_norm']:.2%}")
print(f"Results saved to: {out_json}")
```

### 3. Processing Audio

```python
from my_utils import AudioProcessor
import torch

# Initialize processor
processor = AudioProcessor(sample_rate=16000)

# Load and process audio
waveform = processor.load_audio("audio.wav")  # Returns torch.Tensor [T]
print(f"Waveform shape: {waveform.shape}")

# Convert to mel-spectrogram
mel_spec = processor.audio_to_mel_spectrogram(waveform)  # Returns [n_mels, time]
print(f"Mel-spectrogram shape: {mel_spec.shape}")

# Encode text for training
text = "hello world"
indices = processor.encode_text(text)  # Returns torch.Tensor of label indices
print(f"Text indices: {indices}")

# Decode CTC predictions
logits = torch.randn(29, 100)  # Example logits [vocab_size, time_steps]
decoded_text = processor.decode_predictions(logits)
print(f"Decoded text: {decoded_text}")
```

### 4. Batch Processing with DataLoader

```python
import torch
from torch.utils.data import DataLoader, Dataset
from my_utils import AudioProcessor

class ASRDataset(Dataset):
    def __init__(self, audio_paths, transcripts, processor):
        self.audio_paths = audio_paths
        self.transcripts = transcripts
        self.processor = processor

    def __len__(self):
        return len(self.audio_paths)

    def __getitem__(self, idx):
        waveform = self.processor.load_audio(self.audio_paths[idx])
        mel_spec = self.processor.audio_to_mel_spectrogram(waveform)
        return {
            'mel_spec': mel_spec,
            'text': self.transcripts[idx]
        }

# Create dataset and dataloader
processor = AudioProcessor()
dataset = ASRDataset(audio_paths, transcripts, processor)
dataloader = DataLoader(
    dataset,
    batch_size=8,
    shuffle=True,
    collate_fn=processor.pad_collate,
    num_workers=4
)

# Iterate through batches
for batch in dataloader:
    mel_specs = batch['mel_spec']        # [B, n_mels, T_max]
    text_targets = batch['text']         # [sum(target_lengths)]
    target_lengths = batch['target_lengths']  # [B]

    # Your training code here
    pass
```

### 5. Evaluating on a Dataset

```python
from test import QuartzNetTester, evaluate_dataset
from my_utils import AudioProcessor
import json

# Load test manifest (list of {'audio_filepath': path, 'text': ground_truth})
with open("test_manifest.json", "r") as f:
    test_items = [json.loads(line) for line in f]

# Initialize tester
processor = AudioProcessor()
tester = QuartzNetTester("checkpoints/best_model.pt", processor)

# Run evaluation
results = evaluate_dataset(tester, test_items)

# Results are saved to outputs/eval/ with CSV summary
print(f"Evaluated {len(results['results'])} samples")
print(f"Average WER: {sum(r['WER_norm'] for r in results['results']) / len(results['results']):.2%}")
```

### 6. Using NeMo Checkpoints

```python
from test import QuartzNetTester
from my_utils import AudioProcessor

# Works with .nemo files automatically
processor = AudioProcessor()
tester = QuartzNetTester(
    model_path="models/stt_en_quartznet15x5.nemo",  # NeMo pretrained model
    processor=processor
)

# Transcription works identically
transcript = tester.transcribe("audio.wav")
print(f"NeMo transcription: {transcript}")
```

---

## Architecture Summary

### QuartzNet Model
- **Input**: Mel-spectrogram [batch, 64, time]
- **Output**: CTC logits [batch, 29, time]
- **Vocabulary Size**: 29 (blank + space + apostrophe + a-z)
- **Loss Function**: CTC Loss (Connectionist Temporal Classification)

### Training Configuration
- **Optimizer**: Adam
- **Learning Rate**: 1e-3 (configurable)
- **Batch Processing**: Dynamic padding with collation
- **Device**: Automatic CUDA/CPU detection
- **Logging**: TensorBoard integration

### Inference Pipeline
1. Audio loading → 16kHz mono waveform
2. Feature extraction → 64-bin mel-spectrogram
3. Model forward pass → CTC logits [vocab, time]
4. Greedy CTC decode → Text output

---

## Performance Notes

### Optimization Tips
1. **Use CUDA**: Training/inference is 10-50x faster on GPU
2. **Batch Size**: Larger batches improve GPU utilization
3. **Mixed Precision**: Consider using `torch.cuda.amp` for faster training
4. **DataLoader Workers**: Use `num_workers > 0` for parallel data loading
5. **Pin Memory**: Enable `pin_memory=True` in DataLoader for faster GPU transfer

### Memory Considerations
- Mel-spectrograms: ~64 * time_frames * 4 bytes (float32)
- Model size: ~19M parameters (QuartzNet 15x5)
- Batch size limited by GPU memory (reduce if OOM errors occur)

---

## File References

All PyTorch code extracted to: `pytorch_code/`

### train.py
- **Lines 12-13**: Device initialization and model placement
- **Lines 14**: CTC Loss definition
- **Lines 15-16**: Adam optimizer setup
- **Lines 19-30**: Training loop implementation
- **Lines 36-37**: Checkpoint saving with torch.save()

### test.py
- **Lines 27-57**: Flexible state dict extraction
- **Lines 60-64**: Checkpoint loading with torch.load()
- **Lines 75-100**: Model initialization (PyTorch and NeMo)
- **Lines 102-118**: Transcription with torch.no_grad()
- **Lines 128-165**: Metrics computation and evaluation

### my_utils.py
- **Lines 9-10**: PyTorch and numpy imports
- **Lines 17**: Conditional torchaudio import
- **Lines 82-94**: MelSpectrogram transform initialization
- **Lines 98-114**: Audio loading with torchaudio
- **Lines 117-153**: Mel-spectrogram feature extraction
- **Lines 156-189**: CTC greedy decoding algorithm
- **Lines 200-231**: DataLoader collation function

---

## Additional Resources

### PyTorch Documentation
- [PyTorch CTC Loss](https://pytorch.org/docs/stable/generated/torch.nn.CTCLoss.html)
- [torchaudio Transforms](https://pytorch.org/audio/stable/transforms.html)
- [PyTorch Device Management](https://pytorch.org/docs/stable/notes/cuda.html)

### QuartzNet Architecture
- [NVIDIA QuartzNet Paper](https://arxiv.org/abs/1910.10261)
- [NeMo Toolkit Documentation](https://docs.nvidia.com/deeplearning/nemo/user-guide/docs/en/main/)

### CTC Algorithm
- [Connectionist Temporal Classification](https://distill.pub/2017/ctc/)
- [PyTorch CTC Tutorial](https://pytorch.org/tutorials/intermediate/seq2seq_translation_tutorial.html)

---

**Generated**: December 4, 2025
**PyTorch Code Location**: `pytorch_code/`
**Documentation File**: `pytorch_use.md`
