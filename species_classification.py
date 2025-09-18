import sys
import pathlib
from fastai.learner import load_learner
import numpy as np
import librosa

# Patch to fix PosixPath issue on Windows
if sys.platform == 'win32':
    pathlib.PosixPath = pathlib.WindowsPath

# Usage: python species_classification.py <path_to_wav_file>
if len(sys.argv) != 2:
    print('Usage: python species_classification.py <path_to_wav_file>')
    sys.exit(1)

wav_path = sys.argv[1]

# Load the model
model = load_learner('classify-fish-sounds/model.pkl')

# Mapping from class index to fish species description
species_mapping = {
    0: 'Background noise (no fish vocalizations)',
    1: 'Black grouper 1',
    2: 'Black grouper 2',
    3: 'Black grouper grunt',
    4: 'Black grouper spawning rush',
    5: 'Black grouper chorus < 50% of file',
    6: 'Black grouper chorus > 50% of file',
    8: 'Unidentified sound type',
    9: 'Red grouper 1',
    10: 'Red grouper 2',
    17: 'Red hind 1',
    18: 'Red hind 2',
    19: 'Red hind 3',
    25: 'Goliath grouper 1',
    27: 'Multi-phase goliath grouper',
    28: 'Sea trout chorus',
    29: 'Silver perch call'
}

# Load audio file
y, sr = librosa.load(wav_path, sr=None)
# Extract features (example: MFCCs)
mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
features = np.mean(mfcc.T, axis=0)

# Predict
prediction = model.predict(features)
predicted_index = prediction[1]
species_code = model.dls.vocab[predicted_index]
species_name = species_mapping.get(species_code, 'Unknown')

print(f'Predicted species: {species_name}')
print(f'Predicted class index: {predicted_index}')
print(f'Probabilities: {prediction[2]}')
