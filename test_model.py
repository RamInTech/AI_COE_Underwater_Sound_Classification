import sys
import numpy as np
import librosa

# Usage: python test_model.py <path_to_wav_file>
if len(sys.argv) != 2:
    print('Usage: python test_model.py <path_to_wav_file>')
    sys.exit(1)

wav_path = sys.argv[1]

# Mapping from frequency ranges to marine animal types
animal_mapping = [
    ('Blue whale', 15, 40),
    ('Bowhead whale', 25, 900),
    ('Black drum', 123, 143),  # ±10 around 133
    ('Grey whale', 20, 200),
    ('Clown fish', 230, 250),  # ±10 around 240
    ('Common dolphin', 200, 24000),
    ('Dall\'s porpoise', 117000, 160000),
    ('Arctic char', 123, 143),  # ±10 around 133
    ('Bearded seal', 20, 11000),
    ('Ribbon seal', 200, 5000),
    ('Sea urchin (Kina)', 36, 56),  # ±10 around 46
    ('Mantis shrimp', 123, 143),  # ±10 around 133
    ('Snapping shrimp', 230, 250),  # ±10 around 240
    ('Spiny lobster', 183, 203),  # ±10 around 193
]

def classify_animal(peak_freq):
    for animal, min_freq, max_freq in animal_mapping:
        if min_freq <= peak_freq <= max_freq:
            return animal
    return 'Unknown'

# Load audio file
y, sr = librosa.load(wav_path, sr=None)
# Compute FFT to find dominant frequency
fft = np.fft.fft(y)
freqs = np.fft.fftfreq(len(y), 1/sr)
magnitude = np.abs(fft)
peak_freq = abs(freqs[np.argmax(magnitude)])
# Classify based on dominant frequency
predicted_animal = classify_animal(peak_freq)

print(f'Predicted marine animal: {predicted_animal}')
print(f'Dominant frequency: {peak_freq:.2f} Hz')
