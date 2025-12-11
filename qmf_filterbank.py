import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.io import wavfile
import os

# Get script directory
script_dir = os.path.dirname(os.path.abspath(__file__))

print("4-CHANNEL QMF FILTER BANK")

# QMF FILTER BANK DESIGN

def design_qmf_filters(N=64):
    # Design prototype low-pass filter
    h0 = signal.firwin(N, 0.25, window='hamming')
    
    # Generate other analysis filters using modulation
    n = np.arange(N)
    
    # High-pass filter (band 1)
    h1 = h0 * np.cos(np.pi * (n - (N-1)/2) * 0.5 + np.pi/4)
    
    # Band-pass filter (band 2)
    h2 = h0 * np.cos(np.pi * (n - (N-1)/2) * 1.0 + np.pi/4)
    
    # Band-pass filter (band 3)
    h3 = h0 * np.cos(np.pi * (n - (N-1)/2) * 1.5 + np.pi/4)
    
    # Synthesis filters (time-reversed versions)
    g0 = h0[::-1]
    g1 = h1[::-1]
    g2 = h2[::-1]
    g3 = h3[::-1]
    
    return (h0, h1, h2, h3), (g0, g1, g2, g3)

def analysis_filterbank(signal_data, analysis_filters, M=4):
    h0, h1, h2, h3 = analysis_filters
    
    # Filter and downsample by M
    y0 = signal.filtfilt(h0, 1, signal_data)[::M]
    y1 = signal.filtfilt(h1, 1, signal_data)[::M]
    y2 = signal.filtfilt(h2, 1, signal_data)[::M]
    y3 = signal.filtfilt(h3, 1, signal_data)[::M]
    
    return y0, y1, y2, y3

def synthesis_filterbank(subbands, synthesis_filters, M=4, original_length=None):
    y0, y1, y2, y3 = subbands
    g0, g1, g2, g3 = synthesis_filters
    
    # Upsample by M (insert M-1 zeros between samples)
    def upsample(x, M):
        upsampled = np.zeros(len(x) * M)
        upsampled[::M] = x
        return upsampled
    
    # Upsample each subband
    u0 = upsample(y0, M)
    u1 = upsample(y1, M)
    u2 = upsample(y2, M)
    u3 = upsample(y3, M)
    
    # Apply synthesis filters
    r0 = signal.filtfilt(g0, 1, u0)
    r1 = signal.filtfilt(g1, 1, u1)
    r2 = signal.filtfilt(g2, 1, u2)
    r3 = signal.filtfilt(g3, 1, u3)
    
    # Sum all bands to reconstruct
    reconstructed = r0 + r1 + r2 + r3
    
    # Trim to original length if specified
    if original_length is not None:
        reconstructed = reconstructed[:original_length]
    
    return reconstructed

# PART A: MALAYALAM SONG - DECOMPOSE AND RECONSTRUCT

print("\nPART A: MALAYALAM SONG PROCESSING")
print("-"*70)

# Load Malayalam song
song_path = os.path.join(script_dir, 'malayalam_song.wav')
if not os.path.exists(song_path):
    print(f"ERROR: '{song_path}' not found!")
    print("Please place 'malayalam_song.wav' in the same folder as this script.")
    exit()

fs_song, song = wavfile.read(song_path)
print(f"Loaded: malayalam_song.wav")
print(f"Sample rate: {fs_song} Hz, Duration: {len(song)/fs_song:.2f} seconds")

# Convert to mono if stereo
if len(song.shape) > 1:
    song = song[:, 0]

# Convert to float
song = song.astype('float64')

# Use only first 10 seconds for processing (to speed up)
max_samples = min(len(song), fs_song * 10)
song = song[:max_samples]

# Design QMF filters
print("\nDesigning 4-channel QMF filter bank")
analysis_filters, synthesis_filters = design_qmf_filters(N=64)

# Decompose into 4 subbands
print("Decomposing song into 4 subbands")
subbands_song = analysis_filterbank(song, analysis_filters, M=4)
y0_song, y1_song, y2_song, y3_song = subbands_song

print(f"  Subband 0 (0 - fs/8): {len(y0_song)} samples")
print(f"  Subband 1 (fs/8 - fs/4): {len(y1_song)} samples")
print(f"  Subband 2 (fs/4 - 3fs/8): {len(y2_song)} samples")
print(f"  Subband 3 (3fs/8 - fs/2): {len(y3_song)} samples")

# Reconstruct
print("Reconstructing song from subbands")
song_reconstructed = synthesis_filterbank(subbands_song, synthesis_filters, M=4, original_length=len(song))

# Save reconstructed song
song_norm = song_reconstructed / np.max(np.abs(song_reconstructed))
song_int16 = np.int16(song_norm * 32767)
output_path = os.path.join(script_dir, 'malayalam_song_reconstructed.wav')
wavfile.write(output_path, fs_song, song_int16)
print(f"Reconstructed song saved: {output_path}")

# Calculate reconstruction error
error_song = np.mean(np.abs(song - song_reconstructed[:len(song)]))
print(f"Reconstruction error: {error_song:.6f}")

# PART B: INSTRUMENTAL MUSIC - EXTRACT 4 TONES

print("PART B: INSTRUMENTAL MUSIC PROCESSING")

# Load instrumental music
inst_path = os.path.join(script_dir, 'instrumental_music.wav')
if not os.path.exists(inst_path):
    print(f"ERROR: '{inst_path}' not found!")
    print("Please place 'instrumental_music.wav' in the same folder as this script.")
    exit()

fs_inst, inst = wavfile.read(inst_path)
print(f"Loaded: instrumental_music.wav")
print(f"Sample rate: {fs_inst} Hz, Duration: {len(inst)/fs_inst:.2f} seconds")

# Convert to mono if stereo
if len(inst.shape) > 1:
    inst = inst[:, 0]

# Convert to float
inst = inst.astype('float64')

# Use only first 10 seconds
max_samples = min(len(inst), fs_inst * 10)
inst = inst[:max_samples]

# Decompose into 4 subbands (representing 4 instrumental tones)
print("\nExtracting 4 instrumental tones using QMF filter bank")
subbands_inst = analysis_filterbank(inst, analysis_filters, M=4)
y0_inst, y1_inst, y2_inst, y3_inst = subbands_inst

# Reconstruct each tone separately by synthesizing one subband at a time
print("Reconstructing individual instrumental tones")

def reconstruct_single_band(subband, band_index, synthesis_filters, M=4, original_length=None):
    # Create zero subbands for all others
    zero_band = np.zeros_like(subband)
    
    if band_index == 0:
        subbands = (subband, zero_band, zero_band, zero_band)
    elif band_index == 1:
        subbands = (zero_band, subband, zero_band, zero_band)
    elif band_index == 2:
        subbands = (zero_band, zero_band, subband, zero_band)
    else:
        subbands = (zero_band, zero_band, zero_band, subband)
    
    return synthesis_filterbank(subbands, synthesis_filters, M, original_length)

tone0 = reconstruct_single_band(y0_inst, 0, synthesis_filters, M=4, original_length=len(inst))
tone1 = reconstruct_single_band(y1_inst, 1, synthesis_filters, M=4, original_length=len(inst))
tone2 = reconstruct_single_band(y2_inst, 2, synthesis_filters, M=4, original_length=len(inst))
tone3 = reconstruct_single_band(y3_inst, 3, synthesis_filters, M=4, original_length=len(inst))

# Save extracted tones
def save_tone(tone_data, filename, sample_rate):
    tone_norm = tone_data / np.max(np.abs(tone_data) + 1e-8)
    tone_int16 = np.int16(tone_norm * 32767)
    filepath = os.path.join(script_dir, filename)
    wavfile.write(filepath, sample_rate, tone_int16)
    return filepath

path0 = save_tone(tone0, 'tone_0_bass.wav', fs_inst)
path1 = save_tone(tone1, 'tone_1_low.wav', fs_inst)
path2 = save_tone(tone2, 'tone_2_mid.wav', fs_inst)
path3 = save_tone(tone3, 'tone_3_high.wav', fs_inst)

print(f"Tone 0 (Bass: 0-{fs_inst//8} Hz) saved: {path0}")
print(f"Tone 1 (Low: {fs_inst//8}-{fs_inst//4} Hz) saved: {path1}")
print(f"Tone 2 (Mid: {fs_inst//4}-{3*fs_inst//8} Hz) saved: {path2}")
print(f"Tone 3 (High: {3*fs_inst//8}-{fs_inst//2} Hz) saved: {path3}")

# PLOTTING

print("\nGenerating plots...")

fig = plt.figure(figsize=(16, 14))

# Time arrays
t_song = np.arange(len(song)) / fs_song
t_inst = np.arange(len(inst)) / fs_inst

# PART A PLOTS - Malayalam Song
# Row 1: Original and Reconstructed Song
ax1 = plt.subplot(4, 2, 1)
ax1.plot(t_song, song, 'b-', linewidth=0.5)
ax1.set_xlabel('Time (s)')
ax1.set_ylabel('Amplitude')
ax1.set_title('Part A: Original Malayalam Song')
ax1.grid(True)
ax1.set_xlim([0, min(3, t_song[-1])])

ax2 = plt.subplot(4, 2, 2)
ax2.plot(t_song, song_reconstructed[:len(song)], 'r-', linewidth=0.5)
ax2.set_xlabel('Time (s)')
ax2.set_ylabel('Amplitude')
ax2.set_title('Part A: Reconstructed Malayalam Song')
ax2.grid(True)
ax2.set_xlim([0, min(3, t_song[-1])])

# Row 2: 4 Subbands of Song
ax3 = plt.subplot(4, 2, 3)
t_sub = np.arange(len(y0_song)) / (fs_song / 4)
ax3.plot(t_sub, y0_song, 'g-', linewidth=0.5)
ax3.set_xlabel('Time (s)')
ax3.set_ylabel('Amplitude')
ax3.set_title(f'Subband 0: 0 - {fs_song//8} Hz')
ax3.grid(True)
ax3.set_xlim([0, min(3, t_sub[-1])])

ax4 = plt.subplot(4, 2, 4)
ax4.plot(t_sub, y1_song, 'm-', linewidth=0.5)
ax4.set_xlabel('Time (s)')
ax4.set_ylabel('Amplitude')
ax4.set_title(f'Subband 1: {fs_song//8} - {fs_song//4} Hz')
ax4.grid(True)
ax4.set_xlim([0, min(3, t_sub[-1])])

ax5 = plt.subplot(4, 2, 5)
ax5.plot(t_sub, y2_song, 'c-', linewidth=0.5)
ax5.set_xlabel('Time (s)')
ax5.set_ylabel('Amplitude')
ax5.set_title(f'Subband 2: {fs_song//4} - {3*fs_song//8} Hz')
ax5.grid(True)
ax5.set_xlim([0, min(3, t_sub[-1])])

ax6 = plt.subplot(4, 2, 6)
ax6.plot(t_sub, y3_song, 'orange', linewidth=0.5)
ax6.set_xlabel('Time (s)')
ax6.set_ylabel('Amplitude')
ax6.set_title(f'Subband 3: {3*fs_song//8} - {fs_song//2} Hz')
ax6.grid(True)
ax6.set_xlim([0, min(3, t_sub[-1])])

# PART B PLOTS - Instrumental Tones
ax7 = plt.subplot(4, 2, 7)
ax7.plot(t_inst, tone0, 'b-', linewidth=0.5)
ax7.set_xlabel('Time (s)')
ax7.set_ylabel('Amplitude')
ax7.set_title(f'Part B: Extracted Tone 0 (Bass: 0-{fs_inst//8} Hz)')
ax7.grid(True)
ax7.set_xlim([0, min(3, t_inst[-1])])

ax8 = plt.subplot(4, 2, 8)
ax8.plot(t_inst, tone1, 'g-', linewidth=0.5)
ax8.set_xlabel('Time (s)')
ax8.set_ylabel('Amplitude')
ax8.set_title(f'Part B: Extracted Tone 1 (Low: {fs_inst//8}-{fs_inst//4} Hz)')
ax8.grid(True)
ax8.set_xlim([0, min(3, t_inst[-1])])

plt.tight_layout()
plt.show()

# Second figure for remaining tones
fig2 = plt.figure(figsize=(16, 6))

ax9 = plt.subplot(1, 2, 1)
ax9.plot(t_inst, tone2, 'm-', linewidth=0.5)
ax9.set_xlabel('Time (s)')
ax9.set_ylabel('Amplitude')
ax9.set_title(f'Part B: Extracted Tone 2 (Mid: {fs_inst//4}-{3*fs_inst//8} Hz)')
ax9.grid(True)
ax9.set_xlim([0, min(3, t_inst[-1])])

ax10 = plt.subplot(1, 2, 2)
ax10.plot(t_inst, tone3, 'r-', linewidth=0.5)
ax10.set_xlabel('Time (s)')
ax10.set_ylabel('Amplitude')
ax10.set_title(f'Part B: Extracted Tone 3 (High: {3*fs_inst//8}-{fs_inst//2} Hz)')
ax10.grid(True)
ax10.set_xlim([0, min(3, t_inst[-1])])

plt.tight_layout()
plt.show()

print("PROCESSING COMPLETE!")
print("="*70)
print("\nOutput files created:")
print("  1. malayalam_song_reconstructed.wav")
print("  2. tone_0_bass.wav")
print("  3. tone_1_low.wav")
print("  4. tone_2_mid.wav")
print("  5. tone_3_high.wav")
print("\nYou can play these files to hear the results!")