from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mne
from scipy import signal
import pywt

PROJECT_ROOT = Path(__file__).resolve().parent
SEARCH_DIRS = [PROJECT_ROOT, PROJECT_ROOT / "data"]
FIGURES_DIR = PROJECT_ROOT / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

def find_file(filename: str) -> Path:
    for folder in SEARCH_DIRS:
        candidate = folder / filename
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Could not find '{filename}'. Place it either next to the script or inside ./data/"
    )

def main():
    edf_path = find_file("eeg14.edf")
    ann_a_path = find_file("annotations_2017_A.csv")
    ann_b_path = find_file("annotations_2017_B.csv")
    ann_c_path = find_file("annotations_2017_C.csv")

    raw = mne.io.read_raw_edf(edf_path, preload=True)
    sfreq = raw.info["sfreq"]

    ann_a = pd.read_csv(ann_a_path, header=None)
    ann_b = pd.read_csv(ann_b_path, header=None)
    ann_c = pd.read_csv(ann_c_path, header=None)

    col_idx = 13
    a = ann_a.iloc[1:, col_idx].fillna(0).astype(int).to_numpy()
    b = ann_b.iloc[1:, col_idx].fillna(0).astype(int).to_numpy()
    c = ann_c.iloc[1:, col_idx].fillna(0).astype(int).to_numpy()

    consensus = ((a + b + c) >= 2).astype(int)

    segments = []
    in_seizure = False
    start = 0
    for i, val in enumerate(consensus):
        if val == 1 and not in_seizure:
            start = i
            in_seizure = True
        elif val == 0 and in_seizure:
            segments.append((start, i - 1))
            in_seizure = False
    if in_seizure:
        segments.append((start, len(consensus) - 1))

    seizure_start, seizure_end = segments[0]
    pre_seconds = 10
    post_seconds = 10
    plot_start = max(0, seizure_start - pre_seconds)
    plot_end = seizure_end + post_seconds

    start_sample = int(plot_start * sfreq)
    end_sample = int(plot_end * sfreq)

    data_window = raw.get_data()[:, start_sample:end_sample]
    times_window = np.arange(start_sample, end_sample) / sfreq

    plt.figure(figsize=(14, 10))
    offset = 0
    step = np.max(np.abs(data_window)) * 2
    for i in range(data_window.shape[0]):
        plt.plot(times_window, data_window[i] + offset, linewidth=0.8)
        plt.text(times_window[0] - 1, offset, raw.ch_names[i], fontsize=8, va="center")
        offset += step
    plt.axvline(seizure_start, linestyle="--", linewidth=1, label="Seizure start")
    plt.axvline(seizure_end, linestyle="--", linewidth=1, label="Seizure end")
    plt.title("EEG Time Trace Around the First Seizure")
    plt.xlabel("Time (s)")
    plt.ylabel("Channels")
    plt.yticks([])
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "01_time_trace_first_seizure.png", bbox_inches="tight")
    plt.close()

    all_data = raw.get_data()
    avg_signal = np.mean(all_data, axis=0)
    time = np.arange(len(avg_signal)) / sfreq

    plt.figure(figsize=(14, 4))
    plt.plot(time[start_sample:end_sample], avg_signal[start_sample:end_sample], linewidth=1)
    plt.axvline(seizure_start, linestyle="--", linewidth=1, label="Seizure start")
    plt.axvline(seizure_end, linestyle="--", linewidth=1, label="Seizure end")
    plt.title("Averaged EEG Signal Around the First Seizure")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "02_averaged_signal_first_seizure.png", bbox_inches="tight")
    plt.close()

    filtered_signal = mne.filter.filter_data(
        avg_signal,
        sfreq=sfreq,
        l_freq=None,
        h_freq=60,
        verbose=False
    )

    plt.figure(figsize=(14, 4))
    plt.plot(time[start_sample:end_sample], avg_signal[start_sample:end_sample], linewidth=1, label="Original averaged signal")
    plt.axvline(seizure_start, linestyle="--", linewidth=1, label="Seizure start")
    plt.axvline(seizure_end, linestyle="--", linewidth=1, label="Seizure end")
    plt.title("Original Averaged EEG Signal Around the First Seizure")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "03_original_averaged_signal.png", bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(14, 4))
    plt.plot(time[start_sample:end_sample], filtered_signal[start_sample:end_sample], linewidth=1, label="Filtered averaged signal (0-60 Hz)")
    plt.axvline(seizure_start, linestyle="--", linewidth=1, label="Seizure start")
    plt.axvline(seizure_end, linestyle="--", linewidth=1, label="Seizure end")
    plt.title("Filtered Averaged EEG Signal Around the First Seizure")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "04_filtered_averaged_signal.png", bbox_inches="tight")
    plt.close()

    frequencies, times_spec, Sxx = signal.spectrogram(
        filtered_signal,
        fs=sfreq,
        nperseg=256,
        noverlap=128
    )

    plt.figure(figsize=(14, 5))
    plt.pcolormesh(
        times_spec,
        frequencies,
        10 * np.log10(Sxx + 1e-12),
        shading="gouraud"
    )
    plt.ylim(0, 60)
    plt.title("Spectrogram of the Filtered Averaged EEG Signal")
    plt.xlabel("Time (s)")
    plt.ylabel("Frequency (Hz)")
    plt.colorbar(label="Power (dB)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "05_spectrogram.png", bbox_inches="tight")
    plt.close()

    scales = np.arange(1, 128)
    coefficients, freqs = pywt.cwt(
        filtered_signal,
        scales,
        "morl",
        sampling_period=1 / sfreq
    )

    plt.figure(figsize=(14, 5))
    plt.imshow(
        np.abs(coefficients),
        extent=[0, len(filtered_signal) / sfreq, freqs[-1], freqs[0]],
        aspect="auto"
    )
    plt.ylim(0, 60)
    plt.title("Wavelet Scalogram of the Filtered Averaged EEG Signal")
    plt.xlabel("Time (s)")
    plt.ylabel("Frequency (Hz)")
    plt.colorbar(label="Magnitude")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "06_scalogram.png", bbox_inches="tight")
    plt.close()

    print("Analysis completed successfully.")
    print("Detected seizure segments:")
    for idx, (s, e) in enumerate(segments, 1):
        print(f"Seizure {idx}: start = {s}s, end = {e}s, duration = {e - s + 1}s")
    print("Figures saved in:", FIGURES_DIR)

if __name__ == "__main__":
    main()
