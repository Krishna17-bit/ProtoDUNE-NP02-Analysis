from hdf5libs import HDF5RawDataFile
import daqdataformats
import fddetdataformats
from rawdatautils.unpack.wibeth import np_array_adc
from detchannelmaps import make_tpc_map
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

filename = "/unix/dune/asztuc/data/np02vd_raw_run045097_0013_df-s02-d0_dw_0_20260818T105142.hdf5.copied"

f = HDF5RawDataFile(filename)
cmap = make_tpc_map("PD2VDTPCChannelMap")
records = f.get_all_record_ids()

record_id = records[0]
paths = f.get_fragment_dataset_paths(record_id)
wib_paths = [p for p in paths if "WIBEth" in p]

print("Trigger record:", record_id)

# Decode and map all channels

waveforms = {}

for path in wib_paths:
    frag = f.get_frag(path)
    h = fddetdataformats.WIBEthFrame(
        frag.get_data()
    ).get_daqheader()

    adc = np_array_adc(frag).astype(float)

    for ch in range(64):
        offline = cmap.get_offline_channel_from_det_crate_slot_stream_chan(
            h.det_id, h.crate_id, h.slot_id, h.stream_id, ch
        )

        assert offline not in waveforms
        waveforms[offline] = adc[:, ch]

channels = np.array(sorted(waveforms))
assert len(channels) == 6144

planes = np.array([
    cmap.get_plane_from_offline_channel(int(ch))
    for ch in channels
])

rms = np.array([
    np.std(waveforms[ch]) for ch in channels
])

pedestal = np.array([
    np.mean(waveforms[ch]) for ch in channels
])

adc_range = np.array([
    np.ptp(waveforms[ch]) for ch in channels
])

print("Channels analysed:", len(channels))

# Investigation 1: Dead and low-RMS channel candidates

constant = adc_range == 0
near_zero = (rms < 1) & ~constant

low_limits = np.where(planes == 2, 20, 12)
low_rms = rms < low_limits
high_rms = rms > 100

print("\nCHANNEL QUALITY SUMMARY")
print("Constant-output channels:", np.sum(constant))
print("Nonconstant channels with RMS below 1 ADC:", np.sum(near_zero))
print("Channels failing DQM low-RMS check:", np.sum(low_rms))
print("Channels failing DQM high-RMS check:", np.sum(high_rms))

for plane in (0, 1, 2):
    mask = planes == plane

    print(f"\nPlane {plane}")
    print("Total channels:", np.sum(mask))
    print("Median RMS:", np.median(rms[mask]))
    print("Constant channels:", np.sum(mask & constant))
    print("Near-zero RMS channels:", np.sum(mask & near_zero))
    print("Low-RMS channels:", np.sum(mask & low_rms))
    print("High-RMS channels:", np.sum(mask & high_rms))

# List constant and near-zero RMS channels

print("\nCONSTANT AND NEAR-ZERO RMS CHANNELS")

for i in np.where(constant | near_zero)[0]:
    print(
        f"Channel {channels[i]}, "
        f"Plane {planes[i]}, "
        f"RMS={rms[i]:.4f}, "
        f"Pedestal={pedestal[i]:.2f}, "
        f"ADC range={adc_range[i]:.0f}"
    )

# Investigation 2: RMS scatter plot coloured by plane

fig, ax = plt.subplots(figsize=(14, 6))

for plane in (0, 1, 2):
    mask = planes == plane

    ax.scatter(
        channels[mask],
        rms[mask],
        s=5,
        label=f"Plane {plane}"
    )

ax.axhline(100, color="black", linestyle="--",
           label="High-RMS threshold")

ax.set_xlabel("Offline channel number")
ax.set_ylabel("RMS (ADC counts)")
ax.set_title(
    "Channel RMS by Readout Plane: Run 045097, Trigger 2232"
)
ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()
fig.savefig("additional_rms_by_plane.png", dpi=300)
plt.close(fig)

# Investigation 3: RMS distributions for each plane

fig, axes = plt.subplots(
    1, 3, figsize=(16, 5), sharey=True
)

bins = np.linspace(0, 100, 101)

for plane, ax in enumerate(axes):
    mask = planes == plane
    threshold = 20 if plane == 2 else 12

    ax.hist(
        rms[mask],
        bins=bins,
        edgecolor="black",
        linewidth=0.3
    )

    ax.axvline(
        threshold,
        color="red",
        linestyle="--",
        label=f"DQM threshold: {threshold} ADC"
    )

    ax.set_title(f"Plane {plane}")
    ax.set_xlabel("RMS (ADC counts)")
    ax.set_ylabel("Number of channels")
    ax.legend()
    ax.grid(alpha=0.3)

fig.suptitle(
    "RMS Distributions by Readout Plane: Run 045097, Trigger 2232"
)

fig.tight_layout()
fig.savefig("additional_rms_histograms.png", dpi=300)
plt.close(fig)

# Save channel quality measurements

np.savetxt(
    "additional_channel_quality.csv",
    np.column_stack([
        channels, planes, pedestal, rms, adc_range,
        constant, near_zero, low_rms, high_rms
    ]),
    delimiter=",",
    fmt=["%d", "%d", "%.6f", "%.6f", "%d",
         "%d", "%d", "%d", "%d"],
    header="Channel,Plane,Pedestal,RMS,ADC_Range,"
           "Constant,Near_Zero,Low_RMS,High_RMS",
    comments=""
)

print("\nSaved additional_rms_by_plane.png")
print("Saved additional_rms_histograms.png")
print("Saved additional_channel_quality.csv")
print("Additional analysis completed.")
# Investigation 4: Persistent dead-channel candidates across all records

n_records = len(records)

rms_history = np.zeros((len(channels), n_records))
range_history = np.zeros((len(channels), n_records))

channel_index = {
    int(ch): i for i, ch in enumerate(channels)
}

for j, rid in enumerate(records):

    seen = set()

    paths = f.get_fragment_dataset_paths(rid)
    wib_paths = [p for p in paths if "WIBEth" in p]

    for path in wib_paths:

        frag = f.get_frag(path)

        h = fddetdataformats.WIBEthFrame(
            frag.get_data()
        ).get_daqheader()

        adc = np_array_adc(frag).astype(float)

        fragment_rms = np.std(adc, axis=0)
        fragment_range = np.ptp(adc, axis=0)

        for ch in range(64):

            offline = cmap.get_offline_channel_from_det_crate_slot_stream_chan(
                h.det_id, h.crate_id,
                h.slot_id, h.stream_id, ch
            )

            assert offline not in seen
            seen.add(offline)

            i = channel_index[offline]

            rms_history[i, j] = fragment_rms[ch]
            range_history[i, j] = fragment_range[ch]

    assert len(seen) == len(channels)

    print(f"Trigger {rid[0]} analysed")

# Count failures across records

low_counts = np.sum(
    rms_history < low_limits[:, None], axis=1
)

constant_counts = np.sum(
    range_history == 0, axis=1
)

near_zero_counts = np.sum(
    rms_history < 1, axis=1
)

persistent_low = low_counts == n_records
persistent_constant = constant_counts == n_records
persistent_near_zero = near_zero_counts == n_records

median_rms = np.median(rms_history, axis=1)
maximum_rms = np.max(rms_history, axis=1)

print("\nPERSISTENT CHANNEL QUALITY SUMMARY")
print("Records analysed:", n_records)
print("Channels analysed:", len(channels))

print("Constant in any record:",
      np.sum(constant_counts > 0))

print("Constant in all records:",
      np.sum(persistent_constant))

print("RMS below 1 ADC in any record:",
      np.sum(near_zero_counts > 0))

print("RMS below 1 ADC in all records:",
      np.sum(persistent_near_zero))

print("Low RMS in all records:",
      np.sum(persistent_low))

for plane in (0, 1, 2):

    mask = planes == plane

    print(f"\nPlane {plane}")
    print("Persistent low-RMS channels:",
          np.sum(mask & persistent_low))

# Identify the ten quietest channels

print("\nTEN QUIETEST CHANNELS")

for i in np.argsort(median_rms)[:10]:

    print(
        f"Channel {channels[i]}, "
        f"Plane {planes[i]}, "
        f"Median RMS={median_rms[i]:.3f}, "
        f"Maximum RMS={maximum_rms[i]:.3f}, "
        f"Low-RMS records={low_counts[i]}/{n_records}"
    )

# Plot persistence of low-RMS failures

fig, ax = plt.subplots(figsize=(14, 6))

for plane in (0, 1, 2):

    mask = planes == plane

    ax.scatter(
        channels[mask],
        low_counts[mask],
        s=5,
        label=f"Plane {plane}"
    )

ax.axhline(
    n_records,
    color="black",
    linestyle="--",
    label="Persistent low RMS"
)

ax.set_xlabel("Offline channel number")
ax.set_ylabel("Number of records below DQM RMS threshold")
ax.set_title(
    "Persistence of Low-RMS Channels: Run 045097"
)

ax.set_yticks(np.arange(n_records + 1))
ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()
fig.savefig(
    "additional_low_rms_persistence.png", dpi=300
)
plt.close(fig)

# Save persistent channel measurements

np.savetxt(
    "additional_channel_persistence.csv",
    np.column_stack([
        channels,
        planes,
        median_rms,
        maximum_rms,
        low_counts,
        constant_counts,
        near_zero_counts,
        persistent_low
    ]),
    delimiter=",",
    fmt=["%d", "%d", "%.6f", "%.6f",
         "%d", "%d", "%d", "%d"],
    header="Channel,Plane,Median_RMS,Maximum_RMS,"
           "Low_RMS_Records,Constant_Records,"
           "Near_Zero_Records,Persistent_Low_RMS",
    comments=""
)

print("\nSaved additional_low_rms_persistence.png")
print("Saved additional_channel_persistence.csv")
print("Persistent channel investigation completed.")
# Investigation 5: Detailed study of the ten quietest channels

import os
from pathlib import Path

quietest = channels[np.argsort(median_rms)[:10]]
sample_us = 0.512

# Load the official channel mapping table

mapbase = next(
    p for p in os.environ["CMAKE_PREFIX_PATH"].split(":")
    if "/detchannelmaps-" in p
)

mapfile = (
    Path(mapbase) / "share/config/pd2vd/"
    "PD2VDTPCChannelMap_v2.txt"
)

mapping = np.loadtxt(mapfile, dtype=int)

hardware = {
    int(row[0]): row for row in mapping
}

print("\nHARDWARE MAPPING OF QUIETEST CHANNELS")

for ch in quietest:

    row = hardware[int(ch)]
    i = channel_index[int(ch)]

    print(
        f"Channel {ch}: "
        f"CRP={row[2]}, Plane={row[7]}, "
        f"Crate={row[3]}, Slot={row[4]}, "
        f"Stream={row[5]}, FEMB={row[9]}, "
        f"ASIC={row[10]}, ASIC channel={row[11]}, "
        f"Median RMS={median_rms[i]:.3f}, "
        f"Pedestal={pedestal[i]:.2f}"
    )

# Compare quiet channels with nearby offline channels

for ch in quietest:

    ch = int(ch)
    row = hardware[ch]

    neighbours = [
        c for c in range(ch - 2, ch + 3)
        if c in waveforms
        and hardware[c][2] == row[2]
        and hardware[c][7] == row[7]
    ]

    fig, axes = plt.subplots(
        len(neighbours), 1,
        figsize=(14, 10),
        sharex=True,
        sharey=True
    )

    axes = np.atleast_1d(axes)

    for ax, c in zip(axes, neighbours):

        wf = waveforms[c]
        signal = wf - np.median(wf)
        time = np.arange(len(wf)) * sample_us

        ax.plot(
            time, signal,
            color="red" if c == ch else "steelblue",
            linewidth=0.6
        )

        ax.set_title(
            f"Channel {c}: RMS={np.std(wf):.2f} ADC, "
            f"Pedestal={np.mean(wf):.2f} ADC"
        )

        ax.set_ylabel("ADC counts")
        ax.grid(alpha=0.3)

    axes[-1].set_xlabel("Time (µs)")

    fig.suptitle(
        f"Quiet Channel {ch} and Nearby Channels: "
        "Run 045097, Trigger 2232"
    )

    fig.tight_layout()

    name = f"additional_quiet_channel_{ch}_comparison.png"
    fig.savefig(name, dpi=300)
    plt.close(fig)

    print("Saved", name)

# Investigate persistent low RMS by hardware group

from collections import defaultdict

femb_groups = defaultdict(list)
asic_groups = defaultdict(list)

for ch in channels:

    row = hardware[int(ch)]
    i = channel_index[int(ch)]

    femb_key = (
        row[2], row[3], row[4], row[9]
    )

    asic_key = femb_key + (row[10],)

    femb_groups[femb_key].append(i)
    asic_groups[asic_key].append(i)

print("\nFEMB GROUPS WITH HIGHEST LOW-RMS FRACTION")

femb_results = []

for key, indices in femb_groups.items():

    count = np.sum(persistent_low[indices])
    total = len(indices)

    femb_results.append(
        (count / total, count, total, key)
    )

for fraction, count, total, key in sorted(
    femb_results, reverse=True
)[:10]:

    print(
        f"CRP={key[0]}, Crate={key[1]}, "
        f"Slot={key[2]}, FEMB={key[3]}: "
        f"{count}/{total} persistent low RMS "
        f"({100*fraction:.1f}%)"
    )

print("\nASIC GROUPS WITH HIGHEST LOW-RMS FRACTION")

asic_results = []

for key, indices in asic_groups.items():

    count = np.sum(persistent_low[indices])
    total = len(indices)

    asic_results.append(
        (count / total, count, total, key)
    )

for fraction, count, total, key in sorted(
    asic_results, reverse=True
)[:10]:

    print(
        f"CRP={key[0]}, Crate={key[1]}, "
        f"Slot={key[2]}, FEMB={key[3]}, ASIC={key[4]}: "
        f"{count}/{total} persistent low RMS "
        f"({100*fraction:.1f}%)"
    )

print("\nQuiet-channel investigation completed.")
# Investigation 6: Baseline noise and high-RMS channels

mad_noise = np.array([
    1.4826 * np.median(
        np.abs(waveforms[ch] - np.median(waveforms[ch]))
    )
    for ch in channels
])

rms_ratio = rms / np.maximum(mad_noise, 1e-9)

print("\nBASELINE NOISE SUMMARY")

for plane in (0, 1, 2):

    mask = planes == plane

    print(f"\nPlane {plane}")
    print(f"Median RMS: {np.median(rms[mask]):.2f} ADC")
    print(f"Median MAD noise: {np.median(mad_noise[mask]):.2f} ADC")

# Compare conventional RMS and robust noise

fig, axes = plt.subplots(
    1, 3, figsize=(17, 5),
    sharex=True, sharey=True
)

limit = 1.1 * max(np.max(rms), np.max(mad_noise))

for plane, ax in enumerate(axes):

    mask = planes == plane

    ax.scatter(
        rms[mask],
        mad_noise[mask],
        s=6, alpha=0.6
    )

    ax.scatter(
        rms[mask & high_rms],
        mad_noise[mask & high_rms],
        color="red", s=25,
        label="High-RMS channels"
    )

    ax.plot(
        [0, limit], [0, limit],
        "k--", label="RMS = MAD noise"
    )

    ax.set_title(f"Plane {plane}")
    ax.set_xlabel("Conventional RMS (ADC)")
    ax.set_ylabel("Robust noise estimate (ADC)")
    ax.legend()
    ax.grid(alpha=0.3)

fig.suptitle(
    "Conventional RMS and Robust Noise Comparison: "
    "Run 045097, Trigger 2232"
)

fig.tight_layout()
fig.savefig("additional_rms_mad_comparison.png", dpi=300)
plt.close(fig)

# Robust noise versus offline channel

fig, ax = plt.subplots(figsize=(15, 6))

for plane in (0, 1, 2):

    mask = planes == plane

    ax.scatter(
        channels[mask],
        mad_noise[mask],
        s=5, label=f"Plane {plane}"
    )

ax.set_xlabel("Offline channel number")
ax.set_ylabel("Robust noise estimate (ADC)")
ax.set_title(
    "Robust Channel Noise by Readout Plane: "
    "Run 045097, Trigger 2232"
)
ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()
fig.savefig("additional_robust_noise.png", dpi=300)
plt.close(fig)

# Investigation 7: Waveforms and frequency spectra

print("\nHIGH-RMS CHANNEL INVESTIGATION")

for i in np.where(high_rms)[0]:

    ch = int(channels[i])
    wf = waveforms[ch]
    signal = wf - np.median(wf)

    time = np.arange(len(wf)) * sample_us

    # Windowed frequency spectrum

    window = np.hanning(len(signal))

    fft = np.fft.rfft(
        (signal - np.mean(signal)) * window
    )

    freq = np.fft.rfftfreq(
        len(signal),
        d=sample_us * 1e-6
    ) / 1000

    amplitude = 2 * np.abs(fft) / np.sum(window)

    peak_index = np.argmax(amplitude[1:]) + 1
    peak_frequency = freq[peak_index]

    print(
        f"Channel {ch}, Plane {planes[i]}, "
        f"RMS={rms[i]:.2f}, "
        f"MAD noise={mad_noise[i]:.2f}, "
        f"Ratio={rms_ratio[i]:.2f}, "
        f"Peak frequency={peak_frequency:.2f} kHz"
    )

    fig, axes = plt.subplots(
        2, 1, figsize=(14, 8)
    )

    axes[0].plot(
        time, signal,
        linewidth=0.6
    )

    axes[0].set_xlabel("Time (µs)")
    axes[0].set_ylabel("Median-subtracted ADC")
    axes[0].set_title(
        f"Waveform: RMS={rms[i]:.2f} ADC, "
        f"MAD noise={mad_noise[i]:.2f} ADC"
    )

    axes[0].grid(alpha=0.3)

    axes[1].plot(
        freq[1:], amplitude[1:],
        linewidth=0.7
    )

    axes[1].set_xlabel("Frequency (kHz)")
    axes[1].set_ylabel("FFT amplitude (ADC)")
    axes[1].set_title(
        f"Frequency Spectrum: "
        f"Strongest non-DC bin={peak_frequency:.2f} kHz"
    )

    axes[1].grid(alpha=0.3)

    fig.suptitle(
        f"High-RMS Channel {ch}: "
        "Run 045097, Trigger 2232"
    )

    fig.tight_layout()

    name = f"additional_high_rms_channel_{ch}.png"
    fig.savefig(name, dpi=300)
    plt.close(fig)

    print("Saved", name)

# Save noise measurements

np.savetxt(
    "additional_noise_measurements.csv",
    np.column_stack([
        channels, planes, rms,
        mad_noise, rms_ratio, high_rms
    ]),
    delimiter=",",
    fmt=["%d", "%d", "%.6f",
         "%.6f", "%.6f", "%d"],
    header="Channel,Plane,RMS,MAD_Noise,RMS_MAD_Ratio,High_RMS",
    comments=""
)

print("\nSaved additional_rms_mad_comparison.png")
print("Saved additional_robust_noise.png")
print("Saved additional_noise_measurements.csv")
print("High-RMS and frequency investigation completed.")



# Investigation 8: Signal occupancy and persistent low-RMS channels

print("\nSIGNAL OCCUPANCY INVESTIGATION")

occupancy = np.zeros((len(channels), n_records), dtype=bool)
pulse_counts = np.zeros((len(channels), n_records), dtype=int)
constant_history = np.zeros((len(channels), n_records), dtype=bool)

sat_low = np.zeros((len(channels), n_records), dtype=np.int64)
sat_high = np.zeros((len(channels), n_records), dtype=np.int64)

total_samples = np.zeros(len(channels), dtype=np.int64)

for j, rid in enumerate(records):

    seen = set()

    paths = f.get_fragment_dataset_paths(rid)
    wib_paths = [p for p in paths if "WIBEth" in p]

    for path in wib_paths:

        frag = f.get_frag(path)

        h = fddetdataformats.WIBEthFrame(
            frag.get_data()
        ).get_daqheader()

        adc = np_array_adc(frag).astype(float)

        baseline = np.median(adc, axis=0)
        signal = adc - baseline

        noise = 1.4826 * np.median(
            np.abs(signal), axis=0
        )

        # Require at least 5 times MAD noise and 20 ADC.
        # Accept positive or negative excursions.
        # Require at least three consecutive samples.

        threshold = np.maximum(5 * noise, 20)

        for k in range(64):

            offline = cmap.get_offline_channel_from_det_crate_slot_stream_chan(
                h.det_id, h.crate_id,
                h.slot_id, h.stream_id, k
            )

            assert offline not in seen
            seen.add(offline)

            i = channel_index[offline]

            wf = adc[:, k]
            sig = signal[:, k]

            constant_history[i, j] = np.ptp(wf) == 0

            sat_low[i, j] = np.sum(wf == 0)
            sat_high[i, j] = np.sum(wf == 16383)

            total_samples[i] += len(wf)

            count = 0

            for polarity in (1, -1):

                above = polarity * sig >= threshold[k]

                edges = np.diff(
                    np.r_[False, above, False].astype(int)
                )

                starts = np.where(edges == 1)[0]
                ends = np.where(edges == -1)[0]

                count += np.sum((ends - starts) >= 3)

            pulse_counts[i, j] = count
            occupancy[i, j] = count > 0

    assert seen == set(channels)

    print(f"Occupancy: trigger {rid[0]} analysed")


# Occupancy summaries

active_records = np.sum(occupancy, axis=1)
occupancy_fraction = active_records / n_records

total_pulses = np.sum(pulse_counts, axis=1)

always_constant = np.all(constant_history, axis=1)
never_active = active_records == 0

quiet_active = persistent_low & ~never_active
quiet_inactive = persistent_low & never_active

print("\nPERSISTENT LOW-RMS CHANNEL RESPONSE")

print("Persistent low-RMS channels:",
      np.sum(persistent_low))

print("Constant in all records:",
      np.sum(persistent_low & always_constant))

print("With detectable excursions:",
      np.sum(quiet_active))

print("Without detectable excursions:",
      np.sum(quiet_inactive))

print("With detectable excursions in every record:",
      np.sum(persistent_low & (active_records == n_records)))

print("Median occupancy of persistent low-RMS channels (%):",
      round(100 * np.median(
          occupancy_fraction[persistent_low]), 2))

print("Median occupancy of other channels (%):",
      round(100 * np.median(
          occupancy_fraction[~persistent_low]), 2))


# CRP and plane occupancy summary

crps = np.array([
    cmap.get_element_name_from_offline_channel(int(ch))
    for ch in channels
])

print("\nOCCUPANCY BY CRP AND PLANE")

print(f"{'CRP':<6} {'Plane':>5} {'Low RMS':>9} "
      f"{'Active':>9} {'Inactive':>9} "
      f"{'Constant':>9} {'Median occ %':>13}")

for crp in ("CRP4", "CRP5"):

    for plane in (0, 1, 2):

        mask = (
            (crps == crp)
            & (planes == plane)
            & persistent_low
        )

        median_occ = (
            100 * np.median(occupancy_fraction[mask])
            if np.any(mask) else np.nan
        )

        print(
            f"{crp:<6} {plane:>5} "
            f"{np.sum(mask):>9} "
            f"{np.sum(mask & ~never_active):>9} "
            f"{np.sum(mask & never_active):>9} "
            f"{np.sum(mask & always_constant):>9} "
            f"{median_occ:>13.2f}"
        )


# Investigation 9: Nearby offline-channel response

neighbour_results = []

for i in np.where(persistent_low)[0]:

    ch = int(channels[i])

    neighbours = [
        channel_index[c]
        for c in range(ch - 2, ch + 3)
        if c != ch
        and c in channel_index
        and planes[channel_index[c]] == planes[i]
        and crps[channel_index[c]] == crps[i]
        and not persistent_low[channel_index[c]]
    ]

    neighbour_occ = (
        np.median(occupancy_fraction[neighbours])
        if neighbours else np.nan
    )

    neighbour_results.append([
        ch,
        crps[i],
        planes[i],
        median_rms[i],
        active_records[i],
        occupancy_fraction[i],
        len(neighbours),
        neighbour_occ,
        int(always_constant[i])
    ])

print("\nNEARBY CHANNEL RESPONSE")

print("Persistent low-RMS channels with no detected excursions "
      "but active nearby channels:",
      sum(
          row[4] == 0
          and np.isfinite(row[7])
          and row[7] > 0
          for row in neighbour_results
      ))

np.savetxt(
    "additional_quiet_channel_occupancy.csv",
    np.array(neighbour_results, dtype=object),
    delimiter=",",
    fmt="%s",
    header=(
        "Channel,CRP,Plane,Median_RMS,"
        "Active_Records,Occupancy_Fraction,"
        "Number_of_Neighbours,Neighbour_Median_Occupancy,"
        "Always_Constant"
    ),
    comments=""
)


# Investigation 10: Hardware clustering

import csv

with open("additional_hardware_occupancy.csv", "w") as out:

    writer = csv.writer(out)

    writer.writerow([
        "Group_Type", "Hardware_ID", "Channels",
        "Persistent_Low_RMS", "Low_RMS_Percent",
        "Quiet_With_Excursions",
        "Quiet_Without_Excursions",
        "Always_Constant"
    ])

    for label, groups in (
        ("FEMB", femb_groups),
        ("ASIC", asic_groups)
    ):

        results = []

        for key, indices in groups.items():

            idx = np.array(indices, dtype=int)

            count = np.sum(persistent_low[idx])
            fraction = count / len(idx)

            active = np.sum(quiet_active[idx])
            inactive = np.sum(quiet_inactive[idx])
            constant = np.sum(always_constant[idx])

            writer.writerow([
                label, str(key), len(idx),
                count, 100 * fraction,
                active, inactive, constant
            ])

            results.append((
                fraction, count, len(idx),
                key, active, inactive
            ))

        print(f"\n{label} GROUPS WITH HIGHEST LOW-RMS FRACTION")

        for fraction, count, total, key, active, inactive in sorted(
            results, reverse=True
        )[:10]:

            print(
                f"{key}: {count}/{total} low RMS "
                f"({100*fraction:.1f}%), "
                f"active={active}, inactive={inactive}"
            )


# Investigation 11: ADC saturation

total_sat_low = np.sum(sat_low, axis=1)
total_sat_high = np.sum(sat_high, axis=1)

total_sat = total_sat_low + total_sat_high

sat_fraction = total_sat / total_samples

print("\nSATURATED CHANNEL INVESTIGATION")

print(f"{'Channel':>8} {'CRP':>6} {'Plane':>5} "
      f"{'ADC=0':>10} {'ADC=16383':>10} "
      f"{'Records':>8} {'Sat %':>10}")

with open("additional_saturated_channels.csv", "w") as out:

    writer = csv.writer(out)

    writer.writerow([
        "Channel", "CRP", "Plane",
        "ADC_Zero_Samples", "ADC_Max_Samples",
        "Saturated_Records", "Saturation_Percent",
        "Median_RMS", "Median_Pedestal_First_Record"
    ])

    for i in np.where(total_sat > 0)[0]:

        affected_records = np.sum(
            (sat_low[i] + sat_high[i]) > 0
        )

        print(
            f"{channels[i]:>8} {crps[i]:>6} "
            f"{planes[i]:>5} "
            f"{total_sat_low[i]:>10} "
            f"{total_sat_high[i]:>10} "
            f"{affected_records:>8} "
            f"{100*sat_fraction[i]:>10.5f}"
        )

        writer.writerow([
            channels[i], crps[i], planes[i],
            total_sat_low[i], total_sat_high[i],
            affected_records, 100 * sat_fraction[i],
            median_rms[i],
            np.median(waveforms[channels[i]])
        ])

print("Total saturated samples:", np.sum(total_sat))

print("Total ADC samples:", np.sum(total_samples))

print("Channels exhibiting saturation:",
      np.sum(total_sat > 0))


# Save all-channel occupancy measurements

with open("additional_signal_occupancy.csv", "w") as out:

    writer = csv.writer(out)

    writer.writerow([
        "Channel", "CRP", "Plane",
        "Median_RMS", "Persistent_Low_RMS",
        "Active_Records", "Occupancy_Percent",
        "Detected_Excursions",
        "Always_Constant", "Saturation_Percent"
    ])

    for i, ch in enumerate(channels):

        writer.writerow([
            ch, crps[i], planes[i],
            median_rms[i],
            int(persistent_low[i]),
            active_records[i],
            100 * occupancy_fraction[i],
            total_pulses[i],
            int(always_constant[i]),
            100 * sat_fraction[i]
        ])

print("\nSaved additional_signal_occupancy.csv")
print("Saved additional_quiet_channel_occupancy.csv")
print("Saved additional_hardware_occupancy.csv")
print("Saved additional_saturated_channels.csv")

print("Extended channel investigation completed.")



# Investigation 12: Coherent noise removal and signal preservation

print("\nCOHERENT NOISE AND SIGNAL PRESERVATION")

before_rms = np.full((len(channels), n_records), np.nan)
after_rms = np.full_like(before_rms, np.nan)

before_mad = np.full_like(before_rms, np.nan)
after_mad = np.full_like(before_rms, np.nan)

snr_before = np.full_like(before_rms, np.nan)
snr_after = np.full_like(before_rms, np.nan)

amplitude_ratio = np.full_like(before_rms, np.nan)
area_ratio = np.full_like(before_rms, np.nan)

persistent_high = np.all(rms_history > 100, axis=1)

frequency_results = []
coherent_results = []
response_results = []

quiet_opportunities = np.zeros(len(channels), dtype=int)
quiet_responses = np.zeros(len(channels), dtype=int)

for j, rid in enumerate(records):

    current = {}

    paths = f.get_fragment_dataset_paths(rid)
    wib_paths = [p for p in paths if "WIBEth" in p]

    for path in wib_paths:

        frag = f.get_frag(path)

        h = fddetdataformats.WIBEthFrame(
            frag.get_data()
        ).get_daqheader()

        adc = np_array_adc(frag).astype(float)

        for k in range(64):

            offline = cmap.get_offline_channel_from_det_crate_slot_stream_chan(
                h.det_id, h.crate_id,
                h.slot_id, h.stream_id, k
            )

            assert offline not in current

            wf = adc[:, k]

            current[offline] = wf - np.median(wf)

    assert set(current) == set(channels)

    # Process channels within each FEMB and plane.
    # Exclude persistently noisy and quiet channels
    # from the common-mode estimator.

    for key, indices in femb_groups.items():

        indices = np.asarray(indices, dtype=int)

        for plane in (0, 1, 2):

            idx = indices[planes[indices] == plane]

            if len(idx) < 8:
                continue

            data = np.column_stack([
                current[channels[i]] for i in idx
            ])

            original_noise = 1.4826 * np.median(
                np.abs(data - np.median(data, axis=0)),
                axis=0
            )

            original_rms = np.std(data, axis=0)

            good = (
                ~persistent_high[idx]
                & ~persistent_low[idx]
                & (original_noise > 0)
                & (original_rms <= 100)
                & ((sat_low[idx, j] + sat_high[idx, j]) == 0)
            )

            if np.sum(good) < 8:
                continue

            reference = data[:, good]

            # Mask large excursions before estimating
            # the shared baseline component.

            limits = 4 * original_noise[good]

            signal_mask = (
                np.abs(reference) > limits
            )

            # Expand masks by eight samples on either side.

            expanded_mask = signal_mask.copy()

            for shift in range(1, 9):

                expanded_mask[shift:] |= signal_mask[:-shift]
                expanded_mask[:-shift] |= signal_mask[shift:]

            masked = np.where(
                expanded_mask, np.nan, reference
            )

            available = np.sum(
                np.isfinite(masked), axis=1
            )

            valid = available >= max(
                8, int(np.ceil(0.5 * np.sum(good)))
            )

            common = np.zeros(data.shape[0])

            if np.any(valid):

                common[valid] = np.nanmedian(
                    masked[valid], axis=1
                )

            # Leave insufficiently constrained samples unchanged.

            corrected = data - common[:, None]

            corrected -= np.median(
                corrected, axis=0
            )

            corrected_noise = 1.4826 * np.median(
                np.abs(corrected), axis=0
            )

            corrected_rms = np.std(corrected, axis=0)

            # Compare ordinary, non-saturated channels.

            before_rms[idx[good], j] = original_rms[good]
            after_rms[idx[good], j] = corrected_rms[good]

            before_mad[idx[good], j] = original_noise[good]
            after_mad[idx[good], j] = corrected_noise[good]

            coherent_results.append([
                rid[0],
                *key,
                plane,
                int(np.sum(good)),
                np.std(common),
                100 * np.mean(valid),
                np.median(original_noise[good]),
                np.median(corrected_noise[good])
            ])

            # Collection-plane candidate pulse comparison.
            # Use identical pulse locations and integration
            # windows before and after correction.

            if plane != 2:
                continue

            for k in np.where(good)[0]:

                i = idx[k]

                original = data[:, k]
                cleaned = corrected[:, k]

                noise0 = original_noise[k]
                noise1 = corrected_noise[k]

                if noise0 <= 0 or noise1 <= 0:
                    continue

                peak_index = int(np.argmax(original))
                amplitude0 = original[peak_index]

                if amplitude0 < max(5 * noise0, 20):
                    continue

                left = peak_index
                right = peak_index

                while (
                    left > 0
                    and original[left - 1] > 2 * noise0
                ):
                    left -= 1

                while (
                    right < len(original) - 1
                    and original[right + 1] > 2 * noise0
                ):
                    right += 1

                if right - left + 1 < 3:
                    continue

                if left == 0 or right == len(original) - 1:
                    continue

                # Require a valid common-mode estimate
                # throughout the selected pulse window.

                if not np.all(valid[left:right + 1]):
                    continue

                amplitude1 = cleaned[peak_index]

                area0 = np.sum(
                    original[left:right + 1]
                ) * sample_us

                area1 = np.sum(
                    cleaned[left:right + 1]
                ) * sample_us

                if area0 <= 0:
                    continue

                snr_before[i, j] = amplitude0 / noise0
                snr_after[i, j] = amplitude1 / noise1

                amplitude_ratio[i, j] = amplitude1 / amplitude0
                area_ratio[i, j] = area1 / area0


    # Investigation 13: Frequency stability
    # Seven persistent high-RMS channels

    for i in np.where(persistent_high)[0]:

        ch = int(channels[i])
        signal = current[ch]

        window = np.hanning(len(signal))

        fft = np.fft.rfft(
            (signal - np.mean(signal)) * window
        )

        freq = np.fft.rfftfreq(
            len(signal),
            d=sample_us * 1e-6
        ) / 1000

        amplitude = (
            2 * np.abs(fft) / np.sum(window)
        )

        peak_index = np.argmax(amplitude[1:]) + 1

        power = np.abs(fft[1:]) ** 2

        low_frequency_fraction = (
            np.sum(power[freq[1:] < 100])
            / np.sum(power)
            if np.sum(power) > 0 else np.nan
        )

        frequency_results.append([
            rid[0],
            ch,
            crps[i],
            planes[i],
            freq[peak_index],
            amplitude[peak_index],
            low_frequency_fraction
        ])


    # Investigation 14: Local time-coincident response
    # Persistent low-RMS collection-plane channels.
    # This is a preliminary response proxy, not a
    # reconstructed track-efficiency measurement.

    for i in np.where(
        persistent_low & (planes == 2)
    )[0]:

        ch = int(channels[i])

        if ch - 1 not in current or ch + 1 not in current:
            continue

        il = channel_index[ch - 1]
        ir = channel_index[ch + 1]

        if planes[il] != 2 or planes[ir] != 2:
            continue

        if crps[il] != crps[i] or crps[ir] != crps[i]:
            continue

        # Avoid crossing the known 292-channel block boundaries.

        if hardware[ch][8] // 292 != hardware[ch - 1][8] // 292:
            continue

        if hardware[ch][8] // 292 != hardware[ch + 1][8] // 292:
            continue

        if persistent_low[il] or persistent_low[ir]:
            continue

        if rms_history[il, j] > 100 or rms_history[ir, j] > 100:
            continue

        if np.any(
            (sat_low[[il, ir], j] + sat_high[[il, ir], j]) > 0
        ):
            continue

        left_wf = current[ch - 1]
        right_wf = current[ch + 1]
        centre_wf = current[ch]

        def candidate_peaks(wf):

            noise = 1.4826 * np.median(
                np.abs(wf - np.median(wf))
            )

            threshold = max(5 * noise, 20)

            above = wf >= threshold

            edges = np.diff(
                np.r_[False, above, False].astype(int)
            )

            starts = np.where(edges == 1)[0]
            ends = np.where(edges == -1)[0]

            peaks = []

            for a, b in zip(starts, ends):

                if b - a >= 3:

                    peaks.append(
                        a + int(np.argmax(wf[a:b]))
                    )

            return np.asarray(peaks, dtype=int)

        left_peaks = candidate_peaks(left_wf)
        right_peaks = candidate_peaks(right_wf)
        centre_peaks = candidate_peaks(centre_wf)

        used_right = set()

        for lp in left_peaks:

            if len(right_peaks) == 0:
                break

            nearest = int(np.argmin(
                np.abs(right_peaks - lp)
            ))

            rp = right_peaks[nearest]

            # Neighbouring pulses must be within 20 ticks.

            if abs(rp - lp) > 20:
                continue

            if nearest in used_right:
                continue

            used_right.add(nearest)

            expected = (lp + rp) / 2

            detected = bool(np.any(
                np.abs(centre_peaks - expected) <= 20
            ))

            quiet_opportunities[i] += 1
            quiet_responses[i] += int(detected)

            response_results.append([
                rid[0],
                ch,
                crps[i],
                lp,
                rp,
                expected,
                int(detected)
            ])

    print(f"Extended noise analysis: trigger {rid[0]} completed")

    del current


# Summarise coherent noise reduction

def valid_median(x):

    x = np.asarray(x)
    x = x[np.isfinite(x)]

    return np.median(x) if len(x) else np.nan


print("\nCOHERENT NOISE REMOVAL SUMMARY")

print(f"{'CRP':<6} {'Plane':>5} {'Pairs':>8} "
      f"{'RMS before':>11} {'RMS after':>10} "
      f"{'MAD before':>11} {'MAD after':>10} "
      f"{'MAD reduction %':>16}")

with open("additional_coherent_noise_summary.csv", "w") as out:

    writer = csv.writer(out)

    writer.writerow([
        "CRP", "Plane", "Channel_Record_Pairs",
        "Median_RMS_Before", "Median_RMS_After",
        "Median_MAD_Before", "Median_MAD_After",
        "Median_Paired_MAD_Reduction_Percent"
    ])

    for crp in ("CRP4", "CRP5"):

        for plane in (0, 1, 2):

            mask = (crps == crp) & (planes == plane)

            a = before_rms[mask]
            b = after_rms[mask]

            c = before_mad[mask]
            d = after_mad[mask]

            valid = (
                np.isfinite(c)
                & np.isfinite(d)
                & (c > 0)
            )

            reduction = 100 * (
                1 - d[valid] / c[valid]
            )

            values = [
                crp, plane,
                int(np.sum(valid)),
                valid_median(a),
                valid_median(b),
                valid_median(c),
                valid_median(d),
                valid_median(reduction)
            ]

            writer.writerow(values)

            print(
                f"{crp:<6} {plane:>5} "
                f"{values[2]:>8} "
                f"{values[3]:>11.3f} "
                f"{values[4]:>10.3f} "
                f"{values[5]:>11.3f} "
                f"{values[6]:>10.3f} "
                f"{values[7]:>16.3f}"
            )


# SNR and pulse preservation

print("\nSNR AND PULSE PRESERVATION")

with open("additional_snr_summary.csv", "w") as out:

    writer = csv.writer(out)

    writer.writerow([
        "CRP", "Candidate_Pairs",
        "Median_SNR_Before", "Median_SNR_After",
        "Median_Paired_SNR_Improvement_Percent",
        "Median_Amplitude_Retention_Percent",
        "Median_Area_Retention_Percent"
    ])

    for crp in ("CRP4", "CRP5"):

        mask = (crps == crp) & (planes == 2)

        a = snr_before[mask]
        b = snr_after[mask]

        valid = (
            np.isfinite(a)
            & np.isfinite(b)
            & (a > 0)
        )

        improvement = 100 * (
            b[valid] / a[valid] - 1
        )

        values = [
            crp,
            int(np.sum(valid)),
            valid_median(a),
            valid_median(b),
            valid_median(improvement),
            100 * valid_median(amplitude_ratio[mask]),
            100 * valid_median(area_ratio[mask])
        ]

        writer.writerow(values)

        print(f"\n{crp}")
        print("Candidate pairs:", values[1])
        print("Median SNR before:", round(values[2], 3))
        print("Median SNR after:", round(values[3], 3))
        print("Median paired SNR improvement (%):",
              round(values[4], 3))
        print("Median amplitude retention (%):",
              round(values[5], 3))
        print("Median pulse area retention (%):",
              round(values[6], 3))


# Frequency stability summary

print("\nFREQUENCY STABILITY OF PERSISTENT HIGH-RMS CHANNELS")

with open("additional_frequency_stability.csv", "w") as out:

    writer = csv.writer(out)

    writer.writerow([
        "Trigger", "Channel", "CRP", "Plane",
        "Peak_Frequency_kHz", "Peak_Amplitude_ADC",
        "Power_Fraction_Below_100kHz"
    ])

    writer.writerows(frequency_results)

for i in np.where(persistent_high)[0]:

    ch = int(channels[i])

    frequencies = np.array([
        row[4] for row in frequency_results
        if row[1] == ch
    ])

    median_frequency = np.median(frequencies)

    stable_count = np.sum(
        np.abs(frequencies - median_frequency) <= 1
    )

    print(
        f"Channel {ch}: "
        f"median={median_frequency:.2f} kHz, "
        f"min={np.min(frequencies):.2f} kHz, "
        f"max={np.max(frequencies):.2f} kHz, "
        f"within 1 kHz of median="
        f"{stable_count}/{len(frequencies)}"
    )


# Local response summary

print("\nLOCAL COLLECTION-PLANE RESPONSE")

with open("additional_local_response_summary.csv", "w") as out:

    writer = csv.writer(out)

    writer.writerow([
        "Channel", "CRP",
        "Neighbour_Coincidences",
        "Detected_Centre_Responses",
        "Response_Percent"
    ])

    for i in np.where(
        persistent_low & (planes == 2)
    )[0]:

        opportunities = quiet_opportunities[i]
        responses = quiet_responses[i]

        fraction = (
            100 * responses / opportunities
            if opportunities > 0 else np.nan
        )

        writer.writerow([
            channels[i],
            crps[i],
            opportunities,
            responses,
            fraction
        ])

        print(
            f"Channel {channels[i]}, {crps[i]}: "
            f"{responses}/{opportunities} responses, "
            f"{fraction:.2f}%"
        )


# Save detailed numerical results

with open("additional_common_mode_groups.csv", "w") as out:

    writer = csv.writer(out)

    writer.writerow([
        "Trigger", "CRP", "Crate", "Slot", "FEMB",
        "Plane", "Reference_Channels",
        "Common_Mode_RMS", "Valid_Samples_Percent",
        "Median_MAD_Before", "Median_MAD_After"
    ])

    writer.writerows(coherent_results)


with open("additional_local_response_events.csv", "w") as out:

    writer = csv.writer(out)

    writer.writerow([
        "Trigger", "Channel", "CRP",
        "Left_Peak_Tick", "Right_Peak_Tick",
        "Expected_Tick", "Centre_Response"
    ])

    writer.writerows(response_results)


with open("additional_noise_removal_channel_records.csv", "w") as out:

    writer = csv.writer(out)

    writer.writerow([
        "Trigger", "Channel", "CRP", "Plane",
        "RMS_Before", "RMS_After",
        "MAD_Before", "MAD_After",
        "SNR_Before", "SNR_After",
        "Amplitude_Ratio", "Area_Ratio"
    ])

    for j, rid in enumerate(records):

        for i, ch in enumerate(channels):

            if not np.isfinite(before_mad[i, j]):
                continue

            writer.writerow([
                rid[0], ch, crps[i], planes[i],
                before_rms[i, j], after_rms[i, j],
                before_mad[i, j], after_mad[i, j],
                snr_before[i, j], snr_after[i, j],
                amplitude_ratio[i, j], area_ratio[i, j]
            ])

print("\nAll extended investigations completed.")
print("Saved additional_coherent_noise_summary.csv")
print("Saved additional_snr_summary.csv")
print("Saved additional_frequency_stability.csv")
print("Saved additional_local_response_summary.csv")
print("Saved additional_common_mode_groups.csv")
print("Saved additional_local_response_events.csv")
print("Saved additional_noise_removal_channel_records.csv")



# Investigation 15: Extended analysis visualisation

def plot_extended_results():

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import re

    plt.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "figure.titlesize": 15,
        "legend.fontsize": 10
    })

    # Graph 1: Signal occupancy distribution

    df = pd.read_csv("additional_signal_occupancy.csv")

    quiet = df[df["Persistent_Low_RMS"] == 1]
    normal = df[df["Persistent_Low_RMS"] == 0]

    fig, axes = plt.subplots(
        1, 2, figsize=(14, 5),
        constrained_layout=True
    )

    bins = np.arange(-0.5, 20.5, 1)

    for subset, label, colour in [
        (quiet, "Persistent low RMS", "darkorange"),
        (normal, "Other channels", "steelblue")
    ]:

        axes[0].hist(
            subset["Active_Records"],
            bins=bins,
            weights=np.ones(len(subset)) * 100 / len(subset),
            histtype="step",
            linewidth=2,
            color=colour,
            label=f"{label} (N={len(subset)})"
        )

    axes[0].set_xlabel("Records with detectable excursions")
    axes[0].set_ylabel("Fraction of channels (%)")
    axes[0].set_xticks(np.arange(0, 20, 2))
    axes[0].set_title("Record-level signal occupancy")
    axes[0].legend()
    axes[0].grid(alpha=0.2)

    active = int(np.sum(quiet["Active_Records"] > 0))
    inactive = int(np.sum(quiet["Active_Records"] == 0))

    bars = axes[1].bar(
        ["Detectable\nexcursions", "No detectable\nexcursions"],
        [active, inactive],
        color=["seagreen", "darkorange"],
        width=0.6
    )

    for bar, count in zip(bars, [active, inactive]):

        axes[1].text(
            bar.get_x() + bar.get_width()/2,
            count + 4,
            f"{count} ({100*count/len(quiet):.1f}%)",
            ha="center"
        )

    axes[1].set_ylim(0, max(active, inactive)*1.25)
    axes[1].set_ylabel("Number of channels")
    axes[1].set_title("Persistent low-RMS channel classification")
    axes[1].grid(axis="y", alpha=0.2)

    fig.suptitle(
        "Signal Occupancy of Persistent Low-RMS Channels "
        "– Run 045097"
    )

    fig.savefig(
        "additional_signal_occupancy.png",
        dpi=300, bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved additional_signal_occupancy.png")


    # Graph 2: Hardware clustering

    hardware_df = pd.read_csv(
        "additional_hardware_occupancy.csv"
    )

    def hardware_label(value, group):

        cleaned = re.sub(r"np\.int64\((\d+)\)", r"\1", str(value))
        numbers = re.findall(r"\d+", cleaned)

        if group == "FEMB" and len(numbers) == 4:

            crp, crate, slot, femb = numbers

            return f"CRP{crp} / S{slot} / F{femb}"

        if group == "ASIC" and len(numbers) == 5:

            crp, crate, slot, femb, asic = numbers

            return f"CRP{crp} / S{slot} / F{femb} / A{asic}"

        return cleaned

    fig, axes = plt.subplots(
        1, 2, figsize=(16, 7),
        constrained_layout=True
    )

    for ax, group in zip(axes, ["FEMB", "ASIC"]):

        selected = hardware_df[
            hardware_df["Group_Type"] == group
        ].nlargest(10, "Low_RMS_Percent")

        selected = selected.sort_values(
            "Low_RMS_Percent"
        )

        labels = [
            hardware_label(v, group)
            for v in selected["Hardware_ID"]
        ]

        active_fraction = (
            100 * selected["Quiet_With_Excursions"]
            / selected["Channels"]
        )

        inactive_fraction = (
            100 * selected["Quiet_Without_Excursions"]
            / selected["Channels"]
        )

        ax.barh(
            labels,
            active_fraction,
            color="seagreen",
            label="With detectable excursions"
        )

        ax.barh(
            labels,
            inactive_fraction,
            left=active_fraction,
            color="darkorange",
            label="Without detectable excursions"
        )

        ax.set_xlabel(
            "Persistent low-RMS fraction (%)"
        )

        ax.set_title(
            f"Ten most affected {group} groups"
        )

        ax.set_xlim(
            0,
            max(selected["Low_RMS_Percent"])*1.25
        )

        ax.grid(axis="x", alpha=0.2)
        ax.legend(loc="lower right")

    fig.suptitle(
        "Hardware Distribution of Persistent Low-RMS Channels "
        "– Run 045097"
    )

    fig.savefig(
        "additional_hardware_clustering.png",
        dpi=300, bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved additional_hardware_clustering.png")


    # Graph 3: Noise reduction and SNR improvement

    noise = pd.read_csv(
        "additional_coherent_noise_summary.csv"
    )

    snr = pd.read_csv(
        "additional_snr_summary.csv"
    )

    fig, axes = plt.subplots(
        2, 2, figsize=(14, 10),
        constrained_layout=True
    )

    labels = [
        f"{crp}\nPlane {plane}"
        for crp, plane in zip(
            noise["CRP"], noise["Plane"]
        )
    ]

    x = np.arange(len(labels))
    width = 0.35

    # RMS before and after

    axes[0, 0].bar(
        x-width/2,
        noise["Median_RMS_Before"],
        width,
        label="Before correction",
        color="steelblue"
    )

    axes[0, 0].bar(
        x+width/2,
        noise["Median_RMS_After"],
        width,
        label="After correction",
        color="seagreen"
    )

    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(labels)
    axes[0, 0].set_ylabel("Median RMS (ADC)")
    axes[0, 0].set_title("Waveform RMS")
    axes[0, 0].legend()
    axes[0, 0].grid(axis="y", alpha=0.2)

    # Paired robust noise reduction

    reduction = noise[
        "Median_Paired_MAD_Reduction_Percent"
    ]

    bars = axes[0, 1].bar(
        x, reduction,
        color="seagreen",
        width=0.6
    )

    for bar, value in zip(bars, reduction):

        axes[0, 1].text(
            bar.get_x()+bar.get_width()/2,
            value+0.4,
            f"{value:.1f}%",
            ha="center"
        )

    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(labels)
    axes[0, 1].set_ylabel("Median paired MAD reduction (%)")
    axes[0, 1].set_title("Robust noise reduction")
    axes[0, 1].set_ylim(0, max(reduction)*1.25)
    axes[0, 1].grid(axis="y", alpha=0.2)

    # Candidate SNR comparison

    x2 = np.arange(len(snr))

    axes[1, 0].bar(
        x2-width/2,
        snr["Median_SNR_Before"],
        width,
        color="steelblue",
        label="Before correction"
    )

    axes[1, 0].bar(
        x2+width/2,
        snr["Median_SNR_After"],
        width,
        color="seagreen",
        label="After correction"
    )

    for i, value in enumerate(
        snr["Median_Paired_SNR_Improvement_Percent"]
    ):

        axes[1, 0].text(
            i,
            snr["Median_SNR_After"].iloc[i]+2,
            f"+{value:.2f}%",
            ha="center"
        )

    axes[1, 0].set_xticks(x2)
    axes[1, 0].set_xticklabels(snr["CRP"])
    axes[1, 0].set_ylabel("Median candidate SNR")
    axes[1, 0].set_title("Collection-plane SNR")
    axes[1, 0].set_ylim(
        0, snr["Median_SNR_After"].max()*1.25
    )
    axes[1, 0].legend()
    axes[1, 0].grid(axis="y", alpha=0.2)

    # Pulse preservation distributions

    pairs = pd.read_csv(
        "additional_noise_removal_channel_records.csv"
    )

    for crp, colour in [
        ("CRP4", "steelblue"),
        ("CRP5", "darkorange")
    ]:

        subset = pairs[
            (pairs["CRP"] == crp)
            & (pairs["Plane"] == 2)
        ]

        values = 100 * subset[
            "Area_Ratio"
        ].dropna().to_numpy()

        values = np.sort(
            values[np.isfinite(values)]
        )

        if len(values):

            axes[1, 1].plot(
                values,
                100*np.arange(1, len(values)+1)/len(values),
                color=colour,
                linewidth=1.8,
                label=crp
            )

    axes[1, 1].axvline(
        100, color="black",
        linestyle="--",
        label="Unchanged pulse area"
    )

    axes[1, 1].set_xlabel("Pulse area retention (%)")
    axes[1, 1].set_ylabel("Cumulative fraction (%)")
    axes[1, 1].set_title("Candidate pulse area preservation")
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.2)

    fig.suptitle(
        "Signal-Masked Common-Mode Noise Correction "
        "– Run 045097"
    )

    fig.savefig(
        "additional_noise_snr_comparison.png",
        dpi=300, bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved additional_noise_snr_comparison.png")


    # Graph 4: Frequency stability across records

    freq = pd.read_csv(
        "additional_frequency_stability.csv"
    )

    triggers = sorted(freq["Trigger"].unique())

    trigger_index = {
        trigger: i+1
        for i, trigger in enumerate(triggers)
    }

    fig, axes = plt.subplots(
        2, 1, figsize=(14, 10),
        constrained_layout=True,
        gridspec_kw={"height_ratios": [2, 1]}
    )

    for ch, group in freq.groupby("Channel"):

        group = group.sort_values("Trigger")

        record_numbers = [
            trigger_index[t]
            for t in group["Trigger"]
        ]

        axes[0].scatter(
            record_numbers,
            group["Peak_Frequency_kHz"],
            s=40,
            alpha=0.8,
            label=f"Channel {ch}"
        )

    for harmonic in [15, 30, 45, 60]:

        axes[0].axhline(
            harmonic,
            color="grey",
            linestyle="--",
            linewidth=0.8,
            alpha=0.6
        )

    axes[0].axhspan(
        14, 16,
        color="seagreen",
        alpha=0.12
    )

    axes[0].set_xlabel("Record index")
    axes[0].set_ylabel("Dominant FFT frequency (kHz)")
    axes[0].set_xticks(range(1, len(triggers)+1))
    axes[0].set_title("Dominant spectral peaks across 19 records")
    axes[0].legend(ncol=4)
    axes[0].grid(alpha=0.2)

    # Frequency recurrence around 15 kHz

    channel_ids = []
    recurrence = []

    for ch, group in freq.groupby("Channel"):

        channel_ids.append(str(ch))

        count = np.sum(
            np.abs(
                group["Peak_Frequency_kHz"] - 15
            ) <= 1
        )

        recurrence.append(int(count))

        print(
            f"Channel {ch}: "
            f"{count}/{len(group)} records "
            f"with dominant frequency within 15 +/- 1 kHz"
        )

    bars = axes[1].bar(
        channel_ids,
        recurrence,
        color="steelblue",
        width=0.6
    )

    for bar, count in zip(bars, recurrence):

        axes[1].text(
            bar.get_x()+bar.get_width()/2,
            count+0.3,
            f"{count}/19",
            ha="center"
        )

    axes[1].set_xlabel("Offline channel")
    axes[1].set_ylabel("Number of records")
    axes[1].set_ylim(0, 21)
    axes[1].set_title(
        "Recurrence of dominant frequencies within 15 ± 1 kHz"
    )
    axes[1].grid(axis="y", alpha=0.2)

    fig.suptitle(
        "Frequency Stability of Persistent High-RMS Channels "
        "– Run 045097"
    )

    fig.savefig(
        "additional_frequency_stability.png",
        dpi=300, bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved additional_frequency_stability.png")


plot_extended_results()
