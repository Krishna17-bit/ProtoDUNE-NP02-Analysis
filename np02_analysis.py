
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
sample_us = 0.512

f = HDF5RawDataFile(filename)
cmap = make_tpc_map("PD2VDTPCChannelMap")
records = f.get_all_record_ids()


def get_paths(record_id):
    paths = f.get_fragment_dataset_paths(record_id)
    return [p for p in paths if "WIBEth" in p]


def get_fragment_info(path):
    fragment = f.get_frag(path)
    frame = fddetdataformats.WIBEthFrame(fragment.get_data())
    h = frame.get_daqheader()

    channels = np.array([
        cmap.get_offline_channel_from_det_crate_slot_stream_chan(
            h.det_id, h.crate_id, h.slot_id, h.stream_id, ch
        )
        for ch in range(64)
    ], dtype=int)

    return fragment, h, channels


# Independent binary frame expansion validation
from rawdatautils.unpack.wibeth import get_n_frames

def validate_adc(fragment, reference):
    F = fddetdataformats.WIBEthFrame
    n_frames = get_n_frames(fragment)
    expanded = np.empty((n_frames, 64, 64), dtype=np.uint16)

    assert F.sizeof() == 7200
    assert reference.shape == (n_frames * 64, 64)

    for i in range(n_frames):
        frame = F(fragment.get_data(i * F.sizeof()))
        raw = frame.get_bytes()

        for t in range(64):
            start = 32 + t * 112
            bits = int.from_bytes(raw[start:start + 112], "little")

            for ch in range(64):
                expanded[i, t, ch] = (bits >> (14 * ch)) & 0x3FFF

    decoded = expanded.reshape(-1, 64)
    mismatches = np.count_nonzero(decoded != reference)

    return decoded.size, mismatches


# Read first record

wib_paths = get_paths(records[0])

print("Number of trigger records:", len(records))
print("First record ID:", records[0])
print("WIBEth fragments in first record:", len(wib_paths))

frag, h, channels = get_fragment_info(wib_paths[0])
adc = np_array_adc(frag)

print("ADC array shape:", adc.shape)

for ch in range(5):
    offline_ch = int(channels[ch])
    plane = cmap.get_plane_from_offline_channel(offline_ch)
    print(f"WIB channel {ch}: offline channel {offline_ch}, plane {plane}")


# Plot first waveform

wf = adc[:, 0].astype(float)
time_us = np.arange(len(wf)) * sample_us

plt.figure(figsize=(12, 4))
plt.plot(time_us, wf - np.median(wf))
plt.xlabel("Time (microseconds)")
plt.ylabel("ADC counts")
plt.title("Run 045097 - First WIBEth waveform")
plt.grid(True)
plt.tight_layout()
plt.savefig("waveform_run045097.png")
plt.close()

print("Saved waveform_run045097.png")


# Map channels and find the three planes

first_record = []
found = {}
readout_ids = set()
crps = set()

for path in wib_paths:
    fragment, h, channels = get_fragment_info(path)
    samples = np_array_adc(fragment).astype(float)

    first_record.append((channels, samples))

    readout_ids.add(
        (h.det_id, h.crate_id, h.slot_id, h.stream_id)
    )

    for ch, offline_ch in enumerate(channels):
        offline_ch = int(offline_ch)
        plane = cmap.get_plane_from_offline_channel(offline_ch)

        if plane in (0, 1, 2) and plane not in found:
            found[plane] = (
                samples[:, ch].copy(),
                offline_ch
            )
            print(f"Plane {plane}: offline channel {offline_ch}")

        crps.add(cmap.get_element_name_from_offline_channel(offline_ch))

print("Unique readout identifiers:", len(readout_ids))
print("CRPs found:", sorted(crps))
print("Number of CRPs:", len(crps))


# Plot waveforms from three planes

fig, axes = plt.subplots(3, 1, figsize=(12, 9))

for plane in (0, 1, 2):
    waveform, offline_ch = found[plane]

    axes[plane].plot(
        np.arange(len(waveform)) * sample_us,
        waveform - np.median(waveform)
    )

    axes[plane].set_title(
        f"Plane {plane}, offline channel {offline_ch}"
    )
    axes[plane].set_xlabel("Time (microseconds)")
    axes[plane].set_ylabel("ADC counts")
    axes[plane].grid(True)

plt.tight_layout()
plt.savefig("three_plane_waveforms.png")
plt.close()

print("Saved three_plane_waveforms.png")


# Calculate pedestal and RMS

waveforms = {}

for channels, samples in first_record:
    for ch, offline_ch in enumerate(channels):
        waveforms[int(offline_ch)] = samples[:, ch]

offline_channels = np.array(sorted(waveforms))

rms_values = np.array([
    np.std(waveforms[ch])
    for ch in offline_channels
])

pedestal_values = np.array([
    np.mean(waveforms[ch])
    for ch in offline_channels
])

rms_by_channel = dict(
    zip(offline_channels.tolist(), rms_values.tolist())
)

plt.figure(figsize=(12, 5))
plt.scatter(offline_channels, rms_values, s=3)
plt.xlabel("Offline channel")
plt.ylabel("RMS (ADC counts)")
plt.title("Run 045097 - Channel RMS")
plt.grid(True)
plt.tight_layout()
plt.savefig("rms_run045097.png")
plt.close()

print("Saved rms_run045097.png")
print("Channels analysed:", len(rms_values))
print("Median RMS:", np.median(rms_values))


# Check high-RMS channels

order = np.argsort(rms_values)

print("Five highest-RMS channels:")

for i in order[-5:][::-1]:
    ch = int(offline_channels[i])
    print(f"Channel {ch}: RMS = {rms_values[i]:.2f} ADC")

for i in order[-5:][::-1]:
    ch = int(offline_channels[i])
    samples = waveforms[ch]

    low, high = np.percentile(samples, [1, 99])
    trimmed = samples[
        (samples >= low) & (samples <= high)
    ]

    print(
        f"Channel {ch}: RMS={np.std(samples):.2f}, "
        f"Trimmed RMS={np.std(trimmed):.2f}"
    )

target = 293

if target in waveforms:
    samples = waveforms[target]

    plt.figure(figsize=(12, 4))
    plt.plot(
        np.arange(len(samples)) * sample_us,
        samples - np.median(samples)
    )
    plt.xlabel("Time (microseconds)")
    plt.ylabel("ADC counts")
    plt.title(f"High-RMS channel {target}")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("high_rms_channel_293.png")
    plt.close()

    print("Saved high_rms_channel_293.png")


# Check low-RMS channels

high_rms_channels = offline_channels[rms_values > 100]
# Plane-dependent DQM RMS thresholds
planes = np.array([
    cmap.get_plane_from_offline_channel(int(ch))
    for ch in offline_channels
])

low_thresholds = np.where(planes == 2, 20.0, 12.0)
low_rms_channels = offline_channels[rms_values < low_thresholds]

for plane in (0, 1, 2):
    threshold = 20 if plane == 2 else 12
    count = np.count_nonzero(
        (planes == plane) & (rms_values < threshold)
    )
    print(f"Plane {plane}: {count} channels below {threshold} ADC")

print("Channels with RMS above 100 ADC:", len(high_rms_channels))
print("Channels below DQM RMS thresholds:", len(low_rms_channels))
print("Low RMS channels are candidates for further checking, not confirmed dead channels.")


# Compare failing channels with DQM
from pathlib import Path
dqm_results = {"high": {}, "low": {}, "pedestal": {}}
section = None

for line in Path("dqm_exercise4_results.txt").read_text().splitlines():
    if "operator" in line and "function gt" in line:
        section = "high"
    elif "operator" in line and "function lt" in line:
        section = "low"
    elif "CHANNELS FAILING PEDESTAL CHECK" in line:
        section = "pedestal"
    elif "WIBEth Tests" in line:
        section = None

    if section and line.strip().startswith("|"):
        fields = [x.strip() for x in line.split("|")[1:-1]]
        try:
            ch = int(float(fields[0]))
            value = float(fields[1])
        except (ValueError, IndexError):
            continue
        dqm_results[section][ch] = value

python_results = {
    "high": dict(zip(
        offline_channels[rms_values > 100],
        rms_values[rms_values > 100]
    )),
    "low": dict(zip(
        offline_channels[rms_values < low_thresholds],
        rms_values[rms_values < low_thresholds]
    ))
}

# DQM pedestal thresholds from CheckPedestal_WIBEth
pedestal_lower = np.where(planes == 2, 200.0, 7500.0)
pedestal_upper = np.where(planes == 2, 2000.0, 9500.0)

pedestal_mask = (
    (pedestal_values < pedestal_lower) |
    (pedestal_values > pedestal_upper)
)

python_results["pedestal"] = dict(zip(
    offline_channels[pedestal_mask],
    pedestal_values[pedestal_mask]
))

print()
print("DQM comparison: first trigger record")

for check in ("high", "low", "pedestal"):
    actual = python_results[check]
    expected = dqm_results[check]

    same_channels = set(actual) == set(expected)
    same_values = same_channels and all(
        np.isclose(actual[ch], expected[ch], rtol=0, atol=1e-6)
        for ch in expected
    )

    print(f"{check.upper()}: Python={len(actual)}, DQM={len(expected)}")
    print(f"Channel lists match: {same_channels}")
    print(f"Numerical values match: {same_values}")

print()
print("Pedestal outliers:")
for ch, value in sorted(python_results["pedestal"].items()):
    print(f"Channel {ch}: Pedestal={value:.4f} ADC")


# Collection plane event displays

plane2_channels = np.array([
    ch for ch in offline_channels
    if cmap.get_plane_from_offline_channel(int(ch)) == 2
], dtype=int)

for crp in ("CRP4", "CRP5"):

    channels = np.array([
        ch for ch in plane2_channels
        if cmap.get_element_name_from_offline_channel(int(ch)) == crp
    ], dtype=int)

    assert len(channels) == 1168
    assert np.all(np.diff(channels) == 1)

    data = np.array([
        waveforms[int(ch)] - np.median(waveforms[int(ch)])
        for ch in channels
    ])

    print(f"{crp}: Event display shape = {data.shape}")

    high = [ch for ch in channels if rms_by_channel[int(ch)] > 100]

    for marked in (False, True):

        fig, ax = plt.subplots(figsize=(18, 9))

        im = ax.imshow(
            data,
            aspect="auto",
            origin="lower",
            interpolation="nearest",
            cmap="RdBu_r",
            vmin=-100,
            vmax=100,
            extent=[
                -0.5,
                data.shape[1] - 0.5,
                channels[0] - 0.5,
                channels[-1] + 0.5
            ]
        )

        ax.set_xlabel("Time tick")
        ax.set_ylabel("Offline channel number")

        title = f"Collection Plane Event Display: {crp}, Run 045097"
        name = f"run045097_{crp}_offline_channel_ticks"

        if marked:
            for ch in high:
                ax.axhline(ch, color="black", linewidth=0.7)

            title += " (High-RMS Channels)"
            name += "_high_rms"

        ax.set_title(title)
        fig.colorbar(im, ax=ax, label="Median-subtracted ADC counts")
        fig.tight_layout()
        fig.savefig(name + ".png", dpi=300)
        plt.close(fig)

        print("Saved", name + ".png")


# First-record collection-plane event display: PPT format

fig, axes = plt.subplots(
    1, 2, figsize=(16, 7), constrained_layout=True
)

for ax, crp in zip(axes, ("CRP4", "CRP5")):
    channels = sorted([
        ch for ch in plane2_channels
        if cmap.get_element_name_from_offline_channel(int(ch)) == crp
    ])

    assert len(channels) == 1168
    assert np.all(np.diff(channels) == 1)

    img = np.column_stack([
        waveforms[int(ch)] - np.median(waveforms[int(ch)])
        for ch in channels
    ])

    im = ax.imshow(
        img,
        aspect="auto",
        origin="lower",
        interpolation="nearest",
        cmap="RdBu_r",
        vmin=-250,
        vmax=250,
        extent=[
            channels[0]-0.5,
            channels[-1]+0.5,
            -0.5*sample_us,
            (img.shape[0]-0.5)*sample_us
        ]
    )

    ax.set_xlabel("Offline channel")
    ax.set_ylabel("Time (µs)")
    ax.set_title(f"{crp}, Plane 2")
    fig.colorbar(im, ax=ax, label="Median-subtracted ADC counts")

trigger = records[0][0]
fig.suptitle(
    f"ProtoDUNE NP02 Event Display: Run 045097, Trigger {trigger}"
)

name = f"run045097_trigger{trigger}_plane2_grid.png"
fig.savefig(name, dpi=300)
plt.close(fig)
print("Saved", name)



# Quantitative track continuity investigation

from itertools import product
from scipy.signal import find_peaks
from scipy.optimize import linear_sum_assignment
import csv

track_results = []

pairings = [
    ((0, 1), (2, 3)),
    ((0, 2), (1, 3)),
    ((0, 3), (1, 2))
]

def boundary_segments(block, edge, width=24):

    # Distance increases away from the tested boundary.
    rows = block[:width] if edge == 0 else block[-width:][::-1]

    hit_rows = []
    hit_times = []

    for i, wf in enumerate(rows):

        baseline = np.median(wf)
        signal = wf - baseline

        noise = 1.4826 * np.median(np.abs(signal))

        if np.std(signal) > 100:
            continue

        threshold = max(50, 6 * noise)

        peaks, _ = find_peaks(
            signal,
            height=threshold,
            prominence=threshold,
            distance=12,
            width=2
        )

        hit_rows.extend([i + 0.5] * len(peaks))
        hit_times.extend(peaks)

    x = np.asarray(hit_rows, dtype=float)
    t = np.asarray(hit_times, dtype=float)

    if len(t) < 12:
        return []

    # Find candidate linear segments in strip-time space.
    rng = np.random.default_rng(45097)
    segments = []

    for iteration in range(12):

        if len(t) < 12:
            break

        best = None
        best_count = 0

        for trial in range(500):

            a, b = rng.choice(len(t), 2, replace=False)

            dx = x[b] - x[a]

            if abs(dx) < 8:
                continue

            slope = (t[b] - t[a]) / dx

            if not 0.5 <= abs(slope) <= 150:
                continue

            intercept = t[a] - slope * x[a]

            residual = np.abs(
                t - (intercept + slope * x)
            )

            mask = residual <= 10

            count = len(np.unique(x[mask]))

            if count < 12:
                continue

            if np.ptp(x[mask]) < 15:
                continue

            if np.min(x[mask]) > 4:
                continue

            if count > best_count:

                best_count = count
                best = mask

        if best is None:
            break

        # Retain one closest hit per strip.
        slope, intercept = np.polyfit(
            x[best], t[best], 1
        )

        selected = []

        for row in np.unique(x[best]):

            candidates = np.where(best & (x == row))[0]

            residual = np.abs(
                t[candidates] -
                (intercept + slope * x[candidates])
            )

            selected.append(
                candidates[np.argmin(residual)]
            )

        selected = np.asarray(selected)

        slope, intercept = np.polyfit(
            x[selected], t[selected], 1
        )

        fit_rms = np.sqrt(np.mean(
            (
                t[selected] -
                (intercept + slope * x[selected])
            ) ** 2
        ))

        if (
            fit_rms <= 8
            and 0.5 <= abs(slope) <= 150
            and 0 <= intercept < block.shape[1]
        ):

            segments.append({
                "time": float(intercept),
                "slope": float(slope),
                "strips": len(selected),
                "fit_rms": float(fit_rms)
            })

        # Remove fitted hits before finding another segment.
        remaining = np.abs(
            t - (intercept + slope * x)
        ) > 15

        x = x[remaining]
        t = t[remaining]

    return segments


def match_boundary_segments(left, right, shift=0):

    if not left or not right:
        return []

    cost = np.full(
        (len(left), len(right)), 1e6
    )

    for i, a in enumerate(left):

        for j, b in enumerate(right):

            dt = abs(a["time"] - b["time"] - shift)

            # Slopes are measured away from the boundary.
            # A continuous line should have opposite signs.

            ds = abs(a["slope"] + b["slope"])

            slope_limit = max(
                2.0,
                0.25 * max(
                    abs(a["slope"]),
                    abs(b["slope"])
                )
            )

            if dt <= 30 and ds <= slope_limit:

                cost[i, j] = (
                    dt / 30 + ds / slope_limit
                )

    ii, jj = linear_sum_assignment(cost)

    return [
        (
            abs(left[i]["time"] - right[j]["time"] - shift),
            abs(left[i]["slope"] + right[j]["slope"])
        )
        for i, j in zip(ii, jj)
        if cost[i, j] < 1e6
    ]


def evaluate_track_continuity(blocks, trigger, crp):

    # Extract each block edge once.
    edges = {
        (b, e): boundary_segments(blocks[b], e)
        for b in range(4)
        for e in (0, 1)
    }

    # Three pairings, sixteen orientation combinations.
    for pairing in pairings:

        pairing_name = (
            f"{pairing[0][0]}-{pairing[0][1]} / "
            f"{pairing[1][0]}-{pairing[1][1]}"
        )

        for orientation in product((0, 1), repeat=4):

            matches = []
            total_segments = 0
            control_counts = []

            for a, b in pairing:

                # 0 = original ordering
                # 1 = reversed ordering

                left = edges[(a, 1 - orientation[a])]
                right = edges[(b, orientation[b])]

                total_segments += len(left) + len(right)

                matches.extend(
                    match_boundary_segments(left, right)
                )

                # Time-shifted control estimates accidental matches.
                control_counts.append([
                    len(match_boundary_segments(left, right, shift))
                    for shift in (-1000, -500, 500, 1000)
                ])

            matched = len(matches)

            control = float(np.mean(
                np.sum(control_counts, axis=0)
            ))

            fraction = (
                200 * matched / total_segments
                if total_segments else np.nan
            )

            track_results.append([
                trigger,
                crp,
                pairing_name,
                "".join(map(str, orientation)),
                total_segments,
                matched,
                control,
                fraction,
                np.median([m[0] for m in matches])
                if matches else np.nan,
                np.median([m[1] for m in matches])
                if matches else np.nan
            ])

    print(
        f"Track continuity evaluated: "
        f"{crp}, trigger {trigger}"
    )


# Calculate RMS across all 19 records

record_numbers = []
median_rms_values = []
channel_history = {}
pedestal_history = {}
validated_fragments = 0
validated_adc_values = 0
expected_adc_values = 0
adc_mismatches = 0
record_check_counts = []
event_displays_saved = 0

for record_number, record_id in enumerate(records, start=1):
    record_paths = get_paths(record_id)
    record_rms = {}
    collection_waveforms = {}

    for path in record_paths:
        fragment, h, channels = get_fragment_info(path)
        reference = np_array_adc(fragment)
        count, mismatches = validate_adc(fragment, reference)

        validated_fragments += 1
        validated_adc_values += count
        expected_adc_values += get_n_frames(fragment) * 64 * 64
        adc_mismatches += mismatches

        samples = reference.astype(float)
        for ch, waveform in zip(channels, samples.T):
            ch = int(ch)
            if cmap.get_plane_from_offline_channel(ch) == 2:
                collection_waveforms[ch] = waveform - np.median(waveform)

        channel_rms = np.std(samples, axis=0)
        channel_pedestal = np.mean(samples, axis=0)

        for ch, pedestal in zip(channels, channel_pedestal):
            pedestal_history.setdefault(int(ch), {})[record_number] = float(pedestal)

        for ch, rms in zip(channels, channel_rms):
            record_rms[int(ch)] = float(rms)

    if not record_rms:
        continue

    for ch, rms in record_rms.items():
        channel_history.setdefault(ch, {})[record_number] = rms

    assert len(record_rms) == 6144

    high_count = 0
    low_count = 0
    pedestal_count = 0

    for ch, rms in record_rms.items():
        plane = cmap.get_plane_from_offline_channel(ch)
        pedestal = pedestal_history[ch][record_number]

        low_limit = 20 if plane == 2 else 12
        lower = 200 if plane == 2 else 7500
        upper = 2000 if plane == 2 else 9500

        high_count += int(rms > 100)
        low_count += int(rms < low_limit)
        pedestal_count += int(pedestal < lower or pedestal > upper)

    record_check_counts.append([
        record_number, record_id[0],
        high_count, low_count, pedestal_count
    ])

    print(f"Trigger {record_id[0]}: High RMS={high_count}, "
          f"Low RMS={low_count}, Pedestal={pedestal_count}")

    for crp in ("CRP4", "CRP5"):
        display_channels = sorted([
            ch for ch in collection_waveforms
            if cmap.get_element_name_from_offline_channel(ch) == crp
        ])

        assert len(display_channels) == 1168
        assert np.all(np.diff(display_channels) == 1)

        data = np.array([
            collection_waveforms[ch] for ch in display_channels
        ])

        fig, ax = plt.subplots(figsize=(18, 9))

        im = ax.imshow(
            data, aspect="auto", origin="lower",
            interpolation="nearest", cmap="RdBu_r",
            vmin=-100, vmax=100,
            extent=[
                -0.5, data.shape[1]-0.5,
                display_channels[0]-0.5,
                display_channels[-1]+0.5
            ]
        )

        ax.set_xlabel("Time tick")
        ax.set_ylabel("Offline channel number")
        ax.set_title(
            f"Collection Plane Event Display: {crp}, "
            f"Run 045097, Trigger {record_id[0]}"
        )

        fig.colorbar(im, ax=ax, label="Median-subtracted ADC counts")
        fig.tight_layout()

        name = f"run045097_trigger{record_id[0]}_{crp}_offline_channel_ticks.png"
        fig.savefig(name, dpi=300)
        plt.close(fig)

        event_displays_saved += 1
        print("Saved", name)

        # Geometry diagnostic: proposed physical module pairing
        blocks = data.reshape(4, 292, -1)

        evaluate_track_continuity(
            blocks, record_id[0], crp
        )


        fig, axes = plt.subplots(
            1, 2, figsize=(18, 9),
            sharey=True, constrained_layout=True
        )

        for ax, pair in zip(axes, [(0, 2), (1, 3)]):
            image = np.concatenate(
                [blocks[pair[0]], blocks[pair[1]]],
                axis=0
            )

            im = ax.imshow(
                image, aspect="auto", origin="lower",
                interpolation="nearest", cmap="RdBu_r",
                vmin=-100, vmax=100,
                extent=[
                    -0.5, image.shape[1]-0.5,
                    -0.5, 583.5
                ]
            )

            ax.axhline(291.5, color="black", linewidth=0.8)
            ax.set_xlabel("Time tick")
            ax.set_ylabel("Combined strip index")
            ax.set_title(f"Module blocks {pair[0]} and {pair[1]}")

        fig.suptitle(
            f"Collection Plane Spatial Diagnostic: {crp}, "
            f"Run 045097, Trigger {record_id[0]}"
        )

        fig.colorbar(
            im, ax=axes,
            label="Median-subtracted ADC counts"
        )

        name = f"run045097_trigger{record_id[0]}_{crp}_geometry_diagnostic.png"
        fig.savefig(name, dpi=300)
        plt.close(fig)
        print("Saved", name)


    median_rms = np.median(list(record_rms.values()))

    record_numbers.append(record_number)
    median_rms_values.append(median_rms)

    print(
        f"Record {record_number}: Median RMS = {median_rms:.2f} ADC"
    )


# Save per-record channel quality summary
assert len(record_check_counts) == 19
assert event_displays_saved == 38

np.savetxt(
    "channel_quality_19_records.csv",
    np.array(record_check_counts),
    fmt="%d",
    delimiter=",",
    header="Record,Trigger,High_RMS,Low_RMS,Pedestal",
    comments=""
)

print("Saved channel_quality_19_records.csv")
print("Collection-plane event displays saved:", event_displays_saved)

# Report independent binary validation
print()
print("Independent ADC validation across all 19 records")
print("Fragments validated:", validated_fragments)
print("ADC values validated:", validated_adc_values)
print("ADC mismatches:", adc_mismatches)

assert validated_fragments == 1824
print('Expected ADC values:', expected_adc_values)
assert validated_adc_values == expected_adc_values
assert adc_mismatches == 0

# Plot median RMS stability

plt.figure(figsize=(10, 5))
plt.plot(record_numbers, median_rms_values, marker="o")
plt.xlabel("Trigger record number")
plt.ylabel("Median RMS (ADC counts)")
plt.title("Run 045097 - RMS across all 19 records")
plt.xticks(record_numbers)
plt.grid(True)
plt.tight_layout()
plt.savefig("rms_stability_19_records.png")
plt.close()

print("Saved rms_stability_19_records.png")


# Compare the same channels across records

complete_channels = sorted([
    ch for ch, history in channel_history.items()
    if all(n in history for n in record_numbers)
])

print("Channels present in all records:", len(complete_channels))

if complete_channels:
    matrix = np.array([
        [channel_history[ch][n] for n in record_numbers]
        for ch in complete_channels
    ])

    channel_medians = np.median(matrix, axis=1)

    relative_range = (
        np.max(matrix, axis=1) - np.min(matrix, axis=1)
    ) / np.maximum(channel_medians, 1e-9)

    print(
        "Median relative RMS range:",
        f"{np.median(relative_range) * 100:.1f}%"
    )

    print(
        "Channels with relative RMS range above 20%:",
        np.count_nonzero(relative_range > 0.20)
    )

    print("The 20% threshold is illustrative, not a DQM limit.")


    # Individual-channel RMS heatmap

    plt.figure(figsize=(12, 6))
    plt.imshow(
        matrix,
        aspect="auto",
        origin="lower",
        interpolation="nearest",
        extent=[
            record_numbers[0] - 0.5,
            record_numbers[-1] + 0.5,
            -0.5,
            len(complete_channels) - 0.5
        ],
        vmin=0,
        vmax=100
    )

    plt.colorbar(label="RMS (ADC counts)")
    plt.xlabel("Trigger record number")
    plt.ylabel("Channel index")
    plt.title("Individual-channel RMS across all 19 records")
    plt.xticks(record_numbers)
    plt.tight_layout()
    plt.savefig("individual_channel_rms_heatmap_19_records.png", dpi=150)
    plt.close()

    print("Saved individual_channel_rms_heatmap_19_records.png")


    # Plot selected channels

    selected = [
        ch for ch in [293, 955, 1482, 2657, 5471]
        if ch in complete_channels
    ]

    typical = int(complete_channels[len(complete_channels) // 2])

    if typical not in selected:
        selected.append(typical)

    plt.figure(figsize=(11, 5))

    for ch in selected:
        values = [
            channel_history[ch][n]
            for n in record_numbers
        ]

        plt.plot(
            record_numbers,
            values,
            marker="o",
            label=f"Channel {ch}"
        )

    plt.xlabel("Trigger record number")
    plt.ylabel("RMS (ADC counts)")
    plt.title("Individual-channel RMS stability")
    plt.xticks(record_numbers)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("individual_channel_rms_trends_19_records.png", dpi=150)
    plt.close()

    print("Saved individual_channel_rms_trends_19_records.png")


    # Save channel stability values

    with open("individual_channel_rms_summary_19_records.txt", "w") as out:
        out.write("Run 045097 - Individual-channel RMS\n")
        out.write(f"Records analysed: {record_numbers}\n")
        out.write(f"Channels present in all records: {len(complete_channels)}\n")
        out.write("Relative range = (maximum - minimum RMS) / median RMS\n")
        out.write("20% is an illustrative limit, not a DQM threshold.\n")
        out.write(
            f"Channels with relative range above 20%: "
            f"{np.count_nonzero(relative_range > 0.20)}\n\n"
        )
        out.write(
            "channel,median_rms,min_rms,max_rms,relative_range_percent\n"
        )

        for i in np.argsort(relative_range)[::-1]:
            out.write(
                f"{complete_channels[i]},"
                f"{channel_medians[i]:.3f},"
                f"{np.min(matrix[i]):.3f},"
                f"{np.max(matrix[i]):.3f},"
                f"{relative_range[i] * 100:.2f}\n"
            )

    print("Saved individual_channel_rms_summary_19_records.txt")

else:
    print("No common channels found across the records.")




# Combined DQM comparison across all 19 records
assert len(record_numbers) == 19
assert len(complete_channels) == 6144

all_channels = np.array(complete_channels)

mean_rms = np.array([
    np.mean([channel_history[ch][n] for n in record_numbers])
    for ch in all_channels
])

mean_pedestal = np.array([
    np.mean([pedestal_history[ch][n] for n in record_numbers])
    for ch in all_channels
])

all_planes = np.array([
    cmap.get_plane_from_offline_channel(int(ch))
    for ch in all_channels
])

low_limits = np.where(all_planes == 2, 20.0, 12.0)
ped_lower = np.where(all_planes == 2, 200.0, 7500.0)
ped_upper = np.where(all_planes == 2, 2000.0, 9500.0)

high_mask = mean_rms > 100
low_mask = mean_rms < low_limits
ped_mask = (mean_pedestal < ped_lower) | (mean_pedestal > ped_upper)

combined_python = {
    "high": dict(zip(all_channels[high_mask], mean_rms[high_mask])),
    "low": dict(zip(all_channels[low_mask], mean_rms[low_mask])),
    "pedestal": dict(zip(all_channels[ped_mask], mean_pedestal[ped_mask]))
}

combined_dqm = {"high": {}, "low": {}, "pedestal": {}}
section = None

for line in Path("dqm_19_records_results.txt").read_text().splitlines():
    if "operator" in line and "function gt" in line:
        section = "high"
    elif "operator" in line and "function lt" in line:
        section = "low"
    elif "CHANNELS FAILING PEDESTAL CHECK" in line:
        section = "pedestal"
    elif "WIBEth Tests" in line:
        section = None

    if section and line.strip().startswith("|"):
        fields = [x.strip() for x in line.split("|")[1:-1]]
        try:
            ch = int(float(fields[0]))
            value = float(fields[1])
        except (ValueError, IndexError):
            continue
        combined_dqm[section][ch] = value

print()
print("DQM comparison: all 19 trigger records")

for check in ("high", "low", "pedestal"):
    actual = combined_python[check]
    expected = combined_dqm[check]

    same_channels = set(actual) == set(expected)
    same_values = same_channels and all(
        np.isclose(actual[ch], expected[ch], rtol=0, atol=1e-6)
        for ch in expected
    )

    print(f"{check.upper()}: Python={len(actual)}, DQM={len(expected)}")
    print(f"Channel lists match: {same_channels}")
    print(f"Numerical values match: {same_values}")



# Summarise quantitative track continuity results

assert len(track_results) == 19 * 2 * 48

with open("track_continuity_all_records.csv", "w") as out:

    writer = csv.writer(out)

    writer.writerow([
        "Trigger", "CRP", "Pairing", "Orientation",
        "Boundary_Segments", "Matched_Pairs",
        "Mean_Shifted_Control_Matches",
        "Matched_Segment_Percent",
        "Median_Time_Residual_Ticks",
        "Median_Slope_Residual_Ticks_Per_Strip"
    ])

    writer.writerows(track_results)

track_summary = []

print("\nQUANTITATIVE TRACK CONTINUITY SUMMARY")

for crp in ("CRP4", "CRP5"):

    configurations = sorted({
        (row[2], row[3])
        for row in track_results
        if row[1] == crp
    })

    for pairing, orientation in configurations:

        rows = [
            row for row in track_results
            if row[1] == crp
            and row[2] == pairing
            and row[3] == orientation
        ]

        segments = sum(row[4] for row in rows)
        matched = sum(row[5] for row in rows)
        control = sum(row[6] for row in rows)

        fraction = (
            200 * matched / segments
            if segments else np.nan
        )

        excess = (
            200 * (matched - control) / segments
            if segments else np.nan
        )

        records_with_matches = sum(
            row[5] > 0 for row in rows
        )

        track_summary.append([
            crp, pairing, orientation,
            segments, matched, control,
            fraction, excess,
            records_with_matches
        ])

with open("track_continuity_summary.csv", "w") as out:

    writer = csv.writer(out)

    writer.writerow([
        "CRP", "Pairing", "Orientation",
        "Boundary_Segments", "Matched_Pairs",
        "Shifted_Control_Matches",
        "Matched_Segment_Percent",
        "Excess_Matched_Segment_Percent",
        "Records_With_Matches"
    ])

    writer.writerows(track_summary)


# Compare all configurations and the existing arrangement.

fig, axes = plt.subplots(
    2, 2, figsize=(15, 10),
    constrained_layout=True
)

for row_index, crp in enumerate(("CRP4", "CRP5")):

    results = [
        row for row in track_summary
        if row[0] == crp and np.isfinite(row[7])
    ]

    ranked = sorted(
        results,
        key=lambda row: row[7],
        reverse=True
    )

    print(f"\n{crp}: highest-scoring configurations")

    for row in ranked[:5]:

        print(
            f"Pairing {row[1]}, orientation {row[2]}: "
            f"{row[4]} matches, "
            f"{row[5]:.2f} control matches, "
            f"{row[6]:.2f}% matched segments, "
            f"{row[7]:.2f}% excess, "
            f"{row[8]}/19 records"
        )

    existing = next(
        row for row in results
        if row[1] == "0-2 / 1-3"
        and row[2] == "0000"
    )

    print(
        f"Existing arrangement: "
        f"{existing[4]} matches, "
        f"{existing[6]:.2f}% matched segments, "
        f"{existing[7]:.2f}% excess"
    )

    names = [
        "0-1 / 2-3",
        "0-2 / 1-3",
        "0-3 / 1-2"
    ]

    original = []
    best = []

    for name in names:

        candidates = [
            row for row in results
            if row[1] == name
        ]

        original.append(next(
            row[7] for row in candidates
            if row[2] == "0000"
        ))

        best.append(max(
            row[7] for row in candidates
        ))

    ax = axes[row_index, 0]

    x = np.arange(3)

    ax.bar(
        x - 0.18, original, 0.36,
        label="Original orientations",
        color="steelblue"
    )

    ax.bar(
        x + 0.18, best, 0.36,
        label="Best tested orientations",
        color="seagreen"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Excess matched segments (%)")
    ax.set_title(f"{crp}: comparison of module pairings")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    ax = axes[row_index, 1]

    top = ranked[:8]

    if existing not in top:
        top.append(existing)

    labels = [
        f"{row[1]} | {row[2]}"
        for row in top
    ]

    colours = [
        "darkorange"
        if row[1] == "0-2 / 1-3" and row[2] == "0000"
        else "steelblue"
        for row in top
    ]

    ax.barh(
        labels,
        [row[7] for row in top],
        color=colours
    )

    ax.invert_yaxis()
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Excess matched segments (%)")
    ax.set_title(f"{crp}: ranked configurations")
    ax.grid(axis="x", alpha=0.2)

fig.suptitle(
    "Quantitative Collection-Plane Track Continuity "
    "- Run 045097"
)

fig.savefig(
    "run045097_track_continuity_comparison.png",
    dpi=300, bbox_inches="tight"
)

plt.close(fig)

print("\nSaved track_continuity_all_records.csv")
print("Saved track_continuity_summary.csv")
print("Saved run045097_track_continuity_comparison.png")

