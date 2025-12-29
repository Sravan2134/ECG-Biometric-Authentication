import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
import os
import wfdb
from scipy.signal import correlate
import math
S=int(input("Number of samples you want to verify : "))
# Simulating heart ECG
print('Simulating heart ECG')

# The "Daubechies" wavelet is a rough approximation to a real single heart beat ("pqrst") signal
pqrst = signal.daub(10)

# Add the gap after the pqrst when the heart is resting.
samples_rest = 10
zero_array = np.zeros(samples_rest, dtype=float)
pqrst_full = np.concatenate([pqrst, zero_array])

# Plot the heart signal template
plt.plot(pqrst_full)
plt.xlabel('Sample number')
plt.ylabel('Amplitude (normalized)')
plt.title('Heartbeat signal Template')
plt.show()

# Simulated Beats per minute rate
# For a healthy, athletic person, 60 is resting, 180 is intensive exercising
bpm = 60
bps = bpm / 60

# Simulated period of time in seconds that the ECG is captured in
capture_length = 10

# Calculate the number of beats in the capture time period
# Round the number to simplify things
num_heart_beats = int(capture_length * bps)

# Concatenate together the number of heart beats needed
ecg_template = np.tile(pqrst_full, num_heart_beats)

# Plot the heart ECG template
plt.plot(ecg_template)
plt.xlabel('Sample number')
plt.ylabel('Amplitude (normalized)')
plt.title('Heart ECG Template')
plt.show()

# Add random (Gaussian-distributed) noise
noise = np.random.normal(0, 0.01, len(ecg_template))
ecg_template_noisy = noise + ecg_template

# Plot the noisy heart ECG template
plt.plot(ecg_template_noisy)
plt.xlabel('Sample number')
plt.ylabel('Amplitude (normalized)')
plt.title('Heart ECG Template with Gaussian noise')
plt.show()

# Simulate an ADC by sampling the noisy ECG template to produce the values
# Might be worth checking Nyquist here
# e.g., sampling rate >= (2 * template sampling rate)
sampling_rate = 50.0
num_samples = int(sampling_rate * capture_length)
ecg_sampled = signal.resample(ecg_template_noisy, num_samples)

# Scale the normalized amplitude of the sampled ECG to match the ADC bit resolution
adc_bit_resolution = 1024
input_signal = adc_bit_resolution * ecg_sampled

# Plot the sampled ECG signal
plt.plot(input_signal)
plt.xlabel('Sample number')
plt.ylabel('Bit value')
plt.title('%d bpm ECG signal with Gaussian noise sampled at %d Hz' % (bpm, sampling_rate))
plt.show()

print('Saving ECG values to file')
np.savetxt("ecg_values.csv", input_signal, delimiter=",")
print('Done')

# Get the current working directory
cwd = os.getcwd()

# Define the file name
file_name = "ecg_values.csv"

# Concatenate the directory and file name
file_path = os.path.join(cwd, file_name)
print("ECG values saved to file:", file_path)

path_to_file = "C:/Users/srava/Downloads/b/data"
person = [str(i) for i in range(1, (S+1))]
l = [0]
j=0
# plotting of tje ECG signals which are taken from dataset
for file_number in person:
    record_name = file_number
    record = wfdb.rdrecord(path_to_file + '/' + record_name, channels=l)
    signals = record.p_signal

    plt.figure(figsize=(10, 8))
    for i, lead_idx in enumerate(l):
        j=j+1
        ecg_signal = signals[:, lead_idx]
        plt.subplot(len(l), 1, i + 1)
        plt.plot(ecg_signal)
        plt.title("ECG Signal - %d"%(j))
        plt.xlabel('Sample')

    plt.show()


def dtw_distance(s1, s2):
    m, n = len(s1), len(s2)
    # Create a matrix of size (m+1)x(n+1) and initialize it with infinite values
    dtw_matrix = np.zeros((m + 1, n + 1)) + np.inf
    dtw_matrix[0, 0] = 0

    # Compute the accumulated cost matrix
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = abs(s1[i - 1] - s2[j - 1])
            dtw_matrix[i, j] = cost + min(dtw_matrix[i - 1, j], dtw_matrix[i, j - 1], dtw_matrix[i - 1, j - 1])

    # Return the DTW distance
    return dtw_matrix[m, n]


def euclidean_distance(point1, point2):
    # Calculate the squared differences for each coordinate
    squared_diff = [(a - b) ** 2 for a, b in zip(point1, point2)]
    # Sum the squared differences and take the square root
    distance = math.sqrt(sum(squared_diff))
    return distance


fa = 0
fr = 0

t = 0
for i in range(0, S):
    print("Person %d:"%(i+1))
    t += 1
    record_name = person[i]  # Assuming you want to compare with the first record

    record = wfdb.rdrecord(path_to_file + '/' + record_name, channels=l)
    ecg_signal = record.p_signal[:, l[0]]

    # Normalize the signals
    input_signal = (input_signal - np.mean(input_signal)) / np.std(input_signal)
    ecg_signal = (ecg_signal - np.mean(ecg_signal)) / np.std(ecg_signal)

    point_a = input_signal
    point_b = ecg_signal
    distance = euclidean_distance(point_a, point_b)
    print("Euclidean distance: {:.2f}".format( distance))

    sequence1 = input_signal
    sequence2 = ecg_signal
    distance = dtw_distance(sequence1, sequence2)
    print("DTW distance: {:.2f}".format(distance))

    # Perform cross-correlation
    cross_corr = correlate(input_signal, ecg_signal, mode='same')

    # Calculate the maximum correlation value
    max_corr = np.max(cross_corr)

    # Set a threshold for authentication
    threshold = 100  # Adjust the threshold as per your requirement

    # Check if the maximum correlation exceeds the threshold
    if max_corr > threshold:
        fa += 1
        print("The input signal and ECG dataset are authenticated.")
        print()

    else:
        fr += 1
        print("The input signal and ECG dataset are not authenticated.")
        print()

fa_p = (fa / t) * 100
fr_p = (fr / t) * 100
print("The false acceptance ratio is: {:.2f}%".format(fa_p), '%')
print("The false rejection ratio is: {:.2f}%".format (fr_p), '%')

# Initialize arrays to store FAR and FRR values
thresholds = np.linspace(0, 100, 5)  # Adjust the range as per your requirement
far_values = np.zeros_like(thresholds)
frr_values = np.zeros_like(thresholds)

for i, threshold in enumerate(thresholds):
    far_count = 0  # Counter for False Acceptance
    frr_count = 0  # Counter for False Rejection

    for file_number in person:
        record_name = file_number
        record = wfdb.rdrecord(path_to_file + '/' + record_name, channels=l)
        ecg_signal = record.p_signal[:, l[0]]

        # Normalize the signals
        input_signal_norm = (input_signal - np.mean(input_signal)) / np.std(input_signal)
        ecg_signal_norm = (ecg_signal - np.mean(ecg_signal)) / np.std(ecg_signal)

        # Perform cross-correlation
        cross_corr = correlate(input_signal_norm, ecg_signal_norm, mode='same')

        # Calculate the maximum correlation value
        max_corr = np.max(cross_corr)

        # Compare the maximum correlation with the threshold
        if max_corr > threshold:

            # The input signal is accepted as authenticated
            if file_number != "1":
                far_count += 1
        else:
            # The input signal is rejected as not authenticated
            if file_number == "1":
                frr_count += 1

    # Calculate FAR and FRR for the current threshold
    far = far_count / (len(person)-1)  # Excluding the first record as it is the same as the input signal
    frr = frr_count  # The first record is the same as the input signal

    # Store FAR and FRR values
    far_values[i] = far
    frr_values[i] = frr

# Calculate the True Positive Rate (TPR) and False Positive Rate (FPR)
tpr_values = 1 - frr_values
fpr_values = far_values

# Plot the ROC curve
plt.plot(fpr_values, tpr_values, color='darkorange', lw=2)
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate (FPR)')
plt.ylabel('True Positive Rate (TPR)')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.show()

eer_index = np.argmin(np.abs(far_values - frr_values))
eer = (far_values[eer_index] + frr_values[eer_index]) / 2
accuracy = 1 - eer

print("Accuracy: {:.2f}%".format(accuracy * 100))